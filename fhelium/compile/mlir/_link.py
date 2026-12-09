"""Lower a ``fhelium_ckks`` function to RNS/NTT operations and link it to Backend fragments.

``fhelium-lower-ckks-to-rns`` (dialects loaded by :func:`register_backend`) replaces CKKS arithmetic and representation transitions by ``fhelium_rns``/``fhelium_ntt`` operations whose numerical tables are ``fhelium_rns.table`` values described by the modulus chain. With its ``key-switches`` option, rotations of coefficient ciphertexts and relinearizations with rescale become hybrid key switches over the key's digits with ``key_switch`` table groups of the source basis and key layout; the remaining key switches (``rotate_many``, ``conjugate``, NTT-input rotations and undeclared key layouts) are whole operations whose tables follow from the input basis and the key layout.

:func:`link` groups the operations by lowering key (operation name, attributes, operand and result types) in one native call, lowers one Backend fragment per key and layout, and returns a :class:`LinkedFunction` whose call runs the fragments in program order.
"""

from __future__ import annotations

import hashlib
import time
import weakref
from functools import cached_property, lru_cache
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import numpy as np
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from fhelium._mlir import ir
from fhelium._mlir._mlir_libs import _fhelium_backend as backend_extension
from fhelium.backend.ckks._key_switch_preparation import (
    key_switch_runtime_attributes,
)
from fhelium.backend.implementation import (
    OperationImplementationRegistry,
    OperationInvocation,
)
from fhelium.backend.fusion import FusedRegion, RegionValue
from fhelium.backend.rns.crt import CRT_OPERANDS
from fhelium.backend.lowering import (
    ExecBuilder,
    Fragment,
    buffer_type,
    compile_fragment,
)
from fhelium import knobs
from fhelium.config import CkksParameters
from fhelium.eager import Engine
from fhelium.values import Ciphertext, CompressedPlaintext, Plaintext

from ._capture import CapturedFunction
from ._ir import value_state
from ._nested import (
    NestedCall,
    layout as _nested_layout,
    sample as _nested_sample,
)
from ._provenance import kernel_provenance, source_entries

backend_extension.register_passes()

_KEY_SWITCHES: dict[str, str] = {
    "fhelium_ckks.rotate": "native-rotate-streaming",
    "fhelium_ckks.conjugate": "native-key-switch-streaming",
    "fhelium_ckks.switch_key": "native-key-switch-streaming",
    "fhelium_ckks.relinearize": "native-relinearize-streaming",
}

# Links of one process share traced fragments, keyed per registry by operation content, root facts and argument layouts; a fragment lives while a linked function holds it.
_SHARED_FRAGMENTS: weakref.WeakKeyDictionary[
    object, weakref.WeakValueDictionary[object, Fragment]
] = weakref.WeakKeyDictionary()
# Prepared keys per device resources and registry, by operation content, root facts and operand layouts.
_SHARED_PREPARED: weakref.WeakKeyDictionary[
    object, weakref.WeakKeyDictionary[object, dict[object, Any]]
] = weakref.WeakKeyDictionary()
_PREPARED_LIMIT = 8192


@lru_cache(maxsize=None)
def _text_token(item: object) -> str:
    return hashlib.sha1(str(item).encode()).hexdigest()[:24]


# Rotation steps select Galois tables, which are operands; a lowering reads only whether each step is zero.
_STEP_ATTRIBUTES = frozenset({"step", "steps"})


def _attribute_token(name: str, attribute: ir.Attribute, steps: bool) -> str:
    if steps or name not in _STEP_ATTRIBUTES:
        return _text_token(attribute)
    values = (
        [ir.IntegerAttr(attribute).value]
        if isinstance(attribute, ir.IntegerAttr)
        else list(ir.DenseI64ArrayAttr(attribute))
    )
    return repr([value != 0 for value in values])


def _operation_token(op: ir.Operation, steps: bool = True) -> tuple:
    """The content of an operation that its lowering reads: name, attributes, operand and result types and, for a fused region, its body.

    Without ``steps``, rotation steps contribute only whether they are zero: the content of a traced fragment, whose Galois tables are operands.
    """
    attributes = op.attributes
    parts: list[object] = [
        op.name,
        tuple(
            sorted(
                (
                    attributes[i].name,
                    _attribute_token(
                        attributes[i].name, attributes[i].attr, steps
                    ),
                )
                for i in range(len(attributes))
            )
        ),
        tuple(_text_token(o.type) for o in op.operands),
        tuple(_text_token(r.type) for r in op.results),
    ]
    if op.name == "fhelium_rns.fused":
        block = op.regions[0].blocks[0]
        numbers = {argument: i for i, argument in enumerate(block.arguments)}
        body = []
        for inner in block.operations:
            inner = inner.operation
            body.append(
                (
                    _operation_token(inner, steps),
                    tuple(numbers[o] for o in inner.operands),
                )
            )
            for result in inner.results:
                numbers[result] = len(numbers)
        parts.append(tuple(body))
    return tuple(parts)


def _material_token(value: object) -> object:
    """Facts of a bound material that lowering reads besides its Tensor layouts."""
    if isinstance(value, torch.Tensor):
        return "tensor"
    if getattr(value, "data", None) is None:
        # A resource such as a process group; the key holds the object itself.
        return value
    return (
        type(value).__qualname__,
        *(
            repr(getattr(value, name, None))
            for name in (
                "prime_ids",
                "digit_prime_ids",
                "generated_rounds",
                "is_expanded",
                "polynomial_domain",
                "residue_representation",
            )
        ),
    )


def register_backend(context: ir.Context) -> None:
    """Load the ``fhelium_rns`` and ``fhelium_ntt`` dialects into ``context``."""
    backend_extension.register_dialects(context)


def _python(attribute: ir.Attribute) -> object:
    if isinstance(attribute, ir.StringAttr):
        return attribute.value
    if isinstance(attribute, ir.BoolAttr):
        return attribute.value
    if isinstance(attribute, ir.IntegerAttr):
        return attribute.value
    if isinstance(attribute, ir.FloatAttr):
        return attribute.value
    if isinstance(attribute, ir.DenseI64ArrayAttr):
        return tuple(attribute)
    if isinstance(attribute, ir.ArrayAttr):
        return tuple(_python(item) for item in attribute)
    if isinstance(attribute, ir.DictAttr):
        return _named(cast(Any, attribute))
    return attribute


def _named(attributes: Any) -> dict[str, object]:
    result = {}
    for index in range(len(attributes)):
        named = attributes[index]
        result[named.name] = _python(named.attr)
    return result


def _attributes(op: ir.Operation) -> dict[str, object]:
    return _named(op.attributes)


def _trace_fragment(
    lower: Callable[[ExecBuilder, tuple[object, ...]], Sequence[torch.Tensor]],
    samples: Sequence[object],
) -> Fragment:
    # Results and workspaces become allocations that the linked schedule's arena places.
    return compile_fragment(lower, samples, destinations=True)


def _payload(value: object) -> tuple[object, ...]:
    """Tensor operands of one bound material."""
    if isinstance(value, (Ciphertext, Plaintext)):
        return (value.data,)
    if isinstance(value, torch.Tensor):
        return (value,)
    if isinstance(value, CompressedPlaintext):
        implicit = value.implicit_data
        return (value.data,) if implicit is None else (value.data, implicit)
    data = getattr(value, "data", None)
    if data is None:
        # Execution resources such as a process group bind no Tensor.
        return ()
    seed = getattr(value, "generated_seed", None)
    if getattr(value, "is_expanded", True) or seed is None:
        return (data,)
    return (data, seed)


def plaintext_group(op: Any) -> dict[str, object]:
    """The description of the plaintext table that the ``fhelium_ckks.material`` ``op`` with ``members`` (``fhelium-group-plaintext-operands``) names.

    ``members`` and ``items`` list the material and batch item (-1 for the whole material) of each row-major group and term item; ``layout`` and ``groups`` are the plaintext layout and group count of the weighted sum that reads it, which a table passed to a called function records as attributes of its own, and ``type`` is the material type.
    """
    attributes = _attributes(op)
    result = op.results[0]
    if "layout" not in attributes:
        # Passed to a called function, the material records these itself.
        reader = _attributes(next(iter(result.uses)).owner)
        attributes["layout"] = cast(
            tuple[str, ...], reader.get("plaintext_layouts", ("dense",))
        )[0]
        attributes["groups"] = reader.get("group_count", 1)
    return {
        "symbol": attributes["symbol"],
        "members": list(cast(tuple[str, ...], attributes["members"])),
        "items": list(cast(tuple[int, ...], attributes["items"])),
        "layout": attributes["layout"],
        "groups": int(cast(int, attributes["groups"])),
        "type": str(result.type),
    }


def plaintext_words(
    group: Mapping[str, object], materials: Mapping[str, object]
) -> torch.Tensor:
    """The CPU int64 words of the table of item addresses of the plaintext ``group`` (:func:`plaintext_group`) for the bound ``materials``.

    The words depend only on the addresses, items, layout and group count of the members, so equal words describe the same table.
    """
    from fhelium.native.wrapper import rns_ops

    members = cast(list[str], group["members"])
    payloads = [_payload(materials[symbol]) for symbol in members]
    layout = cast(str, group["layout"])
    return rns_ops.weighted_sum_plaintext_table(
        [cast(torch.Tensor, p[0]) for p in payloads],
        cast(list[int], group["items"]),
        layout,
        [cast(torch.Tensor, p[1]) for p in payloads]
        if layout == "strided_sparse"
        else [],
        cast(int, group["groups"]),
    )


def plaintext_table(
    group: Mapping[str, object], materials: Mapping[str, object]
) -> torch.Tensor:
    """The device table of item addresses of the plaintext ``group`` (:func:`plaintext_group`) for the bound ``materials``, on the device of its first member.

    The table holds addresses, so its member materials must stay allocated while it is read.
    """
    member = _payload(materials[cast(list[str], group["members"])[0]])[0]
    return plaintext_words(group, materials).to(
        cast(torch.Tensor, member).device
    )


@dataclass
class _Table:
    tensors: tuple[torch.Tensor, ...]
    attributes: dict[str, object] = field(default_factory=dict)


def table_tensors(
    resources, description: Mapping[str, object]
) -> tuple[torch.Tensor, ...]:
    """The Tensors of the ``fhelium_rns.table`` that ``description`` names, from ``resources``."""
    return _table(resources, description).tensors


def _table(resources, description: Mapping[str, object]) -> _Table:
    kind = description["kind"]
    if kind == "rns_parameters":
        ids = tuple(cast(Sequence[int], description["prime_ids"]))
        return _Table(
            (resources.rns_context.rns_parameters_for_prime_ids(ids),)
        )
    if kind == "integer_scalar":
        ids = tuple(cast(Sequence[int], description["prime_ids"]))
        rows = resources.rns_context.integer_scalar_parameters(
            int(cast(int, description["scalar"])), ids
        )
        return _Table((rows,))
    if kind == "ntt_operands":
        ids = tuple(cast(Sequence[int], description["prime_ids"]))
        context = resources.ntt_context
        return _Table(
            tuple(
                context.tensor_operands(
                    ids, inverse=description["direction"] == "inverse"
                )
            ),
            {"ntt_backend": context.ntt_backend_name},
        )
    if kind == "rescale_operands":
        tensors, facts = resources.rescale_operands(
            tuple(cast(Sequence[int], description["source_prime_ids"])),
            tuple(cast(Sequence[int], description["target_prime_ids"])),
            rounding=str(description["rounding"]),
            input_domain=str(description["input_domain"]),
        )
        return _Table(
            tuple(tensors.values()),
            {
                **facts,
                "parameter_names": tuple(tensors),
                "ntt_backend": resources.ntt_context.ntt_backend_name,
            },
        )
    if kind == "galois":
        return _galois_table(resources, description)
    if kind == "monomial":
        return _monomial_table(resources, description)
    if kind == "key_switch":
        return _key_switch_table(resources, description)
    raise KeyError(f"no table provider for {kind!r}")


def _galois_table(resources, description: Mapping[str, object]) -> _Table:
    """Gather tables of the automorphism of rotation ``step``, or of conjugation $X \\mapsto X^{2N-1}$.

    With ``domain: "ntt"`` the table is the evaluation gather ``(ntt_indices,)``; otherwise it is the coefficient gather ``(indices, signs)``.
    """
    from fhelium.utils.rotation import rotation_galois_element

    parameters = resources.rns_context.parameters
    element = (
        2 * parameters.ring.N - 1
        if description.get("conjugate")
        else rotation_galois_element(
            parameters.ring.N, cast(int, description["step"])
        )
    )
    ntt, indices, signs = resources.galois_tables(element)
    return _Table(
        (ntt,) if description.get("domain") == "ntt" else (indices, signs)
    )


def _galois_elements(resources, steps: Sequence[int]) -> list[int]:
    """Galois elements of rotation ``steps`` under the configuration's generator."""
    from fhelium.utils.rotation import rotation_galois_element

    parameters = resources.parameters
    return [
        rotation_galois_element(parameters.ring.N, int(step)) for step in steps
    ]


def _request_galois(
    resources, request: Mapping[str, object]
) -> list[torch.Tensor]:
    """The Galois tables of the ``galois_elements`` of a whole-operation table request, three per element."""
    return [
        table
        for element in cast(Sequence[int], request.get("galois_elements", ()))
        for table in resources.galois_tables(element)
    ]


_MONOMIALS: dict[
    tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]
] = {}


def _monomial_table(resources, description: Mapping[str, object]) -> _Table:
    r"""Signed coefficient gather of multiplication by $X^e$ in $\mathbb{Z}[X]/(X^N+1)$.

    With $s = e \bmod N$, result coefficient $j$ is $\sigma_j a_{(j-s) \bmod N}$ with $\sigma_j=-1$ for $j<s$ and $1$ otherwise, and every sign is negated for $N \le e < 2N$ since $X^N=-1$.
    """
    n = resources.rns_context.parameters.ring.N
    exponent = int(cast(int, description["exponent"])) % (2 * n)
    device = resources.rns_context.rns_parameter_tensor.device
    key = (n, exponent, device)
    tables = _MONOMIALS.get(key)
    if tables is None:
        shift = exponent % n
        positions = torch.arange(n, dtype=torch.int64)
        indices = ((positions - shift) % n).to(torch.int32)
        signs = torch.where(positions < shift, -1, 1).to(torch.int8)
        if exponent >= n:
            signs = -signs
        tables = _MONOMIALS[key] = (indices.to(device), signs.to(device))
    return _Table(tables)


_KEY_SWITCH_FACTS = (
    "q_count",
    "p_count",
    "key_row_start",
    "key_p_row_start",
    "digits",
    "ntt_backend",
)
_JOINT_FACTS = (
    "q_count",
    "p_count",
    "ntt_backend",
    "joint_drop_count",
    "joint_drop_is_prefix",
    "joint_drop_prime_ids",
    "joint_target_prime_ids",
)


def key_rows(
    key_ids: Sequence[int], facts: Mapping[str, object]
) -> tuple[int, ...]:
    """The rows of a QP value of a key switch: ``q_count`` key rows from ``key_row_start`` and ``p_count`` from ``key_p_row_start``, or all key rows without these facts."""
    if "q_count" not in facts or "p_count" not in facts:
        return tuple(key_ids)
    q_start = int(cast(int, facts.get("key_row_start", 0)))
    p_start = int(cast(int, facts["key_p_row_start"]))
    return (
        *key_ids[q_start : q_start + int(cast(int, facts["q_count"]))],
        *key_ids[p_start : p_start + int(cast(int, facts["p_count"]))],
    )


def key_switch_resources(resources, description: Mapping[str, object]):
    """The tables and facts of ``resources`` for the key switch of a ``key_switch`` table description."""
    offsets = tuple(cast(Sequence[int], description["digit_offsets"]))
    ids = tuple(cast(Sequence[int], description["digit_ids"]))
    return resources.key_switch_operands(
        tuple(cast(Sequence[int], description["source_ids"])),
        moddown_rounding=str(description.get("moddown_rounding", "nearest")),
        basis_conversion=str(description.get("basis_conversion", "exact")),
        rescale=bool(description.get("rescale", False)),
        rescale_rounding=str(description.get("rescale_rounding", "nearest")),
        output_domain=str(description.get("output_domain", "coefficient")),
        key_prime_ids=tuple(cast(Sequence[int], description["key_prime_ids"])),
        digit_prime_ids=tuple(
            ids[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)
        ),
    )


def _key_switch_table(resources, description: Mapping[str, object]) -> _Table:
    """One table group of a hybrid key switch for one source basis and key layout."""
    offsets = tuple(cast(Sequence[int], description["digit_offsets"]))
    ids = tuple(cast(Sequence[int], description["digit_ids"]))
    rounding = str(description.get("moddown_rounding", "nearest"))
    tensors, facts = key_switch_resources(resources, description)
    part = description["part"]
    common = {name: facts[name] for name in _KEY_SWITCH_FACTS if name in facts}
    if facts.get("key_q_rows"):
        common["key_q_rows"] = facts["key_q_rows"]
    if part in {"qp_forward", "qp_inverse", "q_inverse", "q_forward"}:
        prefix = f"{part}_"
        names = sorted(
            (name for name in tensors if name.startswith(prefix)),
            key=lambda name: int(name[len(prefix) :]),
        )
        return _Table(
            tuple(tensors[name] for name in names),
            {"ntt_backend": facts["ntt_backend"]},
        )
    if part in {"sum_pad", "sum_quotient"}:
        sums = resources.rotation_sum_tables(
            tuple(cast(Sequence[int], description["source_ids"])),
            rescale=False,
            rounding=rounding,
            basis_conversion=str(description.get("basis_conversion", "exact")),
            key_prime_ids=tuple(
                cast(Sequence[int], description["key_prime_ids"])
            ),
            digit_prime_ids=tuple(
                ids[offsets[i] : offsets[i + 1]]
                for i in range(len(offsets) - 1)
            ),
        ).tensors
        if part == "sum_pad":
            return _Table((sums["sum_p_montgomery"], tensors["q_parameters"]))
        quotient = [
            sums["sum_quotient_parameters"],
            sums["sum_quotient_inverses"],
        ]
        if "sum_quotient_half" in sums:
            quotient.append(sums["sum_quotient_half"])
        return _Table(
            tuple(quotient),
            {
                "parameter_names": ("parameters", "moddown_inverses", "half")[
                    : len(quotient)
                ]
            },
        )
    if part == "qp_parameters":
        names = ["qp_parameters"]
    elif part == "digit":
        prefix = f"digit{description['digit']}_"
        names = ["qp_parameters", *(n for n in tensors if n.startswith(prefix))]
    elif part == "digit_crt":
        names = [
            f"digit{description['digit']}_crt_{name}" for name in CRT_OPERANDS
        ]
    elif part == "moddown":
        names = ["qp_parameters", "moddown_inverses"]
        if rounding == "nearest":
            names.append("moddown_half")
        if description.get("basis_conversion") == "normalized_crt":
            names += ["q_parameters", "p_inverse"]
            names += [
                name for name in tensors if name.startswith("moddown_crt_")
            ]
    elif part == "moddown_ntt":
        names = [
            name
            for name in tensors
            if name
            in {
                "q_parameters",
                "qp_parameters",
                "moddown_inverses",
                "p_inverse",
            }
            or (name == "moddown_half" and rounding == "nearest")
            or name.startswith(("p_inverse_", "q_forward_", "moddown_crt_"))
        ]
    elif part == "joint":
        names = [
            "q_parameters",
            *(name for name in tensors if name.startswith("joint_")),
        ]
        common = {name: facts[name] for name in _JOINT_FACTS if name in facts}
    else:
        raise KeyError(f"no key-switch table part {part!r}")
    return _Table(
        tuple(tensors[name] for name in names),
        {**common, "parameter_names": tuple(names)},
    )


@dataclass
class LinkStatistics:
    """Counts and host times of one link, in seconds.

    ``fragments`` counts the distinct traced fragments (operation key and argument layouts), of which ``fused_fragments`` lower fused regions. ``tables`` is the part of ``lower`` that prepares operations and their tables, such as key-switch and rotation tables. ``execute`` holds the first execution, of which ``build`` constructs its Runner and ``run`` executes it (:func:`first_call`).
    """

    operations: int = 0
    keys: int = 0
    fragments: int = 0
    fused_fragments: int = 0
    roots: int = 0
    plan: float = 0.0
    roots_time: float = 0.0
    lower: float = 0.0
    compiled: int = 0
    kernels: float = 0.0
    execute: float = 0.0
    traced: int = 0
    content: float = 0.0
    prepared: int = 0
    tables: float = 0.0
    build: float = 0.0
    run: float = 0.0


def first_call(
    function: Any, call: Callable[[], Any], device: torch.device
) -> tuple[Any, float, float]:
    """Plan and build the Runner of ``function``, then run ``call``; return its result with the build and run host seconds.

    With the ``compile`` log component (:data:`fhelium.knobs.log`) the run ends with a synchronization of the device's current stream, so its seconds include the device execution.
    """
    function._schedule()
    start = time.perf_counter()
    function.runner()
    build = time.perf_counter() - start
    start = time.perf_counter()
    result = call()
    if device.type == "cuda" and "compile" in knobs.log:
        torch.cuda.current_stream(device).synchronize()
    return result, build, time.perf_counter() - start


class LinkedFunction:
    """Run a linked function's fragments in program order.

    Calling it with the captured function's arguments returns the captured output structure with Ciphertext results. ``program`` holds per operation the fragment, input slots and output slots; each slot is released after its last use.
    """

    def __init__(
        self,
        *,
        parameters: CkksParameters,
        slots: int,
        initial: dict[int, object],
        arguments: Sequence[int],
        program: Sequence[
            tuple[Fragment | NestedCall, tuple[int, ...], tuple[int, ...]]
        ],
        releases: Sequence[tuple[int, ...]],
        outputs: Sequence[tuple[int, Any]],
        structure: Any,
        fragments: Mapping[object, Fragment],
        statistics: LinkStatistics,
        sources: Mapping[int, tuple[str, object, int]],
        entries: list[dict[str, Any]],
    ) -> None:
        self.parameters = parameters
        self.slots = slots
        self.initial = initial
        self.arguments = tuple(arguments)
        self.program = tuple(program)
        self.releases = tuple(releases)
        self.outputs = tuple(outputs)
        self.structure = structure
        self.fragments = fragments
        self.statistics = statistics
        self.sources = dict(sources)
        self.entries = entries
        self.samples: tuple[torch.Tensor, ...] = ()
        # Layouts on the execution device of the materials on the meta device, by slot.
        self.declared: dict[int, torch.Tensor] = {}
        # The result layouts, as Tensors on the meta device.
        self.result_layouts: tuple[torch.Tensor, ...] = ()
        self.constants: Sequence[object] = ()
        self.constant_sources: tuple[tuple[str, object, int], ...] = ()
        # The declarations of the called specializations, by callee symbol.
        self.declarations: dict[str, str] = {}
        self._schedules: dict[object, Any] = {}

    @cached_property
    def kernel_provenance(self) -> dict[str, Any]:
        """Source entries and direct kernel symbols, with every launch site."""
        return kernel_provenance(self.entries, self.program)

    def run(self, payloads: Sequence[object]) -> list[torch.Tensor]:
        """Run the program on the argument payload Tensors and return the result Tensors."""
        values: list[object] = [None] * self.slots
        for slot, value in self.initial.items():
            values[slot] = value
        for slot, value in zip(self.arguments, payloads, strict=True):
            values[slot] = value
        for (fragment, inputs, outputs), release in zip(
            self.program, self.releases
        ):
            results = fragment.function(*[values[i] for i in inputs])
            for slot, result in zip(outputs, results):
                values[slot] = result
            for slot in release:
                values[slot] = None
        return [cast(torch.Tensor, values[slot]) for slot, _ in self.outputs]

    def __call__(self, *arguments: object) -> Any:
        payloads = [
            a.data for a in arguments if isinstance(a, (Ciphertext, Plaintext))
        ]
        return _wrap(self, self.run(payloads))

    def schedule(
        self,
        context: ir.Context,
        *,
        name: str = "entry",
        constants: Literal["inputs", "materials"] | Sequence[str] = "inputs",
    ):
        """Instantiate the program as one ``exec`` function and return its schedule function.

        With ``constants="inputs"`` the function's arguments are the argument payloads followed by the materials and tables, in the order of :attr:`constants`. With ``"materials"`` the function takes the argument payloads only and reads constant ``i`` as the material ``c<i>``, which the caller binds (``with_materials``); a sequence of symbols, one per constant, names those materials instead. Repeated calls with the same name and constants return the same function.
        """
        memo = (
            name,
            constants if isinstance(constants, str) else tuple(constants),
        )
        found = self._schedules.get(memo)
        if found is not None:
            return found
        from fhelium.backend.schedule import (
            ObjectTable,
            instantiate,
            register_exec_dialects,
            schedule_functions,
        )

        register_exec_dialects(context)
        table = ObjectTable()
        indices: dict[int, int] = {}
        bodies: list[str] = []
        for fragment in self.fragments.values():
            indices[id(fragment)] = len(bodies)
            bodies.append(fragment.to_mlir(table, f"fragment_{len(bodies)}"))
        initial = sorted(self.initial)
        ids = {slot: slot for slot in self.arguments}
        for slot in initial:
            ids[slot] = len(ids)
        calls: list[int] = []
        # Declared functions of the called specializations, which their own
        # Runners execute.
        callees: dict[str, int] = {}
        declarations: list[str] = []
        externals: dict[str, object] = {}
        for fragment, inputs, outputs in self.program:
            if isinstance(fragment, NestedCall):
                index = callees.get(fragment.symbol)
                if index is None:
                    index = callees[fragment.symbol] = len(callees)
                    declarations.append(self.declarations[fragment.symbol])
                    externals[fragment.symbol] = fragment.callee
                calls.append(-(index + 1))
            else:
                calls.append(indices[id(fragment)])
            calls.append(len(inputs))
            calls.extend(ids[slot] for slot in inputs)
            calls.append(len(outputs))
            for slot in outputs:
                ids[slot] = len(ids)
                calls.append(ids[slot])
        argument_types = [
            buffer_type("input", cast(torch.Tensor, sample))
            for sample in (
                *self.samples,
                *(self.declared.get(s, self.initial[s]) for s in initial),
            )
        ]
        with context, ir.Location.unknown(context):
            module = ir.Module.parse(
                "module {\n" + "\n".join((*bodies, *declarations)) + "}"
            )
            instantiate(
                module,
                name,
                argument_types,
                [f"fragment_{index}" for index in range(len(bodies))],
                np.asarray(calls, dtype=np.int64).tobytes(),
                [ids[slot] for slot, _ in self.outputs],
                callees=list(callees),
                read_in_place=[False] * len(self.arguments)
                + [True] * len(initial),
                materials=[""] * len(self.arguments)
                + (
                    []
                    if constants == "inputs"
                    else [f"c{index}" for index in range(len(initial))]
                    if constants == "materials"
                    else list(constants)
                ),
            )
            functions = schedule_functions(
                module, table, names=[name], externals=externals
            )
        self.module = module
        self.constants = tuple(self.initial[s] for s in initial)
        self.constant_sources = tuple(self.sources[s] for s in initial)
        self._schedules[memo] = functions[name]
        return functions[name]


def link(
    captured: CapturedFunction,
    engine: Engine,
    arguments: Sequence[object],
    *,
    materials: Mapping[str, object] | None = None,
    registry: OperationImplementationRegistry | None = None,
    execute: bool = True,
    graph: bool | str = False,
) -> tuple[LinkedFunction, Any]:
    """Link the RNS-lowered entry of ``captured`` and, with ``execute``, run it once on ``arguments``.

    ``materials`` binds the entry's material symbols; it defaults to the captured bindings. ``registry`` selects the operation implementations; it defaults to the registry of the Engine's Backend for the arguments' device. ``graph`` selects the function of the first execution: False runs the planned schedule, and True or ``"auto"`` its CUDA Graph form (:meth:`~fhelium.backend.runner.ScheduleFunction.graphed`, adaptive with ``"auto"``), which callers that keep that form then reuse with its plan and Runner.

    Links of one process share traced fragments and prepared operation lowerings whose operation content, root facts and argument layouts are equal.

    Fragments are lowered for the layouts of ``arguments`` and the materials; a material Tensor on the ``meta`` device, such as the data of a declared key (:meth:`fhelium.eager.Engine.declare_key`), is lowered as a Tensor of its layout on the arguments' device. Their Triton kernels compile in the compilation pool before the first execution, which runs the planned schedule (:meth:`LinkedFunction.schedule`) or its Graph form and returns the outputs. Returns the linked function and those outputs, or None without ``execute``.
    """

    statistics = LinkStatistics()
    start = time.perf_counter()
    function = captured.function.operation
    materials = captured.materials if materials is None else materials
    from ._key_policy import check_key_layouts

    check_key_layouts(captured, materials)
    calls_bytes, keys, roots, argument_count, output_ids = (
        backend_extension.link_plan(function)
    )
    calls = np.frombuffer(calls_bytes, dtype=np.int64).tolist()
    statistics.plan = time.perf_counter() - start
    statistics.keys = len(keys)
    statistics.roots = len(roots)

    payloads = [
        a.data for a in arguments if isinstance(a, (Ciphertext, Plaintext))
    ]
    # The arguments' device, or the materials' without value arguments.
    device = next(
        tensor.device
        for tensor in (
            *payloads,
            *(t for value in materials.values() for t in _payload(value)),
        )
        if isinstance(tensor, torch.Tensor) and tensor.device.type != "meta"
    )
    resources = engine._dispatcher_for(device).device_resources
    if registry is None:
        registry = engine._dispatcher_for(device).backend.registry

    start = time.perf_counter()
    # Slots: one per Tensor; a value id maps to its slots.
    slot_of: list[tuple[int, ...]] = [
        (index,) for index in range(argument_count)
    ]
    initial: dict[int, object] = {}
    root_attributes: dict[int, dict[str, object]] = {}
    root_kinds: dict[int, str] = {}
    root_symbols: dict[int, str] = {}
    # Per root value id, the content that a shared fragment key records.
    root_tokens: dict[int, object] = {}
    # Per root value id, the facts that preparing an operation reads from it: a table's attributes, such as a key switch's digit layout, or a material's token.
    root_facts: dict[int, object] = {}
    # Per root key material, its rotation step: a whole operation's preparation includes the Galois tables of its keys.
    root_steps: dict[int, object] = {}
    next_slot = argument_count
    table_cache: dict[object, _Table] = {}
    # One slot per distinct Tensor object: tables of different descriptions share their common parameters.
    tensor_slots: dict[int, int] = {}
    # The device's rounding state, which encoding and real-scalar arithmetic advance, has its own recipe.
    rounding = resources.rng.seed
    # Per constant slot, how a new process obtains its Tensor: ("table", description, index), ("material", symbol, index), ("plaintexts", group, 0) for a plaintext table (:func:`plaintext_group`), or (kind, request, index) for the tables of a whole operation (:func:`operation_tables`).
    sources: dict[int, tuple[str, object, int]] = {}
    for root in roots:
        if root.name == "fhelium_rns.table":
            description = cast(dict, _python(root.attributes["description"]))
            token = repr(sorted(description.items()))
            table = table_cache.get(token)
            if table is None:
                table = table_cache[token] = _table(resources, description)
            tensors: tuple[object, ...] = table.tensors
            root_attributes[len(slot_of)] = table.attributes
            root_facts[len(slot_of)] = repr(sorted(table.attributes.items()))
            root_kinds[len(slot_of)] = cast(str, description["kind"])
            # The automorphism a Galois table describes is its data; its layout follows the domain.
            root_tokens[len(slot_of)] = (
                ("galois", description.get("domain"))
                if description["kind"] == "galois"
                else token
            )
            origin: tuple[str, object] = ("table", dict(description))
        elif "members" in root.attributes:
            group = plaintext_group(root)
            tensors = (plaintext_table(group, materials),)
            root_tokens[len(slot_of)] = root_facts[len(slot_of)] = (
                "plaintexts",
                group["layout"],
            )
            origin = ("plaintexts", group)
        else:
            symbol = ir.StringAttr(root.attributes["symbol"]).value
            root_symbols[len(slot_of)] = symbol
            tensors = _payload(materials[symbol])
            root_tokens[len(slot_of)] = root_facts[len(slot_of)] = (
                _material_token(materials[symbol])
            )
            root_steps[len(slot_of)] = getattr(
                materials[symbol], "rotation_step", None
            )
            origin = ("material", symbol)
        slots = []
        for position, tensor in enumerate(tensors):
            slot = tensor_slots.get(id(tensor))
            if slot is None:
                slot = tensor_slots[id(tensor)] = next_slot
                next_slot += 1
                initial[slot] = tensor
                sources[slot] = (
                    _ROUNDING
                    if tensor is rounding
                    else (origin[0], origin[1], position)
                )
            slots.append(slot)
        slot_of.append(tuple(slots))
    statistics.roots_time = time.perf_counter() - start

    values: dict[int, object] = dict(initial)
    values.update(zip(range(argument_count), payloads))
    declared = [
        slot
        for slot, tensor in initial.items()
        if isinstance(tensor, torch.Tensor) and tensor.device.type == "meta"
    ]

    def declare(slot: int) -> None:
        # Fragments read only the layouts of declared materials.
        tensor = cast(torch.Tensor, initial[slot])
        with FakeTensorMode():
            values[slot] = torch.empty_strided(
                tuple(tensor.shape),
                tuple(tensor.stride()),
                dtype=tensor.dtype,
                device=device,
            )

    for slot in declared:
        declare(slot)
    device_slots: dict[tuple[int, torch.device], int] = {}

    def _device_slot(slot: int, target: torch.device) -> int:
        """The slot of table ``slot`` prepared for ``target``; arguments, results and materials keep their slot."""
        nonlocal next_slot
        source = sources.get(slot)
        tensor = values[slot]
        if (
            source is None
            or source[0] == "material"
            or not isinstance(tensor, torch.Tensor)
            or tensor.device == target
        ):
            return slot
        found = device_slots.get((slot, target))
        if found is None:
            kind, item, part = source
            target_resources = engine._dispatcher_for(target).device_resources
            tensors = (
                table_tensors(
                    target_resources, cast(Mapping[str, object], item)
                )
                if kind == "table"
                else operation_tables(
                    kind, target_resources, cast(Mapping[str, object], item)
                )
            )
            found = device_slots[(slot, target)] = next_slot
            next_slot += 1
            initial[found] = values[found] = tensors[part]
            sources[found] = (
                "device",
                {"device": str(target), "kind": kind, "item": item},
                part,
            )
        return found

    key_inputs: dict[object, _Prepared] = {}
    fragments: dict[object, Fragment] = {}
    tokens: dict[int, tuple] = {}
    fragment_tokens: dict[int, tuple] = {}
    shared_fragments = _SHARED_FRAGMENTS.setdefault(
        registry, weakref.WeakValueDictionary()
    )
    program: list[
        tuple[Fragment | NestedCall, tuple[int, ...], tuple[int, ...]]
    ] = []
    lower_time = 0.0
    count = len(calls)
    # An alias result shares its operand's slots.
    aliases = {
        index for index, op in enumerate(keys) if op.name == "fhelium_rns.alias"
    }
    nested: dict[int, NestedCall] = {}
    # The declaration of each called function, from its first call site.
    declarations: dict[str, str] = {}
    for index, op in enumerate(keys):
        if op.name != "fhelium_ckks.call":
            continue
        call = nested[index] = captured.calls[
            ir.StringAttr(op.attributes["callee"]).value
        ]
        types = tuple(
            str(operand.type)
            for operand in list(op.operands)[: call.ciphertexts]
        )
        if types != call.types:
            raise ValueError(
                f"the call of {call.name} passes Ciphertexts of types "
                f"{types}, but the called specialization takes {call.types}"
            )
    position = 0
    while position < count:
        key = calls[position]
        operand_count = calls[position + 1]
        operand_ids = calls[position + 2 : position + 2 + operand_count]
        position += 2 + operand_count
        result_count = calls[position]
        result_ids = calls[position + 1 : position + 1 + result_count]
        position += 1 + result_count
        if key in aliases:
            while len(slot_of) <= result_ids[0]:
                slot_of.append(())
            slot_of[result_ids[0]] = slot_of[operand_ids[0]]
            continue
        if key in nested:
            # A call of a separately compiled specialization reads the
            # Ciphertext payloads and the varying constants of its call site.
            call = nested[key]
            ciphertexts = call.ciphertexts
            inputs = [slot_of[i][0] for i in operand_ids[:ciphertexts]]
            operand_of = dict(
                zip(call.materials, operand_ids[ciphertexts:], strict=True)
            )
            for j in call.varying:
                kind, item, part = call.abi.recipes[j]
                if kind == "material":
                    inputs.append(slot_of[operand_of[cast(str, item)]][part])
                    continue
                # A plaintext table of the call site's members and of the
                # members that the specialization binds itself.
                group = cast(dict[str, Any], item)
                site = {
                    **group,
                    "symbol": f"{call.symbol}/{key}/{group['symbol']}",
                    "members": [
                        root_symbols[operand_of[member]]
                        if member in operand_of
                        else f"{call.symbol}/{member}"
                        for member in group["members"]
                    ],
                }
                table = plaintext_table(site, materials)
                initial[next_slot] = values[next_slot] = table
                sources[next_slot] = ("plaintexts", site, 0)
                if table.device.type == "meta":
                    declared.append(next_slot)
                    declare(next_slot)
                inputs.append(next_slot)
                next_slot += 1
            if call.symbol not in declarations:
                declarations[call.symbol] = call.declaration(
                    [
                        _nested_layout(cast(torch.Tensor, values[slot]))
                        for slot in inputs[ciphertexts:]
                    ]
                )
            for index, (slot, item) in enumerate(
                zip(inputs[:ciphertexts], call.arguments, strict=True)
            ):
                tensor = cast(torch.Tensor, values[slot])
                if tuple(tensor.shape) != item[0] or tensor.dtype != item[2]:
                    raise ValueError(
                        f"argument {index} of the call of {call.name} has "
                        f"shape {tuple(tensor.shape)}, but the called "
                        f"specialization takes {item[0]}"
                    )
            outputs = tuple(range(next_slot, next_slot + result_count))
            next_slot += result_count
            for result_id, slot, item in zip(
                result_ids, outputs, call.results, strict=True
            ):
                while len(slot_of) <= result_id:
                    slot_of.append(())
                slot_of[result_id] = (slot,)
                values[slot] = _nested_sample(item)
            program.append((call, tuple(inputs), outputs))
            continue

        # An operation runs on the device of its data operands and reads tables prepared for that device.
        op_device = next(
            (
                cast(torch.Tensor, values[s]).device
                for i in operand_ids
                for s in slot_of[i]
                if s not in initial
            ),
            device,
        )
        local_slot_of = slot_of
        op_resources = resources
        if op_device != device:
            op_resources = engine._dispatcher_for(op_device).device_resources
            local_slot_of = list(slot_of)
            for i in operand_ids:
                local_slot_of[i] = tuple(
                    _device_slot(s, op_device) for s in slot_of[i]
                )
        # Preparation reads the facts of the operand tables and materials, which the lowering key's opaque table types omit.
        cache_key = (
            key,
            tuple(root_facts.get(i) for i in operand_ids),
            op_device,
        )
        prepared = key_inputs.get(cache_key)
        if prepared is None:
            t0 = time.perf_counter()
            shared_keys = _SHARED_PREPARED.setdefault(
                op_resources, weakref.WeakKeyDictionary()
            ).setdefault(registry, {})
            operation = tokens.get(key)
            if operation is None:
                operation = tokens[key] = _operation_token(keys[key])
            shared_prepared = (
                operation,
                tuple(root_tokens.get(i) for i in operand_ids),
                tuple(root_steps.get(i) for i in operand_ids),
                tuple(
                    (s.shape, s.stride(), s.dtype, s.device)
                    if isinstance(s, torch.Tensor)
                    else type(s)
                    for i in operand_ids
                    for s in (values[j] for j in local_slot_of[i])
                ),
            )
            prepared = shared_keys.get(shared_prepared)
            statistics.content += time.perf_counter() - t0
            if prepared is None:
                t0 = time.perf_counter()
                prepared = _prepare_key(
                    keys[key],
                    operand_ids,
                    _Bindings(
                        local_slot_of,
                        values,
                        root_attributes,
                        root_kinds,
                        root_symbols,
                        materials,
                    ),
                    captured.parameters,
                    op_resources,
                    registry,
                )
                lower_time += time.perf_counter() - t0
                statistics.tables += time.perf_counter() - t0
                statistics.prepared += 1
                if len(shared_keys) >= _PREPARED_LIMIT:
                    del shared_keys[next(iter(shared_keys))]
                # Links share the tables and input arrangement; a lowering can read its link's IR, so a fragment that another link traces is lowered from that link's own preparation.
                shared_keys[shared_prepared] = (None, *prepared[1:])
            key_inputs[cache_key] = prepared
        lower, extra, arrange = prepared
        inputs: list[int] = (
            [s for i in operand_ids for s in local_slot_of[i]]
            if arrange is None
            else arrange(operand_ids, local_slot_of)
        )
        if extra:
            # Operation tables become slots that the key's calls share; one Tensor, such as a common parameter table or the rounding state, has one slot.
            if isinstance(extra, _KeyTables):
                shared = []
                for part, tensor in enumerate(extra.tensors):
                    slot = tensor_slots.get(id(tensor))
                    if slot is None:
                        slot = tensor_slots[id(tensor)] = next_slot
                        next_slot += 1
                        initial[slot] = values[slot] = tensor
                        sources[slot] = (
                            _ROUNDING
                            if tensor is rounding
                            else (extra.kind, extra.request, part)
                        )
                    shared.append(slot)
                table_slots = tuple(shared)
                key_inputs[cache_key] = (lower, table_slots, arrange)
                extra = table_slots
            inputs.extend(cast("tuple[int, ...]", extra))
        samples = tuple(values[i] for i in inputs)
        layouts = (
            cache_key,
            tuple(
                (
                    s.shape,
                    s.stride(),
                    s.dtype,
                    s.device,
                    s.is_pinned() if s.device.type == "cpu" else False,
                )
                for s in samples
                if isinstance(s, torch.Tensor)
            ),
        )
        fragment = fragments.get(layouts)
        if fragment is None:
            t0 = time.perf_counter()
            operation = fragment_tokens.get(key)
            if operation is None:
                operation = fragment_tokens[key] = _operation_token(
                    keys[key], steps=False
                )
            shared = (
                operation,
                tuple(root_tokens.get(i) for i in operand_ids),
                layouts[1],
            )
            fragment = shared_fragments.get(shared)
            statistics.content += time.perf_counter() - t0
            if fragment is None:
                t0 = time.perf_counter()
                if lower is None:
                    t1 = time.perf_counter()
                    lower = _prepare_key(
                        keys[key],
                        operand_ids,
                        _Bindings(
                            local_slot_of,
                            values,
                            root_attributes,
                            root_kinds,
                            root_symbols,
                            materials,
                        ),
                        captured.parameters,
                        op_resources,
                        registry,
                    )[0]
                    key_inputs[cache_key] = (lower, *key_inputs[cache_key][1:])
                    statistics.prepared += 1
                    statistics.tables += time.perf_counter() - t1
                fragment = shared_fragments[shared] = _trace_fragment(
                    lower, samples
                )
                lower_time += time.perf_counter() - t0
                statistics.traced += 1
            fragments[layouts] = fragment
        outputs = tuple(range(next_slot, next_slot + result_count))
        next_slot += result_count
        for result_id, slot in zip(result_ids, outputs):
            while len(slot_of) <= result_id:
                slot_of.append(())
            slot_of[result_id] = (slot,)
        # Later fragments are traced on the result layouts; the program runs once all its kernels are compiled.
        values.update(zip(outputs, fragment.results))
        program.append((fragment, tuple(inputs), outputs))
    statistics.operations = len(program)
    statistics.fragments = len(fragments)
    statistics.fused_fragments = sum(
        keys[
            cast("tuple[tuple[int, object, object], object]", layouts)[0][0]
        ].name
        == "fhelium_rns.fused"
        for layouts in fragments
    )
    statistics.lower = lower_time

    output_slots = [slot_of[i][0] for i in output_ids]
    last_use: dict[int, int] = {}
    for index, (_, used, _) in enumerate(program):
        for slot in used:
            last_use[slot] = index
    keep = set(initial) | set(output_slots)
    releases: list[list[int]] = [[] for _ in program]
    for slot, index in last_use.items():
        if slot not in keep:
            releases[index].append(slot)
    result_types = [
        value_state(t)
        for t in ir.FunctionType(
            ir.TypeAttr(function.attributes["function_type"]).value
        ).results
    ]
    linked = LinkedFunction(
        parameters=captured.parameters,
        slots=next_slot,
        initial=initial,
        arguments=range(argument_count),
        program=program,
        releases=[tuple(r) for r in releases],
        outputs=list(zip(output_slots, result_types)),
        structure=captured.outputs,
        fragments=fragments,
        statistics=statistics,
        sources=sources,
        entries=source_entries(function),
    )
    linked.declarations = declarations
    linked.samples = tuple(cast(torch.Tensor, p) for p in payloads)
    linked.result_layouts = tuple(
        torch.empty_strided(
            tuple(sample.shape),
            tuple(sample.stride()),
            dtype=sample.dtype,
            device="meta",
        )
        for sample in (
            cast(torch.Tensor, values[slot]) for slot in output_slots
        )
    )
    linked.declared = {
        slot: cast(torch.Tensor, values[slot]) for slot in declared
    }
    t0 = time.perf_counter()
    if device.type == "cuda":
        statistics.compiled = _compile_kernels(fragments.values(), device)
    statistics.kernels = time.perf_counter() - t0
    if not execute:
        return linked, None
    t0 = time.perf_counter()
    # The first execution runs the function that later calls use, so its plan, Runner and arena serve them.
    planned = linked.schedule(captured.context)
    if graph and device.type == "cuda":
        planned = planned.graphed(None, adaptive=graph == "auto")
    outputs, statistics.build, statistics.run = first_call(
        planned, lambda: planned(*payloads, *linked.constants), device
    )
    data = cast("list[torch.Tensor]", list(outputs))
    statistics.execute = time.perf_counter() - t0
    return linked, _wrap(linked, data)


def _compile_kernels(
    fragments: Iterable[Fragment], device: torch.device
) -> int:
    """Compile in the compilation pool the Triton kernels the fragments launch; return the number of new compilations."""
    from fhelium.backend.triton._warm import compile_records

    with torch.cuda.device(device):
        return compile_records(
            launch
            for fragment in fragments
            for launch in fragment.builder.launches
        )


def _wrap(linked: LinkedFunction, data: list[torch.Tensor]) -> Any:
    results = [
        Ciphertext._from_fields(
            data=tensor,
            scale=state.scale,
            prime_ids=state.prime_ids,
            polynomial_domain=cast(Any, state.polynomial_domain),
            modulus_basis="Q",
            residue_representation=cast(Any, state.residue_representation),
        )
        for tensor, (_, state) in zip(data, linked.outputs)
    ]
    return _structure(linked.structure, results)


def _structure(item: Any, results: list[Ciphertext]) -> Any:
    """Rebuild the output structure ``item`` of result indices from ``results``."""
    if isinstance(item, int):
        return results[item]
    return type(item)(_structure(entry, results) for entry in item)


def _prime_ids(
    parameters: CkksParameters, type_: ir.Type
) -> tuple[int, ...] | None:
    state = value_state(type_)
    if state.kind is None or not state.prime_ids:
        return None
    return state.prime_ids


@dataclass
class _Bindings:
    """Link state that key preparation reads: value slots, slot values, table facts and materials."""

    slot_of: list[tuple[int, ...]]
    values: dict[int, object]
    root_attributes: Mapping[int, dict[str, object]]
    root_kinds: Mapping[int, str]
    root_symbols: Mapping[int, str]
    materials: Mapping[str, object]


@dataclass(frozen=True)
class _KeyTables:
    """Tables of one whole operation and the request of kind ``kind`` that derives them (:func:`operation_tables`)."""

    tensors: tuple[torch.Tensor, ...]
    request: dict[str, object]
    kind: str = "key_switch"

    def __len__(self) -> int:
        return len(self.tensors)


_Arrange = Callable[[Sequence[int], list[tuple[int, ...]]], list[int]]
_Prepared = tuple[
    Callable, "tuple[object, ...] | _KeyTables", "_Arrange | None"
]


def _material(op_value: ir.Value, materials: Mapping[str, object]) -> Any:
    owner = cast(ir.Operation, op_value.owner)
    return materials[ir.StringAttr(owner.attributes["symbol"]).value]


def _prepare_key(
    op: ir.Operation,
    operand_ids: Sequence[int],
    bindings: _Bindings,
    parameters: CkksParameters,
    resources,
    registry,
) -> _Prepared:
    """Return the fragment lowering of one key, the key-switch tables it appends and its input arrangement."""

    name = op.name
    if name in _KEY_SWITCHES:
        return _prepare_key_switch(op, bindings.materials, resources, registry)
    if name == "fhelium_ckks.rotate_many":
        return _prepare_rotate_many(op, bindings.materials, resources, registry)
    if name == "fhelium_ckks.rotation_sum":
        return _prepare_rotation_sum(
            op, bindings.materials, resources, registry
        )
    if name in {
        "fhelium_ckks.modulus_raise",
        "fhelium_ckks.encapsulated_modulus_raise",
    }:
        return _prepare_modulus_raise(
            op, bindings.materials, resources, registry
        )
    if name in {"fhelium_ckks.add_scalar", "fhelium_ckks.multiply_scalar"}:
        return _prepare_scalar(op, parameters, resources, registry)
    if name in {
        "fhelium_dist.all_reduce_add_ciphertext",
        "fhelium_dist.broadcast",
        "fhelium_dist.all_gather",
        "fhelium_dist.gather",
        "fhelium_memory.transfer",
    }:
        return _prepare_resource_operation(
            op,
            bindings.materials,
            parameters,
            resources,
            registry,
            bindings.root_symbols.get(operand_ids[-1]),
        )
    if name == "fhelium_rns.fused":
        return _prepare_fused(
            op, operand_ids, bindings, parameters, resources, registry
        )
    table_attributes: dict[str, object] = {}
    for operand_id in operand_ids:
        table_attributes.update(bindings.root_attributes.get(operand_id, {}))
    if name == "fhelium_rns.key_switch_digit_product":
        table_attributes.update(_key_attributes(op, bindings.materials))
        return (
            _generic_lowering(op, table_attributes, parameters, registry),
            (),
            _key_product_order,
        )
    return (
        _generic_lowering(op, table_attributes, parameters, registry),
        (),
        None,
    )


@dataclass
class _KeyView:
    """Operand view of a key product whose key is ``key``."""

    key: ir.Value

    @property
    def operands(self) -> tuple[ir.Value, ir.Value]:
        return (self.key, self.key)


@lru_cache(maxsize=4096)
def _is_key(type_: ir.Type) -> bool:
    # Types are uniqued, and printing a key type with its prime rows is slow.
    return str(type_).startswith("!fhelium_ckks.key")


def _key_attributes(
    op: Any, materials: Mapping[str, object]
) -> dict[str, object]:
    """``key_rounds`` of a compact key, whose seed operand follows the parameters."""
    key = _material(op.operands[1], materials)
    if getattr(key, "is_expanded", True):
        return {}
    return {"key_rounds": key.generated_rounds}


def _key_product_order(operand_ids, slot_of) -> list[int]:
    """Digit, key data, parameters, then the seed of a compact key."""
    digit, key, parameters = (slot_of[i] for i in operand_ids)
    return [*digit, key[0], *parameters, *key[1:]]


def _key_switch_tables(
    resources, source: Sequence[int], attributes, key, *, rescale=False
):
    moddown = str(attributes.get("moddown_rounding", "nearest"))
    conversion = str(attributes.get("basis_conversion", "exact"))
    output_domain = str(attributes.get("output_domain", "coefficient"))
    request: dict[str, object] = {
        "source_ids": list(source),
        "moddown_rounding": moddown,
        "basis_conversion": conversion,
        "rescale": rescale,
        "rescale_rounding": str(attributes.get("rescale_rounding", "nearest")),
        "output_domain": output_domain,
        "key_prime_ids": list(getattr(key, "prime_ids")),
        "digit_prime_ids": [list(d) for d in getattr(key, "digit_prime_ids")],
    }
    tensors, facts = key_switch_operands(resources, request)
    common: dict[str, object] = {
        "key_rounds": getattr(key, "generated_rounds"),
        "moddown_rounding": moddown,
        "basis_conversion": conversion,
    }
    return tensors, facts, common, output_domain, request


def key_switch_operands(resources, request: Mapping[str, object]):
    """The key-switch tables and facts of ``resources`` for one ``_key_switch_tables`` request."""
    return resources.key_switch_operands(
        tuple(cast(Sequence[int], request["source_ids"])),
        moddown_rounding=str(request["moddown_rounding"]),
        basis_conversion=str(request["basis_conversion"]),
        rescale=bool(request["rescale"]),
        rescale_rounding=str(request["rescale_rounding"]),
        output_domain=str(request["output_domain"]),
        key_prime_ids=tuple(cast(Sequence[int], request["key_prime_ids"])),
        digit_prime_ids=tuple(
            tuple(d)
            for d in cast(Sequence[Sequence[int]], request["digit_prime_ids"])
        ),
    )


def operation_tables(
    kind: str, resources, request: Mapping[str, object]
) -> tuple[torch.Tensor, ...]:
    """The tables of one whole operation: ``key_switch`` (:func:`key_switch_operands`), ``rotation_sum``, ``modulus_raise``, ``encapsulation`` or ``scalar`` requests.

    The ``galois_elements`` of a ``key_switch`` or ``rotation_sum`` request contribute their Galois tables (:meth:`~fhelium.backend.ckks.materialization.CkksDeviceResources.galois_tables`) before the key-switch tables.

    A ``scalar`` request yields the RNS parameters of its ``prime_ids`` and the device's rounding state, which real-scalar arithmetic advances; a ``rounding`` request yields the rounding state alone.
    """
    if kind == "rounding":
        return (resources.rng.seed,)
    if kind == "rotation_sum":
        return (
            *_request_galois(resources, request),
            *_rotation_sum_tables(resources, request).tensors.values(),
        )
    if kind == "key_switch":
        return (
            *_request_galois(resources, request),
            *key_switch_operands(resources, request)[0].values(),
        )
    if kind == "scalar":
        prime_ids = tuple(cast(Sequence[int], request["prime_ids"]))
        return (
            resources.rns_context.rns_parameters_for_prime_ids(prime_ids),
            resources.rng.seed,
        )
    return tuple(_raise_operands(kind, resources, request)[0].values())


# The recipe of the device's rounding state: the random stream state that encoding and real-scalar arithmetic advance.
_ROUNDING: tuple[str, object, int] = ("rounding", {}, 0)


def _raise_operands(kind: str, resources, request: Mapping[str, object]):
    source, target = (
        tuple(cast(Sequence[int], request["source_ids"])),
        tuple(cast(Sequence[int], request["target_ids"])),
    )
    if kind == "modulus_raise":
        return resources.modulus_raise_operands(source, target)
    return resources.encapsulated_modulus_raise_operands(
        source,
        target,
        tuple(cast(Sequence[int], request["low_p_moduli"])),
        int(cast(int, request["return_prime"])),
        tuple(cast(Sequence[int], request["return_p_moduli"])),
        rounding=str(request["moddown_rounding"]),
    )


def _prepare_modulus_raise(op, materials, resources, registry) -> _Prepared:
    """Centered or encapsulated modulus raise: the value, for encapsulation the low and return key data and then their seeds, then the tables."""
    attributes = _attributes(op)
    attributes.pop("implementation", None)
    encapsulated = op.name == "fhelium_ckks.encapsulated_modulus_raise"
    request: dict[str, object] = {
        "source_ids": list(value_state(op.operands[0].type).prime_ids),
        "target_ids": list(value_state(op.results[0].type).prime_ids),
    }
    if encapsulated:
        request.update(
            low_p_moduli=list(cast(Sequence[int], attributes["low_p_moduli"])),
            return_prime=int(cast(int, attributes["return_prime"])),
            return_p_moduli=list(
                cast(Sequence[int], attributes["return_p_moduli"])
            ),
            moddown_rounding=str(attributes.get("moddown_rounding", "nearest")),
        )
        attributes["moddown_rounding"] = request["moddown_rounding"]
    kind = "encapsulation" if encapsulated else "modulus_raise"
    tensors, facts = _raise_operands(kind, resources, request)
    keys = (
        [_material(value, materials) for value in list(op.operands)[1:3]]
        if encapsulated
        else []
    )
    seeds = sum(len(_payload(key)) - 1 for key in keys)
    invocation_attributes = {
        **facts,
        **attributes,
        "parameter_names": tuple(tensors),
    }
    if encapsulated:
        invocation_attributes["key_rounds"] = getattr(
            keys[0], "generated_rounds"
        )
    operand_count = 1 + len(keys) + seeds + len(tensors)
    invocation = OperationInvocation._from_eager(
        op.name, operand_count, 1, invocation_attributes, ("Q",)
    )
    selected = registry.resolve(op.name, requested=None)

    def lower_raise(builder, values):
        return selected.lower(invocation, values, (), builder)

    def arrange(operand_ids, slot_of):
        keyed = [slot_of[i] for i in operand_ids[1:]]
        return [
            *slot_of[operand_ids[0]],
            *(slots[0] for slots in keyed),
            *(slots[1] for slots in keyed if len(slots) > 1),
        ]

    return (
        lower_raise,
        _KeyTables(tuple(tensors.values()), request, kind),
        arrange if encapsulated else None,
    )


def _prepare_scalar(op, parameters, resources, registry) -> _Prepared:
    """Real-scalar addition or multiplication: the ciphertext, then its row parameters and the rounding state."""
    attributes = _attributes(op)
    attributes.pop("implementation", None)
    prime_ids = cast(
        tuple[int, ...], _prime_ids(parameters, op.operands[0].type)
    )
    request: dict[str, object] = {"prime_ids": list(prime_ids)}
    tensors = operation_tables("scalar", resources, request)
    invocation = OperationInvocation._from_eager(
        op.name, 1 + len(tensors), 1, attributes, ("Q", None, None)
    )
    selected = registry.resolve(op.name, requested=None)

    def lower_scalar(builder, values):
        return selected.lower(invocation, values, (), builder)

    return lower_scalar, _KeyTables(tensors, request, "scalar"), None


def _prepare_resource_operation(
    op, materials, parameters, resources, registry, group_symbol: str | None
) -> _Prepared:
    """A collective over its process-group material, or a transfer to its ``device`` attribute."""
    from fhelium.backend.distributed.resources import (
        PROCESS_GROUP_RESOURCE_KIND,
    )
    from fhelium.backend.memory.resources import DEVICE_RESOURCE_KIND
    from fhelium.backend.resources import BoundResource

    attributes = _attributes(op)
    attributes.pop("implementation", None)
    if op.name == "fhelium_memory.transfer":
        target = torch.device(cast(str, attributes["device"]))
        bound = BoundResource(str(target), DEVICE_RESOURCE_KIND, target)
    else:
        # The operation represents a lowering key shared by same-type
        # calls; the current call's operand identifies its bound group.
        symbol = cast(str, group_symbol)
        bound = BoundResource(
            symbol, PROCESS_GROUP_RESOURCE_KIND, materials[symbol]
        )
        if op.name == "fhelium_dist.all_reduce_add_ciphertext":
            prime_ids = cast(
                tuple[int, ...], _prime_ids(parameters, op.operands[0].type)
            )
            attributes["moduli"] = tuple(
                parameters.primes[i] for i in prime_ids
            )
        elif op.name == "fhelium_dist.broadcast" and len(op.operands) == 1:
            _, layout = _value_state(
                op.results[0].type, resources, parameters, None, "", ""
            )
            attributes.update(
                shape=layout["shape"],
                dtype=resources.rns_context.dtype,
                device=resources.rns_context.device,
            )
    count = len(op.operands) - (op.name != "fhelium_memory.transfer")
    invocation = OperationInvocation._from_eager(
        op.name, count, len(op.results), attributes
    )
    selected = registry.resolve(op.name, requested=None)

    def lower_resource(builder, values):
        return selected.lower(
            invocation, tuple(values[:count]), (bound,), builder
        )

    return lower_resource, (), None


def constant_tensors(
    recipes: Sequence[tuple[str, object, int]],
    resources,
    materials: Mapping[str, object],
    resources_for: Callable[[torch.device], Any] | None = None,
) -> tuple[object, ...]:
    """Obtain the constant arguments that ``recipes`` (:attr:`LinkedFunction.constant_sources`) describe from ``resources`` and ``materials``.

    A ``device`` recipe names a table of an operation that runs on another device; ``resources_for`` returns the Backend resources of that device, such as ``lambda d: engine._dispatcher_for(d).device_resources``.
    """
    import json

    found: dict[tuple[str, str], tuple[object, ...]] = {}
    constants = []
    for kind, item, position in recipes:
        token = (kind, json.dumps(item, sort_keys=True))
        tensors = found.get(token)
        if tensors is None:
            if kind == "material":
                tensors = _payload(materials[cast(str, item)])
            elif kind == "plaintexts":
                tensors = (
                    plaintext_table(
                        cast(Mapping[str, object], item), materials
                    ),
                )
            elif kind == "table":
                tensors = table_tensors(
                    resources, cast(Mapping[str, object], item)
                )
            elif kind == "device":
                if resources_for is None:
                    raise ValueError(
                        "A constant of another device requires resources_for"
                    )
                recipe = cast(Mapping[str, object], item)
                target = resources_for(
                    torch.device(cast(str, recipe["device"]))
                )
                inner = cast(Mapping[str, object], recipe["item"])
                tensors = (
                    table_tensors(target, inner)
                    if recipe["kind"] == "table"
                    else operation_tables(
                        cast(str, recipe["kind"]), target, inner
                    )
                )
            else:
                tensors = operation_tables(
                    kind, resources, cast(Mapping[str, object], item)
                )
            found[token] = tensors
        constants.append(tensors[position])
    return tuple(constants)


def _prepare_key_switch(op, materials, resources, registry) -> _Prepared:
    implementation = _KEY_SWITCHES[op.name]
    attributes = _attributes(op)
    key = _material(op.operands[1], materials)
    source = value_state(op.operands[0].type).prime_ids
    rescale = bool(attributes.get("rescale", False))
    tensors, facts, common, output_domain, request = _key_switch_tables(
        resources, source, attributes, key, rescale=rescale
    )
    invocation_attributes: dict[str, object] = {
        **common,
        "input_domain": value_state(op.operands[0].type).polynomial_domain,
        "output_domain": output_domain,
        **key_switch_runtime_attributes(facts),
        "parameter_names": tuple(tensors),
    }
    if op.name == "fhelium_ckks.rotate":
        invocation_attributes["rotation_step"] = getattr(key, "rotation_step")
        request["galois_elements"] = _galois_elements(
            resources, (getattr(key, "rotation_step"),)
        )
    else:
        invocation_attributes["rescale"] = rescale
        invocation_attributes["rescale_rounding"] = attributes.get(
            "rescale_rounding", "nearest"
        )
    if op.name == "fhelium_ckks.conjugate":
        request["galois_elements"] = [
            2 * resources.rns_context.parameters.ring.N - 1
        ]
    galois = _request_galois(resources, request)
    operand_count = 1 + len(_payload(key)) + len(galois) + len(tensors)
    invocation = OperationInvocation._from_eager(
        op.name,
        operand_count,
        1,
        invocation_attributes,
        ("Q",) + (None,) * (operand_count - 1),
    )
    selected = registry.resolve(op.name, requested=implementation)

    def lower_key_switch(builder, values):
        return selected.lower(invocation, values, (), builder)

    return (
        lower_key_switch,
        _KeyTables((*galois, *tensors.values()), request),
        None,
    )


def _rotation_sum_tables(resources, request: Mapping[str, object]):
    layout = request.get("key_prime_ids")
    return resources.rotation_sum_tables(
        tuple(cast(Sequence[int], request["source_ids"])),
        rescale=bool(request["rescale"]),
        rounding=str(request["moddown_rounding"]),
        basis_conversion=str(request["basis_conversion"]),
        key_prime_ids=None
        if layout is None
        else tuple(cast(Sequence[int], layout)),
        digit_prime_ids=None
        if layout is None
        else tuple(
            tuple(d)
            for d in cast(Sequence[Sequence[int]], request["digit_prime_ids"])
        ),
    )


def _prepare_rotation_sum(op, materials, resources, registry) -> _Prepared:
    """A whole rotation sum: the sources, the keys of the nonzero steps, the seeds of compact keys, then the rotation-sum tables of the source basis and key layout."""
    view = op.opview
    sources, key_values = list(view.sources), list(view.keys)
    keys = [_material(value, materials) for value in key_values]
    attributes = _attributes(op)
    state = value_state(sources[0].type)
    request: dict[str, object] = {
        "source_ids": list(state.prime_ids),
        "rescale": bool(attributes.get("rescale", False)),
        "moddown_rounding": str(attributes.get("moddown_rounding", "nearest")),
        "basis_conversion": str(attributes.get("basis_conversion", "exact")),
    }
    if keys:
        request["key_prime_ids"] = list(getattr(keys[0], "prime_ids"))
        request["digit_prime_ids"] = [
            list(d) for d in getattr(keys[0], "digit_prime_ids")
        ]
    tables = _rotation_sum_tables(resources, request)
    request["galois_elements"] = _galois_elements(
        resources, cast(Sequence[int], attributes["steps"])
    )
    galois = _request_galois(resources, request)
    seeds = sum(len(_payload(key)) - 1 for key in keys)
    invocation_attributes = {
        **tables.attributes,
        "source_count": len(sources),
        "rotation_steps": tuple(cast(Sequence[int], attributes["steps"])),
        "key_rounds": getattr(keys[0], "generated_rounds") if keys else 0,
        "input_domain": state.polynomial_domain,
        "output_domain": "coefficient",
        "parameter_names": tuple(tables.tensors),
    }
    invocation = OperationInvocation._from_eager(
        op.name,
        len(sources) + len(keys) + seeds + len(galois) + len(tables.tensors),
        1,
        invocation_attributes,
    )
    selected = registry.resolve(op.name, requested=None)

    def lower_rotation_sum(builder, values):
        return selected.lower(invocation, values, (), builder)

    count = len(sources)

    def arrange(operand_ids, slot_of):
        keyed = [slot_of[i] for i in operand_ids[count:]]
        return [
            *(s for i in operand_ids[:count] for s in slot_of[i]),
            *(slots[0] for slots in keyed),
            *(slots[1] for slots in keyed if len(slots) > 1),
        ]

    return (
        lower_rotation_sum,
        _KeyTables(
            (*galois, *tables.tensors.values()), request, "rotation_sum"
        ),
        arrange,
    )


def _prepare_rotate_many(op, materials, resources, registry) -> _Prepared:
    """Hoisted rotations of one source: the source, the key data, the seeds of compact keys, then the key-switch tables."""
    attributes = _attributes(op)
    keys = [_material(value, materials) for value in list(op.operands)[1:]]
    source = value_state(op.operands[0].type).prime_ids
    tensors, facts, common, output_domain, request = _key_switch_tables(
        resources, source, attributes, keys[0]
    )
    seeds = sum(len(_payload(key)) - 1 for key in keys)
    steps = tuple(getattr(key, "rotation_step") for key in keys)
    request["galois_elements"] = _galois_elements(resources, steps)
    galois = _request_galois(resources, request)
    invocation_attributes = {
        **common,
        "output_domain": output_domain,
        "rotation_steps": steps,
        **key_switch_runtime_attributes(facts),
        "parameter_names": tuple(tensors),
    }
    operand_count = 1 + len(keys) + seeds + len(galois) + len(tensors)
    invocation = OperationInvocation._from_eager(
        "fhelium_ckks.rotate_many",
        operand_count,
        len(keys),
        invocation_attributes,
        ("Q",),
    )
    selected = registry.resolve(
        "fhelium_ckks.rotate_many", requested="native-rotate-many-hoisted"
    )

    def lower_rotate_many(builder, values):
        return selected.lower(invocation, values, (), builder)

    def arrange(operand_ids, slot_of):
        keyed = [slot_of[i] for i in operand_ids[1:]]
        return [
            *slot_of[operand_ids[0]],
            *(slots[0] for slots in keyed),
            *(slots[1] for slots in keyed if len(slots) > 1),
        ]

    return (
        lower_rotate_many,
        _KeyTables((*galois, *tensors.values()), request),
        arrange,
    )


_BROADCASTING = frozenset(
    (
        "fhelium_rns.add_standard",
        "fhelium_rns.subtract_standard",
        "fhelium_rns.tensor_product",
        "fhelium_rns.add_plaintext",
        "fhelium_rns.multiply_plaintext",
        "fhelium_rns.add_compressed_plaintext",
        "fhelium_rns.multiply_compressed_plaintext",
    )
)
"""Operations whose Tensor operands broadcast right-aligned over every axis before the prime and coefficient axes."""


def _batch_pads(op: ir.Operation) -> tuple[int, ...]:
    """Size-one axes to insert after the component axis of each operand of a broadcasting operation.

    The result batch shape broadcasts the operand batch shapes right-aligned. An operand with a component axis and a smaller batch rank receives size-one axes after its component axis, so that the Tensor broadcast over all leading axes aligns its batch axes with the result's.
    """
    rank = len(value_state(op.results[0].type).batch_shape)
    pads = []
    for operand in op.operands:
        state = value_state(operand.type)
        axis = state.kind == "ciphertext" and state.component_count > 1
        pads.append(rank - len(state.batch_shape) if axis else 0)
    return tuple(pads) if any(pads) else ()


def _unsqueezed(value, pad: int):
    for _ in range(pad):
        value = value.unsqueeze(1)
    return value


def _generic_lowering(
    op: ir.Operation,
    table_attributes: Mapping[str, object],
    parameters: CkksParameters,
    registry,
) -> Callable:
    """Lower one RNS or NTT operation through the registry's default implementation, or the one its `implementation` attribute names."""
    name = op.name
    attributes = _attributes(op)
    requested = cast("str | None", attributes.pop("implementation", None))
    attributes.update(table_attributes)
    if name in {"fhelium_ckks.stack_batch", "fhelium_ckks.select_batch"}:
        # The batch axes of a ciphertext payload follow its component axis.
        state = value_state(op.operands[0].type)
        dim = (
            cast(int, attributes.get("dim", 0))
            if name.endswith("select_batch")
            else 0
        )
        dim = (
            dim % len(state.batch_shape)
            if name.endswith("select_batch")
            else dim
        )
        attributes["dim"] = dim + (state.kind == "ciphertext")
    operand_prime_ids = tuple(
        _prime_ids(parameters, operand.type) for operand in op.operands
    )
    result_prime_ids = tuple(
        _prime_ids(parameters, result.type) for result in op.results
    )
    selected = registry.resolve(name, requested=requested)
    result_count = len(op.results)
    pads = _batch_pads(op) if name in _BROADCASTING else ()

    def lower_operation(builder, values):
        if pads:
            # Only ciphertext operands, which precede any expanded plaintext
            # payloads, receive axes.
            values = (
                *(_unsqueezed(v, pad) for v, pad in zip(values, pads)),
                *values[len(pads) :],
            )
        invocation = OperationInvocation(
            operation=name,
            operand_count=len(values),
            result_count=result_count,
            attributes=attributes,
            operand_prime_ids=(
                *operand_prime_ids,
                *((None,) * (len(values) - len(operand_prime_ids))),
            )[: len(values)],
            result_prime_ids=result_prime_ids,
        )
        return selected.lower(invocation, values, (), builder)

    return lower_operation


def _distinct_slots(operand_ids, slot_of) -> list[int]:
    seen: dict[int, None] = {}
    for operand_id in operand_ids:
        for slot in slot_of[operand_id]:
            seen.setdefault(slot)
    return list(seen)


def _tensor_state(sample: torch.Tensor) -> dict[str, object]:
    return {
        "shape": tuple(sample.shape),
        "strides": tuple(sample.stride()),
        "dtype": str(sample.dtype),
        "device": str(sample.device),
    }


def _value_state(
    type_: ir.Type,
    resources,
    parameters: CkksParameters,
    sample: torch.Tensor | None,
    device: str,
    dtype: str,
    qp_ids: tuple[int, ...] | None = None,
) -> tuple[Any, dict[str, object]]:
    """Fused-region kind and state of a CKKS value type.

    A QP value has the rows ``qp_ids`` of the region's key, or without a key the primes of its Q basis followed by the spare pool primes. A one-component ciphertext is a polynomial of a key switch or of componentwise arithmetic; its storage has no component axis.
    """
    state = value_state(type_)
    if state.modulus_basis == "QP" and qp_ids is not None:
        prime_ids = qp_ids
    else:
        prime_ids = resources.rns_context.rns_layout.prime_ids(
            state.prime_ids, include_p=state.modulus_basis == "QP"
        )
    n = 1 << parameters.ring.logN
    fields: dict[str, object] = {
        "prime_ids": tuple(prime_ids),
        "polynomial_domain": state.polynomial_domain,
        "residue_representation": state.residue_representation,
        "basis": state.modulus_basis,
        "batch_shape": tuple(state.batch_shape),
    }
    kind = "polynomial"
    if state.kind == "ciphertext" and state.component_count > 1:
        fields["components"] = state.component_count
        shape = (state.component_count, *state.batch_shape, len(prime_ids), n)
    elif state.kind == "compressed_plaintext":
        kind = "compressed"
        fields["unique_count"] = state.unique_count
        fields["compression_layout"] = cast(str, state.compression_layout)
        shape = (*state.batch_shape, len(prime_ids), state.unique_count)
    else:
        shape = (*state.batch_shape, len(prime_ids), n)
    fields["ring_dimension"] = n
    fields.update(
        _tensor_state(sample)
        if sample is not None
        else {"shape": shape, "dtype": dtype, "device": device}
    )
    return kind, fields


_PREPARED_FUSIONS: dict[tuple[object, ...], Any] = {}
_PREPARED_FUSION_LIMIT = 4096


def _prepare_fused(
    op: ir.Operation,
    operand_ids: Sequence[int],
    bindings: _Bindings,
    parameters: CkksParameters,
    resources,
    registry,
) -> _Prepared:
    """Lower a fused region through the fusion implementation it names.

    The fusion implementation reads the region as a :class:`~fhelium.backend.fusion.FusedRegion` whose inputs are the region's distinct input Tensors. A region the implementation does not accept runs its operations one by one.
    """
    from fhelium.backend.ntt._selection import select_policy, table_layout

    slot_of, values = bindings.slot_of, bindings.values
    slots = _distinct_slots(operand_ids, slot_of)
    position = {slot: index for index, slot in enumerate(slots)}
    sample = next(
        cast(torch.Tensor, values[slot_of[i][0]])
        for operand, i in zip(op.operands, operand_ids, strict=True)
        if value_state(operand.type).kind == "ciphertext"
    )
    device, dtype = str(sample.device), str(sample.dtype)
    # QP values have the key rows that the region's key products address: Q rows from key_row_start and P rows from key_p_row_start.
    qp_ids = None
    for operand, i in zip(op.operands, operand_ids, strict=True):
        if _is_key(operand.type) and bindings.root_kinds.get(i) is None:
            key_ids = tuple(
                getattr(_material(operand, bindings.materials), "prime_ids")
            )
            facts: dict[str, object] = {}
            for j in operand_ids:
                facts.update(bindings.root_attributes.get(j, {}))
            qp_ids = key_rows(key_ids, facts)
            break
    inputs: list[Any] = [None] * len(slots)
    expanded: set[int] = set()
    table_attributes: list[dict[str, object]] = []
    for operand, operand_id in zip(op.operands, operand_ids, strict=True):
        own = slot_of[operand_id]
        kind = bindings.root_kinds.get(operand_id)
        table_attributes.append(
            dict(bindings.root_attributes.get(operand_id, {}))
        )
        for number, slot in enumerate(own):
            tensor = cast(torch.Tensor, values[slot])
            if inputs[position[slot]] is not None:
                continue
            if (
                kind is None
                and value_state(operand.type).kind == "compressed_plaintext"
            ):
                # Compressed rows, then the implicit rows of a sparse layout.
                if number == 0:
                    value = RegionValue(
                        *_value_state(
                            operand.type,
                            resources,
                            parameters,
                            tensor,
                            device,
                            dtype,
                            qp_ids,
                        )
                    )
                else:
                    # Generated code reads the implicit rows as [*batch, limb, 1].
                    value = RegionValue(
                        "compressed", _tensor_state(tensor.unsqueeze(-1))
                    )
                    expanded.add(position[slot])
            elif kind is None and not _is_key(operand.type):
                value = RegionValue(
                    *_value_state(
                        operand.type,
                        resources,
                        parameters,
                        tensor,
                        device,
                        dtype,
                        qp_ids,
                    )
                )
            elif kind is None and number == 0:
                # Key data with the key's prime rows.
                key = _material(operand, bindings.materials)
                value = RegionValue(
                    "key",
                    {
                        **_tensor_state(tensor),
                        "prime_ids": tuple(getattr(key, "prime_ids")),
                    },
                )
            elif kind == "rns_parameters" or (
                kind == "ntt_operands" and number == 0
            ):
                value = RegionValue("parameters", _tensor_state(tensor))
            else:
                value = RegionValue("table", _tensor_state(tensor))
            inputs[position[slot]] = value
    implementation_name = ir.StringAttr(op.attributes["implementation"]).value
    region = FusedRegion(
        tuple(inputs),
        (),
        (),
        implementation_name,
        ir.IntegerAttr(op.attributes["montgomery_sites"]).value,
    )
    mlir_body = op.regions[0].blocks[0]
    env: dict[ir.Value, list] = {}
    order: dict[ir.Value, tuple[int, ...]] = {}
    for argument, operand_id in zip(
        mlir_body.arguments, operand_ids, strict=True
    ):
        env[argument] = [inputs[position[s]] for s in slot_of[operand_id]]
        order[argument] = tuple(position[s] for s in slot_of[operand_id])
    attributes_of = {
        argument: attrs
        for argument, attrs in zip(
            mlir_body.arguments, table_attributes, strict=True
        )
    }
    outer_of = dict(zip(mlir_body.arguments, op.operands, strict=True))

    plain: list[tuple[ir.Operation, dict[str, object]]] = []
    yielded: list[ir.Value] = []
    for inner in mlir_body.operations:
        if inner.name == "fhelium_rns.yield":
            yielded = list(inner.operands)
            break
        attributes = _attributes(inner)
        attributes.pop("implementation", None)
        merged: dict[str, object] = {}
        for operand in inner.operands:
            merged.update(attributes_of.get(operand, {}))
        if (
            inner.name.startswith("fhelium_ntt.")
            and inner.name != "fhelium_ntt.automorphism"
        ):
            backend = cast(str, merged["ntt_backend"])
            attributes["ntt_backend"] = backend
            attributes["ntt_table_layout"] = table_layout(
                cast(
                    Any,
                    select_policy(
                        selected=backend,
                        device_type="cuda",
                        log_n=parameters.ring.logN,
                    ),
                )
            )
        groups = [env[operand] for operand in inner.operands]
        if inner.name == "fhelium_rns.key_switch_digit_product":
            merged.update(
                _key_attributes(
                    _KeyView(outer_of[inner.operands[1]]), bindings.materials
                )
            )
            digit, key, parameter_group = groups
            groups = [digit, key[:1], parameter_group, key[1:]]
        else:
            # Only key products address the key's Q rows.
            merged.pop("key_q_rows", None)
        attributes.update(merged)
        plain.append((inner, merged))
        created = region.add(
            inner.name,
            [v for group in groups for v in group],
            [
                _value_state(
                    result.type,
                    resources,
                    parameters,
                    None,
                    device,
                    dtype,
                    qp_ids,
                )
                for result in inner.results
            ],
            attributes,
        )
        for result, value in zip(inner.results, created.results, strict=True):
            env[result] = [value]
    region.outputs = tuple(env[v][0] for v in yielded)
    # Installations without Triton register no fusion implementation.
    implementation = next(
        (i for i in registry.implementations if i.name == implementation_name),
        None,
    )
    prepared = None
    if implementation is not None:
        # Equal regions, such as those of repeated layers or heads, share one prepared fusion across links.
        cache_key = (implementation, region.key())
        if cache_key not in _PREPARED_FUSIONS:
            if len(_PREPARED_FUSIONS) >= _PREPARED_FUSION_LIMIT:
                _PREPARED_FUSIONS.pop(next(iter(_PREPARED_FUSIONS)))
            _PREPARED_FUSIONS[cache_key] = (
                implementation.prepare_region(region)
                if implementation.match_fusion(region)
                else None
            )
        prepared = _PREPARED_FUSIONS[cache_key]
    result_count = len(yielded)
    if prepared is not None:

        def lower_fused(builder, inputs):
            inputs = [
                value.unsqueeze(-1) if index in expanded else value
                for index, value in enumerate(inputs)
            ]
            invocation = OperationInvocation(
                operation="fhelium_rns.fused",
                operand_count=len(inputs),
                result_count=result_count,
            )
            return prepared.lower(invocation, tuple(inputs), (), builder)

        return lower_fused, (), _distinct_slots

    # Unaccepted region: lower each operation with its default implementation.
    steps = [
        (inner, _generic_lowering(inner, merged, parameters, registry))
        for inner, merged in plain
    ]

    def lower_sequence(builder, inputs):
        produced: dict[ir.Value, tuple] = {
            argument: tuple(inputs[i] for i in order[argument])
            for argument in mlir_body.arguments
        }
        for inner, lower in steps:
            groups = [produced[operand] for operand in inner.operands]
            if inner.name == "fhelium_rns.key_switch_digit_product":
                digit, key, parameter_group = groups
                groups = [digit, key[:1], parameter_group, key[1:]]
            operands = [t for group in groups for t in group]
            results = lower(builder, operands)
            for result, tensor in zip(inner.results, results, strict=True):
                produced[result] = (tensor,)
        return [produced[v][0] for v in yielded]

    return lower_sequence, (), _distinct_slots

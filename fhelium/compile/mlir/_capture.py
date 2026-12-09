"""Capture Eager Engine calls as a ``fhelium_ckks`` MLIR function.

Capture calls the Python function once. Ciphertext arguments are replaced by
traced values whose state is read from their MLIR types. While capture runs,
the Engine's capture hook routes its value operations on this thread to the
handlers in ``_HANDLERS``, which append ``fhelium_ckks`` operations instead of
executing; result types are inferred natively from the operand types, or set
from the target basis and scale for basis-changing operations, so
traced values expose the prime ids, scale, domain, residue form, component
count, modulus basis and batch shape that Eager would assign. Engine
operations without a handler run their Eager definition on the traced
values, which records the operations it calls. Constants that algorithms
store into their caches during capture stay in a capture-local overlay,
so Eager caches never receive traced values.

Values used by a recorded operation that are not traced, such as evaluation
keys, public Tensors and fixed ciphertexts or plaintexts, become
``fhelium_ckks.material`` operations whose symbols are bound in
``CapturedFunction.materials``. ATen calls on public Tensors execute during
capture and are recorded as ``fhelium_ckks.tensor_call`` operations when an
Engine operation consumes their results, so the function recomputes them
from its materials. ``CapturedFunction.sources`` locates the materials that
the call arguments supplied.

The storage Tensors of the plaintexts, ciphertexts and keys among the
arguments are argument data as well. A ciphertext or plaintext that the
function forms from Tensors computed from argument data is recorded as
``fhelium_ckks.from_tensors`` of those computations, or as
``fhelium_ckks.select_batch`` when its Tensors select one batch item of an
argument value, so it follows the arguments of each call. A value that
shares storage with argument data without such a recorded computation, for
example through DLPack, raises ``ValueError``; values that do not
depend on argument data are bound as fixed materials.
"""

from __future__ import annotations

import json
import math
import weakref
from contextvars import ContextVar
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fhelium._mlir import ir
from fhelium._mlir.dialects import fhelium_ckks as ck
from fhelium._mlir.dialects import fhelium_logical as lg
from fhelium._mlir.dialects import func
from fhelium.algorithms._arithmetic import constant_cache_overlay
from fhelium.config import CkksParameters
from fhelium.eager import Engine
from fhelium.eager._engine import message_tensor
from fhelium.scope import capturing
from fhelium.values import Ciphertext, CompressedPlaintext, Plaintext
from fhelium.values.ciphertext import _slot_axis
from fhelium.values.keys import (
    ConjugationKey,
    KeySwitchKey,
    RelinearizationKey,
    RotationKey,
)

from ._ir import (
    ciphertext_type,
    compressed_plaintext_type,
    create_context,
    key_type,
    plaintext_type,
    set_module_parameters,
    tensor_type,
    value_state,
)

if TYPE_CHECKING:
    from ._svg_presentation import SvgPresentation, SvgTheme


Path = tuple[tuple[str, object], ...]
"""Steps from the call arguments to a value: ``("index", i)``, ``("key", k)`` or ``("attr", name)``."""


@dataclass
class CapturedFunction:
    """An MLIR module holding one captured function and its material bindings.

    ``materials`` maps each ``fhelium_ckks.material`` symbol to the bound
    object. ``outputs`` reproduces the returned Python structure, with
    integers indexing the function results. ``arguments`` lists the call
    argument positions of the function arguments. ``sources`` maps the
    symbols of materials found in the call arguments to their paths.
    """

    context: ir.Context
    module: ir.Module
    parameters: CkksParameters
    materials: dict[str, object]
    outputs: Any
    name: str = "entry"
    statistics: dict[str, float] = field(default_factory=dict)
    arguments: tuple[int, ...] = ()
    sources: dict[str, Path] = field(default_factory=dict)
    calls: dict[str, Any] = field(default_factory=dict)
    """The :class:`~._nested.NestedCall` of each ``fhelium_ckks.call`` callee."""
    derived: list[Any] = field(default_factory=list)
    """The :class:`~._nested.Derived` materials of the call sites."""
    units: int = 0
    """The calls of compiled callables captured inline although they are separate compilation units by default, which happens only with ``nested=False``."""
    termwise: bool = True
    """Whether the capture recorded an addition together with two plaintext products or two rotations, the term-wise sums that ``fhelium-recover-structured-sums`` recovers; lowering omits that pass otherwise."""
    plaintext_sums: bool = True
    """Whether the capture recorded a ``sum_plaintext_products`` with several plaintext operands, which ``fhelium-group-plaintext-operands`` gives as one operand; lowering omits that pass otherwise and when no term-wise sums are recovered."""

    @property
    def function(self) -> func.FuncOp:
        return self.function_named(self.name)

    def function_named(self, name: str) -> func.FuncOp:
        for op in self.module.body.operations:
            if ir.StringAttr(op.attributes["sym_name"]).value == name:
                return op  # type: ignore[return-value]
        raise KeyError(name)

    @property
    def preparation(self) -> func.FuncOp | None:
        """The preparation function that outlining assigned to the function."""

        attributes = self.function.attributes
        if "fhelium_ckks.preparation" not in attributes:
            return None
        symbol = ir.FlatSymbolRefAttr(attributes["fhelium_ckks.preparation"])
        return self.function_named(symbol.value)

    @property
    def callees(self) -> list[func.FuncOp]:
        """Private functions that the entry reaches through ``fhelium_ckks.bootstrap`` or ``func.call``, in first-use order."""

        found: dict[str, func.FuncOp] = {}
        pending = [self.function]
        while pending:
            for op in pending.pop().entry_block.operations:
                if op.operation.name not in (
                    "fhelium_ckks.bootstrap",
                    "func.call",
                ):
                    continue
                name = ir.FlatSymbolRefAttr(op.attributes["callee"]).value
                if name not in found:
                    found[name] = self.function_named(name)
                    pending.append(found[name])
        return list(found.values())

    def to_text(self) -> str:
        return str(self.module)

    def to_svg(
        self,
        path=None,
        *,
        function: str | None = None,
        rank_direction: str = "TB",
        presentation: SvgPresentation | None = None,
        theme: SvgTheme | None = None,
    ) -> str:
        """Return the module's dataflow SVG and optionally write it to ``path``."""
        from ._visualize import render_svg

        return render_svg(
            self,
            path,
            function=function,
            rank_direction=rank_direction,
            presentation=presentation,
            theme=theme,
        )

    def to_eager_python(
        self,
        *,
        entry_point: str = "generated_eager",
        function: str | None = None,
    ) -> str:
        """Return editable Eager Python for the selected CKKS function."""
        from ._eager_python import emit_eager_python

        return emit_eager_python(
            self, entry_point=entry_point, function=function
        )


class TracedValue:
    """A ciphertext or plaintext SSA value during capture."""

    __slots__ = ("value", "_state", "_trace", "_device")

    def __init__(
        self, trace: _Trace, value: ir.Value, device: torch.device | None = None
    ) -> None:
        self._trace = trace
        self.value = value
        self._state = None
        # The device of the payload; None stands for the trace's device.
        self._device = device

    def _read(self):
        state = self._state
        if state is None:
            state = self._state = value_state(self.value.type)
        return state

    @property
    def scale(self) -> float:
        return self._read().scale

    @scale.setter
    def scale(self, scale: float) -> None:
        self._rebind(
            self._trace.emit(ck.ReinterpretScaleOp, self, scale=float(scale))
        )

    @property
    def polynomial_domain(self) -> str:
        return self._read().polynomial_domain

    @property
    def residue_representation(self) -> str:
        return self._read().residue_representation

    @property
    def representation(self) -> str | None:
        return self._read().representation

    @property
    def component_count(self) -> int:
        return self._read().component_count

    @property
    def modulus_basis(self) -> str:
        return self._read().modulus_basis

    @property
    def batch_shape(self) -> torch.Size:
        return torch.Size(self._read().batch_shape)

    @property
    def batch_size(self) -> int:
        return math.prod(self._read().batch_shape)

    @property
    def is_batched(self) -> bool:
        return bool(self._read().batch_shape)

    @property
    def compression_layout(self) -> str | None:
        return self._read().compression_layout

    @property
    def unique_count(self) -> int:
        return self._read().unique_count

    @property
    def ring_dimension(self) -> int:
        return self._trace.parameters.ring.N

    @property
    def prime_ids(self) -> tuple[int, ...]:
        ids = self._read().prime_ids
        if self.modulus_basis == "QP":
            ids += self._trace.parameters.spare_prime_ids
        return ids

    @property
    def limb_count(self) -> int:
        return len(self.prime_ids)

    @property
    def is_ntt_domain(self) -> bool:
        return self.polynomial_domain == "ntt"

    @property
    def is_coefficient_domain(self) -> bool:
        return self.polynomial_domain == "coefficient"

    @property
    def is_rns(self) -> bool:
        return self.representation == "rns"

    @property
    def is_integer_coefficients(self) -> bool:
        return self.representation == "integer_coefficients"

    @property
    def is_slots(self) -> bool:
        return False

    @property
    def device(self) -> torch.device:
        return self._device or self._trace.device

    # Ciphertext operators record ``fhelium_logical`` operations, whose
    # relinearization, rescaling and alignment the placement pass decides.

    def _logical(self, op: type, *operands: object, **attributes: object):
        return self._trace.emit(op, *operands, **attributes)

    def _binary(self, op: type, lhs: object, rhs: object) -> TracedValue:
        if isinstance(rhs, (TracedValue, torch.Tensor)) and isinstance(
            lhs, (TracedValue, torch.Tensor)
        ):
            return self._logical(op, lhs, rhs)
        return NotImplemented

    def __add__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(lg.AddScalarOp, self, scalar=float(other))
        return self._binary(lg.AddOp, self, other)

    def __radd__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(lg.AddScalarOp, self, scalar=float(other))
        return self._binary(lg.AddOp, other, self)

    def __sub__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(lg.AddScalarOp, self, scalar=-float(other))
        return self._binary(lg.SubtractOp, self, other)

    def __rsub__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(lg.AddScalarOp, -self, scalar=float(other))
        return self._binary(lg.SubtractOp, other, self)

    def __mul__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(
                lg.MultiplyScalarOp, self, scalar=_scalar_attribute(other)
            )
        return self._binary(lg.MultiplyOp, self, other)

    def __rmul__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self.__mul__(other)
        return self._binary(lg.MultiplyOp, other, self)

    def __neg__(self) -> TracedValue:
        return self._logical(lg.NegateOp, self)

    def roll(self, shifts: int, dims: int | None = None) -> TracedValue:
        _slot_axis(self, dims, "roll")
        return self._logical(lg.RollOp, self, shift=int(shifts))

    def sum(self, dim: int | None = None, keepdim: bool = True) -> TracedValue:
        _slot_axis(self, dim, "sum")
        if not keepdim:
            raise ValueError("Ciphertext.sum keeps the slot axis")
        return self._logical(lg.SumOp, self)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        operation = _TORCH_FUNCTIONS.get(func)
        if operation is None:
            return NotImplemented
        return operation(*args, **(kwargs or {}))

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
        copy: bool = False,
    ) -> TracedValue:
        """Record ``fhelium_memory.transfer`` of the payload to ``device``."""

        target = torch.device(device)
        if target == self.device and not copy:
            return self
        return self._transfer(target, "default")

    def cpu(self, *, copy: bool = False) -> TracedValue:
        return self.to("cpu", copy=copy)

    def pin_memory(self, *, copy: bool = False) -> TracedValue:
        return self._transfer(torch.device("cpu"), "pinned_host")

    def _transfer(self, target: torch.device, memory_space: str) -> TracedValue:
        op = ir.Operation.create(
            "fhelium_memory.transfer",
            results=[self.value.type],
            operands=[self.value],
            attributes={
                "device": ir.StringAttr.get(str(target)),
                "memory_space": ir.StringAttr.get(memory_space),
            },
            loc=self._trace.location("fhelium_memory.transfer"),
        )
        return TracedValue(self._trace, op.result, target)

    # The state check reads only the traced state.
    assert_state = Ciphertext.assert_state

    def clone(self) -> TracedValue:
        return self._trace.emit(ck.CopyOp, self)

    def select_batch(self, index: int, *, dim: int = 0) -> TracedValue:
        return self._trace.emit(ck.SelectBatchOp, self, index=index, dim=dim)

    @classmethod
    def stack_batch(cls, values: Sequence[TracedValue]) -> TracedValue:
        first = values[0]
        return TracedValue(
            first._trace,
            ck.StackBatchOp(
                [value.value for value in values],
                loc=first._trace.location(ck.StackBatchOp.OPERATION_NAME),
            ).result,
            first._device,
        )

    def unbind_batch(self, *, dim: int = 0) -> tuple[TracedValue, ...]:
        count = self._read().batch_shape[dim]
        return tuple(self.select_batch(i, dim=dim) for i in range(count))

    def _rebind(self, result: TracedValue) -> TracedValue:
        self.value = result.value
        self._state = result._state
        self._device = result._device
        return self


# --------------------------------------------------------------------------
# Public Tensor work
# --------------------------------------------------------------------------


def _flatten_tensors(value: object, out: list[torch.Tensor]) -> None:
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _flatten_tensors(item, out)


class _Node:
    """One ATen call on public Tensors and its results."""

    __slots__ = (
        "serial",
        "function",
        "args",
        "kwargs",
        "results",
        "follows",
        "values",
        "scope",
    )

    def __init__(
        self, serial, function, args, kwargs, results, follows
    ) -> None:
        self.serial = serial
        self.function = function
        self.args = args
        self.kwargs = kwargs
        # Result Tensor types; their IR values once emitted.
        self.results = results
        # Whether an operand is argument data or computed from it.
        self.follows = follows
        self.values: list[ir.Value] | None = None
        # The function whose block holds `values`.
        self.scope: object = None


class _TensorRecorder(TorchDispatchMode):
    """Record ATen calls with Tensor operands.

    Operands that capture did not produce, whether located in the arguments or read from ``self``, a closure or globals, become materials of the recorded call; calls without Tensor operands run unrecorded.
    """

    def __init__(self, trace: _Trace) -> None:
        super().__init__()
        self.trace = trace
        self.serial = 0

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        trace = self.trace
        inputs: list[torch.Tensor] = []
        _flatten_tensors(args, inputs)
        _flatten_tensors(list(kwargs.values()), inputs)
        if not inputs:
            return function(*args, **kwargs)
        # A fixed Tensor that this call writes is bound as it was before.
        for index, argument in enumerate(function._schema.arguments):
            if argument.alias_info is not None and argument.alias_info.is_write:
                value = (
                    args[index]
                    if index < len(args)
                    else kwargs.get(argument.name)
                )
                if isinstance(value, torch.Tensor) and not trace.tracked(value):
                    trace.fix(value, value.clone())
        follows = any(trace.follows(tensor) for tensor in inputs)
        result = function(*args, **kwargs)
        outputs: list[torch.Tensor] = []
        _flatten_tensors(result, outputs)
        self.serial += 1
        node = _Node(
            self.serial,
            function,
            trace.references(args),
            trace.references(kwargs),
            [tensor_type(tensor) for tensor in outputs],
            follows,
        )
        for index, tensor in enumerate(outputs):
            trace.produced[id(tensor)] = (weakref.ref(tensor), node, index)
        return result


def _scalar_attribute(value: int | float) -> ir.Attribute:
    """An integer attribute for an exact integer product, an f64 attribute for an encoded one."""

    if isinstance(value, int) and not isinstance(value, bool):
        width = max(64, -(-(abs(value).bit_length() + 1) // 64) * 64)
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(width), value)
    return ir.FloatAttr.get_f64(float(value))


def _torch_roll(input, shifts, dims=None):
    return input.roll(shifts, dims)


def _torch_sum(input, dim=None, keepdim=True):
    return input.sum(dim, keepdim)


def _reflected(name: str):
    def operation(tensor, other, *args, **kwargs):
        if args or kwargs or type(other) is not TracedValue:
            return NotImplemented
        return getattr(other, name)(tensor)

    return operation


_TORCH_FUNCTIONS = {
    torch.roll: _torch_roll,
    torch.Tensor.roll: _torch_roll,
    torch.sum: _torch_sum,
    torch.neg: lambda value: -value,
    torch.negative: lambda value: -value,
    torch.Tensor.__add__: _reflected("__radd__"),
    torch.Tensor.__radd__: _reflected("__radd__"),
    torch.Tensor.add: _reflected("__radd__"),
    torch.add: _reflected("__radd__"),
    torch.Tensor.__sub__: _reflected("__rsub__"),
    torch.Tensor.sub: _reflected("__rsub__"),
    torch.sub: _reflected("__rsub__"),
    torch.Tensor.__mul__: _reflected("__rmul__"),
    torch.Tensor.__rmul__: _reflected("__rmul__"),
    torch.Tensor.mul: _reflected("__rmul__"),
    torch.mul: _reflected("__rmul__"),
}


def _device_of(operands: Sequence[object]) -> torch.device | None:
    return next(
        (o._device for o in operands if type(o) is TracedValue and o._device),
        None,
    )


class _Ref:
    """A Tensor operand of a recorded call: a node result or a fixed Tensor."""

    __slots__ = ("node", "index", "tensor")

    def __init__(self, node, index, tensor) -> None:
        self.node = node
        self.index = index
        self.tensor = tensor


def _literal(value: object) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"float": repr(value)}
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if isinstance(value, torch.dtype):
        return {"dtype": str(value).removeprefix("torch.")}
    if isinstance(value, torch.device):
        return {"device": str(value)}
    if isinstance(value, torch.layout):
        return {"layout": str(value).removeprefix("torch.")}
    if isinstance(value, torch.memory_format):
        return {"memory_format": str(value).removeprefix("torch.")}
    raise TypeError(
        f"cannot record ATen argument of type {type(value).__name__}"
    )


# --------------------------------------------------------------------------
# Trace
# --------------------------------------------------------------------------

# Captures in a context with a dict record there, by callee symbol, the compiled callable, sample argument leaves and argument structure of each specialization they call (:meth:`_Trace.call`).
nested_calls: ContextVar[
    dict[str, tuple[Any, tuple[object, ...], object]] | None
] = ContextVar("fhelium_nested_calls", default=None)


class _Trace:
    def __init__(
        self,
        context: ir.Context,
        engine: Engine,
        device,
        sources: dict[int, Path],
        names: Mapping[int, str] | None = None,
        located: Sequence[object] = (),
        nested: bool = True,
    ) -> None:
        self.context = context
        # Record calls of compiled callables as calls of their specializations.
        self.nested = nested
        self.calls: dict[str, Any] = {}
        self.derived: list[Any] = []
        # id(Planned) -> (Planned, NestedCall)
        self._called: dict[int, tuple[Any, Any]] = {}
        self.engine = engine
        self.parameters = engine.parameters
        self.device = device
        self.materials: dict[str, object] = {}
        self.located: dict[str, Path] = {}
        self.module: ir.Module | None = None
        # Material values of the function being captured; symbols by object.
        self._material_values: dict[int, ir.Value] = {}
        self._symbols: dict[int, str] = dict(names or {})
        self._scope: object = None
        self._ordinal = 0
        # (id of the prepared bootstrap, input type) -> (callee, result type).
        self._groups: dict[int, object] = {}
        self._bootstraps: dict[
            tuple[int, str], tuple[str, ir.Type, object]
        ] = {}
        self._counts: dict[str, int] = {}
        self.units = 0
        # Recorded additions, plaintext products and rotations.
        self.termwise = [0, 0, 0]
        self.plaintext_sums = False
        self._sources = sources
        # Storage of argument data: (device, data pointer) -> path.
        self._storages: dict[tuple[torch.device, int], Path] = {}
        # Storage Tensor of a value -> (value, position): the located values
        # and the values formed from argument data. A Tensor is keyed by
        # (None, id) or, when produced by a recorded call, (id(node), index).
        self._owners: dict[tuple[int | None, int], tuple[Any, int]] = {}
        # Values formed from argument data, kept alive while their ids key
        # ``_material_values``.
        self._formed: list[object] = []
        # id(Tensor) -> (weakref, node, result index) of recorded results.
        self.produced: dict[int, tuple[weakref.ref, _Node, int]] = {}
        # id(Tensor) -> (weakref, copy) of fixed Tensors before their first recorded write.
        self._fixed: dict[int, tuple[weakref.ref, torch.Tensor]] = {}
        for value in located:
            if isinstance(value, torch.Tensor):
                storage = _storage(value)
                if storage is not None:
                    self._storages.setdefault(storage, sources[id(value)])
            elif isinstance(
                value, (Ciphertext, Plaintext, CompressedPlaintext)
            ):
                self._own(value)

    # Public Tensors -------------------------------------------------------

    def _producer(self, tensor: torch.Tensor):
        entry = self.produced.get(id(tensor))
        if entry is not None and entry[0]() is tensor:
            return entry
        return None

    def tracked(self, tensor: torch.Tensor) -> bool:
        return id(tensor) in self._sources or self._producer(tensor) is not None

    def follows(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor`` is argument data or a recorded computation from it."""

        if id(tensor) in self._sources:
            return True
        entry = self._producer(tensor)
        return entry is not None and entry[1].follows

    def _key(self, tensor: torch.Tensor) -> tuple[int | None, int]:
        entry = self._producer(tensor)
        return (None, id(tensor)) if entry is None else (id(entry[1]), entry[2])

    def _own(self, value) -> None:
        for position, tensor in enumerate(value._resident_tensors):
            self._owners[self._key(tensor)] = (value, position)

    def fix(self, tensor: torch.Tensor, value: torch.Tensor) -> None:
        entry = self._fixed.get(id(tensor))
        if entry is None or entry[0]() is not tensor:
            self._fixed[id(tensor)] = (weakref.ref(tensor), value)

    def _unwritten(self, tensor: torch.Tensor) -> torch.Tensor:
        """The value a fixed Tensor had before its first recorded write."""

        entry = self._fixed.get(id(tensor))
        return (
            entry[1] if entry is not None and entry[0]() is tensor else tensor
        )

    def references(self, value: object) -> object:
        if isinstance(value, torch.Tensor):
            entry = self._producer(value)
            if entry is not None:
                return _Ref(entry[1], entry[2], None)
            return _Ref(None, 0, value)
        if isinstance(value, (tuple, list)):
            return [self.references(item) for item in value]
        if isinstance(value, dict):
            return {key: self.references(item) for key, item in value.items()}
        return value

    def tensor(self, tensor: torch.Tensor) -> ir.Value:
        """Return the IR value of a public Tensor, emitting its recorded calls."""

        entry = self._producer(tensor)
        if entry is None:
            return self.operand(tensor)
        return self._emit_node(entry[1])[entry[2]]

    def _emit_node(self, node: _Node) -> list[ir.Value]:
        if node.values is not None and node.scope is self._scope:
            return node.values
        inputs: list[ir.Value] = []

        def describe(value: Any) -> Any:
            if isinstance(value, _Ref):
                inputs.append(
                    self._emit_node(value.node)[value.index]
                    if value.node is not None
                    else self._fixed_operand(self._unwritten(value.tensor))
                )
                return {"operand": len(inputs) - 1}
            if isinstance(value, list):
                return [describe(item) for item in value]
            if isinstance(value, dict):
                return {k: describe(v) for k, v in value.items()}
            return _literal(value)

        descriptor = json.dumps(
            {"args": describe(node.args), "kwargs": describe(node.kwargs)}
        )
        schema = node.function._schema
        target = schema.name + (
            "." + schema.overload_name if schema.overload_name else ""
        )
        op = ck.TensorCallOp(
            node.results,
            inputs,
            target,
            descriptor,
            loc=self.location(ck.TensorCallOp.OPERATION_NAME),
        )
        node.values = list(op.results)
        node.scope = self._scope
        return node.values

    # Materials ------------------------------------------------------------

    def operand(self, value: object) -> ir.Value:
        if type(value) is TracedValue:
            return value.value
        found = self._material_values.get(id(value))
        if found is not None:
            return found
        if isinstance(value, torch.Tensor):
            if self._producer(value) is not None:
                return self.tensor(value)
        elif id(value) not in self._sources and self._formed_from_arguments(
            value
        ):
            return self._form(value)
        return self._constant(value)

    def _formed_from_arguments(self, value: object) -> bool:
        tensors = getattr(value, "_resident_tensors", ())
        return any(self.follows(tensor) for tensor in tensors)

    def _form(self, value: Any) -> ir.Value:
        """Record ``value``, formed from Tensors computed from argument data, as ``select_batch`` of the value whose batch item it selects or as ``from_tensors`` of its Tensors."""

        if not isinstance(value, (Ciphertext, Plaintext, CompressedPlaintext)):
            raise ValueError(
                f"capture cannot record a {type(value).__name__} formed from "
                "Tensors computed from the call arguments; pass it as an "
                "argument"
            )
        expected = self._value_type(value)
        result = self._batch_item(value, expected)
        if result is None:
            tensors = [
                self.tensor(tensor) for tensor in value._resident_tensors
            ]
            result = ck.FromTensorsOp(
                expected,
                tensors,
                loc=self.location(ck.FromTensorsOp.OPERATION_NAME),
            ).result
        self._material_values[id(value)] = result
        self._formed.append(value)
        self._own(value)
        return result

    def _batch_item(self, value: Any, expected: ir.Type) -> ir.Value | None:
        """The ``select_batch`` that selects ``value`` from the value it is a batch item of, or None.

        Each storage Tensor of ``value`` must be recorded as ``select`` or ``unbind`` of the corresponding Tensor of one located or formed value along the same batch axis, and the item must have the type ``expected``. ``select_batch`` keeps the item a view of its source in the function, where ``fhelium-outline-preparation`` leaves it and ``fhelium-group-plaintext-operands`` reads it.
        """

        source = selected = None
        for position, tensor in enumerate(value._resident_tensors):
            entry = self._producer(tensor)
            if entry is None:
                return None
            _, node, index = entry
            args = node.args
            if node.function is torch.ops.aten.select.int:
                dim, item = args[1], args[2]
            elif node.function is torch.ops.aten.unbind.int:
                dim, item = (args[1] if len(args) > 1 else 0), index
            else:
                return None
            ref = args[0]
            owner = self._owners.get(
                (None, id(ref.tensor))
                if ref.node is None
                else (id(ref.node), ref.index)
            )
            if owner is None or owner[1] != position:
                return None
            rank = len(owner[0]._resident_tensors[position].shape)
            dim = dim % rank
            axis = dim - (1 if isinstance(owner[0], Ciphertext) else 0)
            if not 0 <= axis < len(owner[0].batch_shape):
                return None
            item = item % owner[0].batch_shape[axis]
            if source is None:
                source, selected = owner[0], (axis, item)
            elif owner[0] is not source or (axis, item) != selected:
                return None
        if source is None:
            return None
        axis, item = cast(tuple[int, int], selected)
        op = ck.SelectBatchOp(
            self.operand(source),
            item,
            dim=axis,
            loc=self.location(ck.SelectBatchOp.OPERATION_NAME),
        )
        if op.result.type != expected:
            op.operation.erase()
            return None
        return op.result

    def _value_type(self, value: Any) -> ir.Type:
        if isinstance(value, Ciphertext):
            return self.ciphertext_type(value)
        if isinstance(value, CompressedPlaintext):
            return self.compressed_type(value)
        return self.plaintext_type(value)

    def _constant(self, value: object) -> ir.Value:
        """Bind ``value``, which does not depend on argument data, as a fixed material."""

        if id(value) not in self._sources:
            tensors = (
                (value,)
                if isinstance(value, torch.Tensor)
                else getattr(value, "_resident_tensors", ())
            )
            for tensor in tensors:
                storage = _storage(tensor)
                path = None if storage is None else self._storages.get(storage)
                if path is not None:
                    raise ValueError(
                        f"a {type(value).__name__} used by the function shares "
                        f"storage with the call argument {_describe(path)} "
                        "without a recorded Tensor computation from it, so "
                        "the compiled function cannot follow that argument. "
                        "Compute it inside the function with Tensor "
                        "operations on the argument's Tensors (DLPack, NumPy "
                        "and storage reinterpretation are not recorded), or "
                        "pass it as an argument."
                    )
        return self._material(value)

    def _fixed_operand(self, tensor: torch.Tensor) -> ir.Value:
        found = self._material_values.get(id(tensor))
        return found if found is not None else self._constant(tensor)

    def _new_symbol(self, allocate: bool, prefix: str) -> str:
        return self._symbol(prefix) if allocate else ""

    def _symbol(self, prefix: str) -> str:
        index = self._counts.get(prefix, 0)
        self._counts[prefix] = index + 1
        return (
            prefix if index == 0 and prefix != "tensor" else f"{prefix}_{index}"
        )

    def _material(self, value: object) -> ir.Value:
        symbol = self._symbols.get(id(value))
        if symbol is not None and symbol in self.materials:
            # Bound in another function of the module.
            result = ck.MaterialOp(self._material_type(value)[1], symbol).result
            self._material_values[id(value)] = result
            return result
        symbol, type_ = self._material_type(value)
        result = ck.MaterialOp(type_, symbol).result
        self.materials[symbol] = value
        self._symbols[id(value)] = symbol
        self._material_values[id(value)] = result
        path = self._sources.get(id(value))
        if path is not None:
            self.located[symbol] = path
        return result

    def _material_type(self, value: object) -> tuple[str, ir.Type]:
        from fhelium.backend.distributed.resources import (
            ProcessGroupExecutionResource,
        )

        symbol = self._symbols.get(id(value))
        allocate = symbol is None
        if isinstance(value, KeySwitchKey):
            if isinstance(value, RotationKey):
                role, prefix = "rotation", f"rotation_key_{value.rotation_step}"
            elif isinstance(value, RelinearizationKey):
                role, prefix = "relinearization", "relinearization_key"
            elif isinstance(value, ConjugationKey):
                role, prefix = "conjugation", "conjugation_key"
            else:
                role, prefix = "key_switch", "key"
            symbol = self._new_symbol(allocate, prefix)
            type_ = key_type(
                self.context, role, value.prime_ids, value.digit_prime_ids
            )
        elif isinstance(value, torch.Tensor):
            symbol, type_ = (
                self._new_symbol(allocate, "tensor"),
                tensor_type(value),
            )
        elif isinstance(value, Ciphertext):
            symbol, type_ = (
                self._new_symbol(allocate, "ciphertext"),
                self.ciphertext_type(value),
            )
        elif isinstance(value, CompressedPlaintext):
            symbol = self._new_symbol(allocate, "plaintext")
            type_ = self.compressed_type(value)
        elif isinstance(value, Plaintext):
            symbol, type_ = (
                self._new_symbol(allocate, "plaintext"),
                self.plaintext_type(value),
            )
        elif isinstance(value, ProcessGroupExecutionResource):
            symbol = self._new_symbol(allocate, "group")
            type_ = ir.Type.parse("!fhelium_dist.group", self.context)
        else:
            raise TypeError(f"cannot bind {type(value).__name__} as a material")
        return (symbol if allocate else self._symbols[id(value)]), type_

    def ciphertext_type(self, value: Ciphertext) -> ir.Type:
        return ciphertext_type(
            self.context,
            prime_ids=self.engine._q_basis(value),
            scale=value.scale,
            polynomial_domain=value.polynomial_domain,
            residue_representation=value.residue_representation,
            component_count=value.component_count,
            modulus_basis=value.modulus_basis,
            batch_shape=tuple(value.batch_shape),
        )

    def plaintext_type(self, value: Plaintext) -> ir.Type:
        return plaintext_type(
            self.context,
            prime_ids=self.engine._q_basis(value),
            scale=value.scale,
            representation=value.representation,
            polynomial_domain=value.polynomial_domain or "coefficient",
            residue_representation=value.residue_representation or "standard",
            modulus_basis=value.modulus_basis or "Q",
            batch_shape=tuple(value.batch_shape),
        )

    def compressed_type(self, value: CompressedPlaintext) -> ir.Type:
        return compressed_plaintext_type(
            self.context,
            prime_ids=self.engine._q_basis(value),
            scale=value.scale,
            polynomial_domain=value.polynomial_domain,
            residue_representation=value.residue_representation,
            compression_layout=value.compression_layout,
            unique_count=value.unique_count,
            modulus_basis=value.modulus_basis,
            batch_shape=tuple(value.batch_shape),
        )

    def location(self, name: str) -> ir.Location:
        """The location of the next captured operation ``name``: ``"<ordinal>:<op>"`` around the current location, which names the active scope (:class:`fhelium.scope`). Ordinals number the operations of one capture in creation order; lowering keeps the locations on the operations derived from them."""
        self._ordinal += 1
        return ir.Location.name(
            f"{self._ordinal - 1}:{name.rpartition('.')[2]}",
            childLoc=ir.Location.current,
        )

    def emit(
        self, op: type, *operands: object, **attributes: object
    ) -> TracedValue:
        # An ir.Type leading the operands is the explicit result type.
        values = [
            operand if isinstance(operand, ir.Type) else self.operand(operand)
            for operand in operands
        ]
        kind = _TERMWISE.get(op)
        if kind is not None:
            self.termwise[kind] += 1
        return TracedValue(
            self,
            op(
                *values, **attributes, loc=self.location(op.OPERATION_NAME)
            ).result,
            _device_of(operands),
        )

    def bootstrap(self, prepared: Any, value: TracedValue) -> TracedValue:
        """Emit ``fhelium_ckks.bootstrap`` of ``value``, capturing ``prepared.refresh`` once per input type as its private callee."""

        source = value.value
        key = (id(prepared), str(source.type))
        entry = self._bootstraps.get(key)
        if entry is None:
            assert self.module is not None
            name = self._symbol("bootstrap")
            with ir.InsertionPoint(self.module.body):
                callee = func.FuncOp(
                    name,
                    ir.FunctionType.get([source.type], []),
                    visibility="private",
                )
            block = callee.add_entry_block()
            saved = self._material_values, self._scope
            self._material_values, self._scope = {}, callee
            try:
                # Scopes inside the callee are relative to it; analyses
                # place them under each bootstrap.
                with ir.InsertionPoint(block), capturing(self.context):
                    result = prepared.refresh(
                        TracedValue(self, block.arguments[0], value._device)
                    )
                    func.ReturnOp([result.value])
            finally:
                self._material_values, self._scope = saved
            callee.attributes["function_type"] = ir.TypeAttr.get(
                ir.FunctionType.get([source.type], [result.value.type])
            )
            # Holding `prepared` keeps its id unique while the trace lives.
            entry = self._bootstraps[key] = (name, result.value.type, prepared)
        name, result_type, _ = entry
        return TracedValue(
            self,
            ck.BootstrapOp(
                result_type,
                source,
                ir.FlatSymbolRefAttr.get(name),
                loc=self.location(ck.BootstrapOp.OPERATION_NAME),
            ).result,
            value._device,
        )

    def call(
        self, function: Any, leaves: tuple[object, ...], structure: object
    ) -> object:
        """Record a call of the compiled callable ``function`` with the argument ``leaves`` as one ``fhelium_ckks.call`` of the specialization of their signature and return its traced results, or NotImplemented when the call is inlined.

        The call reads the facts of the specialization of the sample Ciphertexts of the traced arguments' states that its pass pipeline determines (:class:`~._nested.Planned`, :meth:`~fhelium.compile.CompiledCallable._nested`), so the specialization may still be lowering and linking. The operands are the Ciphertext arguments followed by the materials that vary between call sites: the specialization's materials located in the arguments that its schedule reads, bound to this call's objects, and its prepared materials derived from them, which this call site prepares from its objects (:class:`~._nested.Derived`). The result layouts are contiguous.
        """
        from ._nested import Derived, NestedCall, layout, suspended
        from ._prepare import _resolve

        if not self.nested or self._scope is not None:
            self.units += not self.nested
            return NotImplemented
        samples = list(leaves)
        device = None
        for index, leaf in enumerate(leaves):
            if type(leaf) is not TracedValue:
                if (
                    isinstance(leaf, torch.Tensor)
                    and self._producer(leaf) is not None
                ):
                    return NotImplemented
                continue
            state = leaf._read()
            if (
                state.kind != "ciphertext"
                or not state.prime_ids
                or state.scale == 0
            ):
                return NotImplemented
            device = device or leaf.device
            prime_ids = leaf.prime_ids
            samples[index] = Ciphertext._from_fields(
                data=torch.empty(
                    (
                        state.component_count,
                        *state.batch_shape,
                        len(prime_ids),
                        self.parameters.ring.N,
                    ),
                    dtype=self.engine.dtype,
                    device=leaf.device,
                ),
                scale=state.scale,
                prime_ids=prime_ids,
                polynomial_domain=cast(Any, state.polynomial_domain),
                modulus_basis=cast(Any, state.modulus_basis),
                residue_representation=cast(Any, state.residue_representation),
                engine=self.engine,
            )
        with suspended(self.engine):
            planned = function._nested(tuple(samples), structure)
        found = self._called.get(id(planned))
        if found is None:
            ordinal = len(self.calls)
            name = getattr(function, "__qualname__", type(function).__name__)
            nested = NestedCall(
                symbol=f"nested_{ordinal}",
                name=f"{name}/{ordinal}",
                ciphertexts=len(planned.positions),
                materials=planned.sited,
                arguments=tuple(
                    layout(cast(Ciphertext, samples[i]).data)
                    for i in planned.positions
                ),
                # Results are allocated contiguously.
                results=tuple(
                    _contiguous(
                        (
                            state.component_count,
                            *state.batch_shape,
                            len(state.prime_ids),
                            self.parameters.ring.N,
                        ),
                        self.engine.dtype,
                        cast(torch.device, device),
                    )
                    for _, state in planned.results.outputs
                ),
                types=tuple(
                    str(self.ciphertext_type(cast(Ciphertext, samples[i])))
                    for i in planned.positions
                ),
                planned=planned,
            )
            self.calls[nested.symbol] = nested
            sink = nested_calls.get()
            if sink is not None:
                sink[nested.symbol] = (function, tuple(samples), structure)
            found = self._called[id(planned)] = (planned, nested)
        planned, nested = found
        objects = {
            symbol: _resolve(leaves, path)
            for symbol, path in planned.located.items()
        }
        if any(type(value) is TracedValue for value in objects.values()):
            return NotImplemented
        values: dict[str, ir.Value] = {}
        derived = planned.derived
        if derived:
            preparation = cast(Any, planned.preparation)
            sources: dict[str, str] = {}
            for symbol in set().union(*derived.values()):
                value = self.operand(objects[symbol])
                outer = self._symbols.get(id(objects[symbol]))
                if (
                    outer is None
                    or ir.OpResult(value).owner.operation.name
                    != "fhelium_ckks.material"
                ):
                    return NotImplemented
                sources[symbol] = outer
            with suspended(self.engine):
                fresh = preparation.run(
                    self.engine, {**planned.materials, **objects}
                )
            outputs = {}
            for symbol in derived:
                values[symbol] = self._material(fresh[symbol])
                outputs[symbol] = self._symbols[id(fresh[symbol])]
            # The other inputs of the preparation are the specialization's
            # held materials; the call site's sources are bound by the caller.
            self.derived.append(
                Derived(
                    preparation,
                    {
                        symbol: planned.materials[symbol]
                        for symbol in preparation.inputs
                        if symbol not in sources
                    },
                    sources,
                    outputs,
                )
            )
        operands = [self.operand(leaves[i]) for i in planned.positions] + [
            values[symbol]
            if symbol in values
            else self.operand(objects[symbol])
            for symbol in nested.materials
        ]
        states = [state for _, state in planned.results.outputs]
        op = ir.Operation.create(
            "fhelium_ckks.call",
            results=[
                ciphertext_type(
                    self.context,
                    prime_ids=state.prime_ids,
                    scale=state.scale,
                    polynomial_domain=state.polynomial_domain,
                    residue_representation=state.residue_representation,
                    component_count=state.component_count,
                    modulus_basis=state.modulus_basis,
                    batch_shape=tuple(state.batch_shape),
                )
                for state in states
            ],
            operands=operands,
            attributes={"callee": ir.StringAttr.get(nested.symbol)},
            loc=self.location("fhelium_ckks.call"),
        )
        results = [TracedValue(self, value, device) for value in op.results]
        return _rebuild(planned.results.structure, results)

    def _group(self, group: object) -> object:
        """The process-group material of ``group``; None binds the default group when the function runs."""

        from fhelium.backend.distributed.resources import (
            ProcessGroupExecutionResource,
        )

        found = self._groups.get(id(group))
        if found is None:
            found = self._groups[id(group)] = ProcessGroupExecutionResource(
                cast(Any, group)
            )
        return found

    def broadcast(
        self, value: object, *, src: int = 0, group: object = None
    ) -> TracedValue:
        """Record a broadcast with the source's CKKS type on all ranks."""
        from torch.utils._python_dispatch import _disable_current_modes
        from fhelium.distributed._state import local_device

        process_group = group or torch.distributed.group.WORLD
        own = torch.distributed.get_rank()
        operand = self.operand(value) if own == src else None
        types = [str(operand.type) if operand is not None else None]
        with _disable_current_modes():
            torch.distributed.broadcast_object_list(
                types, src=src, group=cast(Any, process_group)
            )
        result_type = ir.Type.parse(cast(str, types[0]), context=self.context)
        op = ir.Operation.create(
            "fhelium_dist.broadcast",
            results=[result_type],
            operands=([operand] if operand is not None else [])
            + [self.operand(self._group(group))],
            attributes={
                "root": ir.IntegerAttr.get(
                    ir.IntegerType.get_signless(64),
                    torch.distributed.get_group_rank(
                        cast(Any, process_group), src
                    ),
                )
            },
            loc=self.location("fhelium_dist.broadcast"),
        )
        return TracedValue(self, op.result, self.device or local_device())

    def all_gather(
        self, value: object, *, group: object = None
    ) -> list[TracedValue]:
        """Record independent same-type results in process-group rank order."""
        operand = self.operand(value)
        op = ir.Operation.create(
            "fhelium_dist.all_gather",
            results=[operand.type]
            * torch.distributed.get_world_size(cast(Any, group)),
            operands=[operand, self.operand(self._group(group))],
            loc=self.location("fhelium_dist.all_gather"),
        )
        return [TracedValue(self, result, self.device) for result in op.results]

    def gather(
        self, value: object, *, dst: int = 0, group: object = None
    ) -> list[TracedValue] | None:
        """Gather same-layout ciphertexts to a global destination rank."""
        process_group = group or torch.distributed.group.WORLD
        operand = self.operand(value)
        receives = torch.distributed.get_rank() == dst
        op = ir.Operation.create(
            "fhelium_dist.gather",
            results=[operand.type]
            * (
                torch.distributed.get_world_size(cast(Any, process_group))
                if receives
                else 0
            ),
            operands=[operand, self.operand(self._group(group))],
            attributes={
                "root": ir.IntegerAttr.get(
                    ir.IntegerType.get_signless(64),
                    torch.distributed.get_group_rank(
                        cast(Any, process_group), dst
                    ),
                )
            },
            loc=self.location("fhelium_dist.gather"),
        )
        return (
            [TracedValue(self, result, self.device) for result in op.results]
            if receives
            else None
        )

    def all_reduce(
        self, value: object, group: object, dst: int | None = None
    ) -> object:
        """Record ``fhelium_dist.all_reduce_add_ciphertext`` and rebind ``value`` to its result, as the Eager collective updates its ciphertext in place.

        ``group`` None binds the default process group of the call. ``dst``, a global rank, becomes the group rank ``root`` that alone receives the sum.
        """

        if type(value) is not TracedValue:
            return NotImplemented
        attributes = {}
        if dst is not None:
            process_group = group or torch.distributed.group.WORLD
            attributes["root"] = ir.IntegerAttr.get(
                ir.IntegerType.get_signless(64),
                torch.distributed.get_group_rank(cast(Any, process_group), dst),
            )
        op = ir.Operation.create(
            "fhelium_dist.all_reduce_add_ciphertext",
            results=[value.value.type],
            operands=[value.value, self.operand(self._group(group))],
            attributes=attributes,
            loc=self.location("fhelium_dist.all_reduce_add_ciphertext"),
        )
        value._rebind(TracedValue(self, op.result, value._device))
        return None

    def handle(self, name: str, args: tuple, kwargs: dict) -> object:
        handler = _HANDLERS.get(name)
        if handler is None:
            return NotImplemented
        return handler(self, *args, **kwargs)


# --------------------------------------------------------------------------
# Engine operation handlers
# --------------------------------------------------------------------------


def _result(value: object, result: TracedValue, inplace: bool):
    if inplace and type(value) is TracedValue:
        return value._rebind(result)
    return result


def _unary(op: type) -> Callable[..., TracedValue]:
    def handler(trace, value, *, inplace=False):
        return _result(value, trace.emit(op, value), inplace)

    return handler


def _binary(op: type) -> Callable[..., TracedValue]:
    def handler(trace, lhs, rhs, *, inplace=False):
        result = trace.emit(op, lhs, rhs)
        # The result batch shape broadcasts both operands; an in-place lhs
        # already has it.
        if inplace and lhs.batch_shape != result.batch_shape:
            raise ValueError(
                f"In-place {op.OPERATION_NAME} requires lhs batch shape "
                f"{tuple(result.batch_shape)}, got {tuple(lhs.batch_shape)}"
            )
        return _result(lhs, result, inplace)

    return handler


def _message(trace: _Trace, message: object, device) -> ir.Value:
    # As in Eager, a Tensor message stays on its device unless `device` names
    # another; the recorder captures a transfer of a recorded Tensor.
    return trace.tensor(message_tensor(message, device))


def _encode(trace, message, *, basis=None, scale=None, device=None):
    prime_ids = trace.engine._basis(basis)
    if scale is None:
        scale = trace.parameters.chain.scale(prime_ids)
    return TracedValue(
        trace,
        ck.EncodeOp(
            _message(trace, message, device),
            list(prime_ids),
            float(scale),
            loc=trace.location(ck.EncodeOp.OPERATION_NAME),
        ).result,
    )


def _prepare_compressed(
    trace,
    message,
    *,
    basis=None,
    scale=None,
    modulus_basis="Q",
    polynomial_domain="ntt",
    device=None,
):
    from fhelium.backend.ckks.codec._periodic import periodic_extent

    prime_ids = trace.engine._basis(basis)
    if scale is None:
        scale = trace.parameters.chain.scale(prime_ids)
    value = _message(trace, message, device)
    shape = ir.RankedTensorType(value.type).shape
    period = shape[-1] if shape else 1
    unique = periodic_extent(period, trace.parameters.ring.N)
    return TracedValue(
        trace,
        ck.PrepareCompressedOp(
            value,
            list(prime_ids),
            float(scale),
            unique,
            polynomial_domain=polynomial_domain,
            modulus_basis=modulus_basis,
            loc=trace.location(ck.PrepareCompressedOp.OPERATION_NAME),
        ).result,
    )


def _to_rns(trace, plaintext, *, modulus_basis="Q"):
    return trace.emit(ck.ToRnsOp, plaintext, modulus_basis=modulus_basis)


def _multiply(trace, lhs, rhs):
    return trace.emit(ck.MultiplyOp, lhs, rhs)


def _multiply_integer_scalar(trace, ciphertext, scalar):
    return trace.emit(
        ck.MultiplyIntegerScalarOp, ciphertext, scalar=int(scalar)
    )


def _key_switch_options(
    output_domain, moddown_rounding, basis_conversion
) -> dict[str, Any]:
    return {
        "output_domain": output_domain,
        "moddown_rounding": moddown_rounding,
        "basis_conversion": basis_conversion,
    }


def _relinearize(
    trace,
    value,
    key=None,
    *,
    rescale=False,
    rescale_rounding="nearest",
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    selected = (
        trace.engine._evaluation_key(
            RelinearizationKey, None, value.prime_ids, value.device
        )
        if key is None
        else key
    )
    return trace.emit(
        ck.RelinearizeOp,
        _retyped(
            trace,
            value,
            rescaled=rescale,
            domain=output_domain,
            component_count=2,
        ),
        value,
        selected,
        rescale=rescale,
        rescale_rounding=rescale_rounding,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
    )


def _rotate_with_key(
    trace,
    value,
    key,
    *,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    return trace.emit(
        ck.RotateOp,
        value,
        key,
        step=key.rotation_step,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
    )


def _rotate_many_with_keys(
    trace,
    value,
    keys,
    *,
    use_hoisting=True,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    keys = list(keys)
    if use_hoisting and value.polynomial_domain == "ntt":
        value = trace.emit(ck.FromNttOp, value)
    source = trace.operand(value)
    op = ck.RotateManyOp(
        source,
        [trace.operand(key) for key in keys],
        [key.rotation_step for key in keys],
        use_hoisting=use_hoisting,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
        loc=trace.location(ck.RotateManyOp.OPERATION_NAME),
    )
    return [
        TracedValue(trace, result, _device_of((value,)))
        for result in op.results
    ]


def _conjugate(
    trace,
    value,
    key=None,
    *,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    selected = (
        trace.engine._evaluation_key(
            ConjugationKey, None, value.prime_ids, value.device
        )
        if key is None
        else key
    )
    return trace.emit(
        ck.ConjugateOp,
        value,
        selected,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
    )


def _retyped(
    trace,
    value,
    *,
    rescaled=False,
    basis=None,
    scale=None,
    domain=None,
    component_count=None,
):
    """The ciphertext type of ``value`` with the given changes.

    ``rescaled`` moves to ``basis`` (default the next chain basis) and
    divides the scale by the binary64 rescale ratio; ``domain`` selects the
    polynomial domain with its residue form.
    """

    state = value._read()
    prime_ids = state.prime_ids if basis is None else tuple(basis)
    if scale is None:
        scale = state.scale
    if rescaled:
        if basis is None:
            prime_ids = trace.parameters.chain.next(state.prime_ids)
        scale = state.scale / float(
            trace.parameters.rescale_divisor(state.prime_ids, prime_ids)
        )
    if domain is None:
        domain, residues = state.polynomial_domain, state.residue_representation
    else:
        residues = "montgomery" if domain == "ntt" else "standard"
    return ciphertext_type(
        trace.context,
        prime_ids=prime_ids,
        scale=scale,
        polynomial_domain=domain,
        residue_representation=residues,
        component_count=state.component_count
        if component_count is None
        else component_count,
        modulus_basis=state.modulus_basis,
        batch_shape=state.batch_shape,
    )


def _rescale(trace, value, basis=None, *, rounding="nearest", inplace=False):
    return _result(
        value,
        trace.emit(
            ck.RescaleOp,
            _retyped(trace, value, rescaled=True, basis=basis),
            value,
            rounding=rounding,
        ),
        inplace,
    )


def _mod_switch(trace, value, basis, *, inplace=False):
    target = tuple(basis)
    source = value._read().prime_ids
    scale = (
        None
        if set(target) <= set(source)
        else trace.parameters.chain.scale(target)
    )
    return _result(
        value,
        trace.emit(
            ck.ModSwitchOp,
            _retyped(trace, value, basis=target, scale=scale),
            value,
        ),
        inplace,
    )


def _ciphertext_terms(ciphertexts) -> list[TracedValue]:
    # As in Eager, one batched ciphertext enumerates the terms along its first
    # batch axis.
    if isinstance(ciphertexts, (list, tuple)):
        return list(ciphertexts)
    if ciphertexts.batch_shape:
        return list(ciphertexts.unbind_batch())
    return [ciphertexts]


def _sum_plaintext_products(
    trace, ciphertexts, plaintexts, *, implementation=None, term_chunk_size=None
):
    def values(items):
        if isinstance(items, (list, tuple)):
            return [trace.operand(item) for item in items]
        return [trace.operand(items)]

    ciphertexts = _ciphertext_terms(ciphertexts)

    attributes: dict[str, Any] = {}
    if implementation is not None:
        attributes["implementation"] = implementation
    if term_chunk_size is not None:
        attributes["term_chunk_size"] = term_chunk_size
    plaintexts = values(plaintexts)
    trace.plaintext_sums |= len(plaintexts) > 1
    return TracedValue(
        trace,
        ck.SumPlaintextProductsOp(
            values(ciphertexts),
            plaintexts,
            **attributes,
            loc=trace.location(ck.SumPlaintextProductsOp.OPERATION_NAME),
        ).result,
        _device_of(tuple(ciphertexts)),
    )


def _iter_rotations_with_keys(
    trace,
    value,
    keys,
    *,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    # One hoisted rotate_many; None is the identity in the output domain.
    keys = list(keys)
    rotated = iter(
        _rotate_many_with_keys(
            trace,
            value,
            [key for key in keys if key is not None],
            output_domain=output_domain,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )
        if any(key is not None for key in keys)
        else ()
    )
    identity = value
    if output_domain == "ntt" and any(key is None for key in keys):
        identity = trace.emit(ck.ToNttOp, value)
    return iter(
        [identity.clone() if key is None else next(rotated) for key in keys]
    )


def _sum_rotations(
    trace,
    terms,
    *,
    rescale=False,
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    terms = list(terms)
    if not terms:
        raise ValueError("Rotation sum requires at least one term")
    return TracedValue(
        trace,
        ck.RotationSumOp(
            _retyped(
                trace,
                terms[0][0],
                rescaled=rescale,
                domain="coefficient",
                component_count=2,
            ),
            [trace.operand(value) for value, _ in terms],
            [trace.operand(key) for _, key in terms if key is not None],
            [0 if key is None else key.rotation_step for _, key in terms],
            rescale=rescale,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
            loc=trace.location(ck.RotationSumOp.OPERATION_NAME),
        ).result,
        _device_of([value for value, _ in terms]),
    )


def _sum_plaintext_product_groups(
    trace,
    ciphertexts,
    plaintext_groups,
    *,
    implementation=None,
    term_chunk_size=None,
):
    def values(items):
        if isinstance(items, (list, tuple)):
            return [trace.operand(item) for item in items]
        return [trace.operand(items)]

    def row_values(row):
        # A batched row enumerates its terms along its first batch axis.
        if not isinstance(row, (list, tuple)) and row.batch_shape:
            return [
                trace.emit(ck.SelectBatchOp, row, index=index, dim=0).value
                for index in range(row.batch_shape[0])
            ]
        return values(row)

    ciphertexts = _ciphertext_terms(ciphertexts)
    rows = [row_values(row) for row in plaintext_groups]
    attributes: dict[str, Any] = {"group_count": len(rows)}
    if implementation is not None:
        attributes["implementation"] = implementation
    if term_chunk_size is not None:
        attributes["term_chunk_size"] = term_chunk_size
    sources = tuple(ciphertexts)
    plaintexts = [value for row in rows for value in row]
    trace.plaintext_sums |= len(plaintexts) > 1
    return TracedValue(
        trace,
        ck.SumPlaintextProductsOp(
            values(ciphertexts),
            plaintexts,
            **attributes,
            loc=trace.location(ck.SumPlaintextProductsOp.OPERATION_NAME),
        ).result,
        _device_of(sources),
    )


def _sum_integer_scalar_products(
    trace, ciphertexts, weights, *, weight_scale=1.0, weight_bits=None
):
    sources = (
        list(ciphertexts)
        if isinstance(ciphertexts, (list, tuple))
        else [ciphertexts]
    )
    weights = torch.as_tensor(weights, dtype=torch.int64).to(sources[0].device)
    attributes: dict[str, Any] = {"weight_scale": float(weight_scale)}
    if weight_bits is not None:
        attributes["weight_bits"] = int(weight_bits)
    return TracedValue(
        trace,
        ck.SumIntegerScalarProductsOp(
            [trace.operand(value) for value in sources],
            trace.operand(weights),
            **attributes,
            loc=trace.location(ck.SumIntegerScalarProductsOp.OPERATION_NAME),
        ).result,
        _device_of(tuple(sources)),
    )


def _multiply_by_monomial(trace, value, exponent):
    return trace.emit(
        ck.MultiplyMonomialOp,
        value,
        exponent=int(exponent) % (2 * trace.engine.parameters.ring.N),
    )


def _rotation_steps(trace, value, step) -> tuple:
    normalized = RotationKey.normalize_step(
        step, ring_dimension=trace.engine.ring_dimension
    )
    return (
        ()
        if normalized == 0
        else trace.engine._rotation_key_path(value, normalized)
    )


def _rotate_by_step(
    trace,
    value,
    rotation_step,
    *,
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    result = value.clone()
    for key in _rotation_steps(trace, value, rotation_step):
        result = _rotate_with_key(
            trace,
            result,
            key,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )
    return result


def _rotate_many_by_steps(
    trace,
    value,
    rotation_steps,
    *,
    use_hoisting=True,
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    # Direct keys share one hoisted rotate_many; key paths rotate in sequence.
    paths = [_rotation_steps(trace, value, step) for step in rotation_steps]
    direct = [path[0] for path in paths if len(path) == 1]
    rotated = iter(
        _rotate_many_with_keys(
            trace,
            value,
            direct,
            use_hoisting=use_hoisting,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )
        if direct
        else ()
    )
    return [
        next(rotated)
        if len(path) == 1
        else _rotate_by_step(
            trace,
            value,
            step,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )
        for step, path in zip(rotation_steps, paths, strict=True)
    ]


def _scalar_scale(value, scalar_scale) -> float:
    return float(value.scale if scalar_scale is None else scalar_scale)


def _add_scalar(trace, ciphertext, scalar, *, scalar_scale=None):
    return trace.emit(
        ck.AddScalarOp,
        ciphertext,
        scalar=float(scalar),
        scalar_scale=_scalar_scale(ciphertext, scalar_scale),
    )


def _multiply_constant(
    trace, ciphertext, constant, *, output_scale=None, rescale=True
):
    if rescale:
        # Eager composes the rescaled product from captured operations.
        return NotImplemented
    if isinstance(constant, complex):
        raise TypeError(
            "multiply_constant without rescale requires a real constant"
        )
    return trace.emit(
        ck.MultiplyScalarOp,
        ciphertext,
        scalar=float(constant),
        scalar_scale=_scalar_scale(
            ciphertext,
            None if output_scale is None else output_scale / ciphertext.scale,
        ),
    )


def _sum_ciphertexts(trace, ciphertexts):
    if not ciphertexts:
        raise ValueError("sum_ciphertexts requires at least one value")
    result = ciphertexts[0].clone()
    for value in ciphertexts[1:]:
        result = trace.emit(ck.AddOp, result, value)
    return result


def _sum_ciphertext_batch(trace, batch, *, dim=0):
    if batch.batch_shape[dim] == 1:
        return batch.select_batch(0, dim=dim)
    return trace.emit(ck.SumBatchOp, batch, dim=dim)


def _prepare_plaintext(
    trace,
    plaintext,
    *,
    modulus_basis="Q",
    polynomial_domain="coefficient",
    ntt=False,
):
    value = trace.emit(ck.ToRnsOp, plaintext, modulus_basis=modulus_basis)
    value = trace.emit(ck.ToMontgomeryOp, value)
    if ntt or polynomial_domain == "ntt":
        value = trace.emit(ck.ToNttOp, value)
    return value


def _prepare_plaintext_for_multiplication(
    trace, plaintext, *, modulus_basis="Q"
):
    return _prepare_plaintext(
        trace, plaintext, modulus_basis=modulus_basis, ntt=True
    )


def _sum_rotated_plaintext_product_groups(
    trace,
    ciphertext,
    rotation_keys,
    plaintext_groups,
    *,
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    terms = _iter_rotations_with_keys(
        trace,
        ciphertext,
        rotation_keys,
        output_domain="ntt",
        moddown_rounding=moddown_rounding,
        basis_conversion=basis_conversion,
    )
    return _sum_plaintext_product_groups(trace, list(terms), plaintext_groups)


def _switch_key(
    trace,
    value,
    key,
    *,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    return trace.emit(
        ck.SwitchKeyOp,
        value,
        key,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
    )


def _validate_ciphertext(trace, value):
    # A traced value's state is its verified IR type.
    return None if type(value) is TracedValue else NotImplemented


def _modulus_raise(trace, value, basis=None):
    return trace.emit(
        ck.ModulusRaiseOp,
        _retyped(
            trace,
            value,
            basis=trace.engine._basis(basis),
            domain="coefficient",
            component_count=2,
        ),
        value,
    )


def _encapsulated_modulus_raise(
    trace,
    value,
    low_key,
    return_key,
    *,
    low_p_moduli,
    return_prime,
    return_p_moduli,
    basis=None,
    moddown_rounding="nearest",
):
    return trace.emit(
        ck.EncapsulatedModulusRaiseOp,
        _retyped(
            trace,
            value,
            basis=trace.engine._basis(basis),
            domain="coefficient",
            component_count=2,
        ),
        value,
        low_key,
        return_key,
        low_p_moduli=[int(m) for m in low_p_moduli],
        return_prime=int(return_prime),
        return_p_moduli=[int(m) for m in return_p_moduli],
        moddown_rounding=moddown_rounding,
    )


def _reinterpret(
    trace, value, target_scale, *, max_relative_change=None, inplace=False
):
    from fhelium.eager._engine import reinterpreted_scale

    scale = reinterpreted_scale(value.scale, target_scale, max_relative_change)
    return _result(
        value,
        trace.emit(ck.ReinterpretScaleOp, value, scale=float(scale)),
        inplace,
    )


# Operations of term-wise sums: additions (0), plaintext products (1) and
# rotations (2). Logical products count whatever their operands are.
_TERMWISE: dict[type, int] = {
    ck.AddOp: 0,
    lg.AddOp: 0,
    ck.MultiplyPlaintextOp: 1,
    lg.MultiplyOp: 1,
    ck.RotateOp: 2,
    lg.RollOp: 2,
}


_HANDLERS: dict[str, Callable[..., object]] = {
    "reinterpret_at_scale": _reinterpret,
    "iter_rotations_with_keys": _iter_rotations_with_keys,
    "validate_ciphertext": _validate_ciphertext,
    "sum_rotations": _sum_rotations,
    "sum_plaintext_product_groups": _sum_plaintext_product_groups,
    "sum_integer_scalar_products": _sum_integer_scalar_products,
    "multiply_by_monomial": _multiply_by_monomial,
    "rotate_by_step": _rotate_by_step,
    "rotate_many_by_steps": _rotate_many_by_steps,
    "add_scalar": _add_scalar,
    "multiply_constant": _multiply_constant,
    "sum_ciphertexts": _sum_ciphertexts,
    "sum_ciphertext_batch": _sum_ciphertext_batch,
    "prepare_plaintext_for_addition": _prepare_plaintext,
    "prepare_plaintext_for_multiplication": _prepare_plaintext_for_multiplication,
    "sum_rotated_plaintext_product_groups": _sum_rotated_plaintext_product_groups,
    "switch_key": _switch_key,
    "montgomery_residues_to_standard_residues": _unary(ck.ToStandardOp),
    "modulus_raise": _modulus_raise,
    "encapsulated_modulus_raise": _encapsulated_modulus_raise,
    "bootstrap": _Trace.bootstrap,
    "all_reduce_add_ciphertext": _Trace.all_reduce,
    "broadcast_ciphertext": _Trace.broadcast,
    "broadcast_plaintext": _Trace.broadcast,
    "broadcast_compressed_plaintext": _Trace.broadcast,
    "all_gather_ciphertexts": _Trace.all_gather,
    "gather_ciphertexts": _Trace.gather,
    "encode": _encode,
    "prepare_compressed_plaintext": _prepare_compressed,
    "integer_coefficients_to_rns": _to_rns,
    "standard_residues_to_montgomery_residues": _unary(ck.ToMontgomeryOp),
    "coefficient_domain_to_ntt_domain": _unary(ck.ToNttOp),
    "ntt_domain_to_coefficient_domain": _unary(ck.FromNttOp),
    "add": _binary(ck.AddOp),
    "subtract": _binary(ck.SubtractOp),
    "negate": _unary(ck.NegateOp),
    "multiply": _multiply,
    "multiply_plaintext": _binary(ck.MultiplyPlaintextOp),
    "multiply_integer_scalar": _multiply_integer_scalar,
    "add_plaintext": _binary(ck.AddPlaintextOp),
    "sum_plaintext_products": _sum_plaintext_products,
    "relinearize": _relinearize,
    "rotate_with_key": _rotate_with_key,
    "rotate_many_with_keys": _rotate_many_with_keys,
    "conjugate": _conjugate,
    "rescale": _rescale,
    "mod_switch": _mod_switch,
}


# --------------------------------------------------------------------------
# Entry
# --------------------------------------------------------------------------

_SOURCE_TYPES = (
    torch.Tensor,
    Ciphertext,
    Plaintext,
    CompressedPlaintext,
    KeySwitchKey,
)


# The storage Tensor fields of the value types among _SOURCE_TYPES.
_STORAGE_FIELDS = ("message", "data", "implicit_data")


def _locate(
    value: object,
    path: Path,
    found: dict[int, Path],
    located: list[object],
    depth: int = 0,
) -> None:
    """Record the paths of the material values reachable from the arguments and of the storage Tensors of the values among them, and collect those values and Tensors in ``located``."""

    if isinstance(value, _SOURCE_TYPES):
        if id(value) in found:
            return
        found[id(value)] = path
        located.append(value)
        if not isinstance(value, torch.Tensor):
            fields = vars(value)
            for name in _STORAGE_FIELDS:
                tensor = fields.get(name)
                if isinstance(tensor, torch.Tensor):
                    _locate(tensor, (*path, ("attr", name)), found, located)
    elif depth < 4 and isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _locate(item, (*path, ("index", index)), found, located, depth + 1)
    elif depth < 4 and isinstance(value, dict):
        for key, item in value.items():
            _locate(item, (*path, ("key", key)), found, located, depth + 1)


def _storage(tensor: torch.Tensor) -> tuple[torch.device, int] | None:
    """The device and data pointer of the storage of ``tensor``, or None when it has none."""

    if tensor.device.type == "meta":
        return None
    pointer = tensor.untyped_storage().data_ptr()
    return None if pointer == 0 else (tensor.device, pointer)


def _describe(path: Path) -> str:
    text = "arguments"
    for kind, step in path:
        text += f".{step}" if kind == "attr" else f"[{step!r}]"
    return text


def _contiguous(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.device]:
    strides = []
    step = 1
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return shape, tuple(reversed(strides)), dtype, device


def _rebuild(structure: object, results: Sequence[TracedValue]) -> object:
    """The output structure ``structure`` of result indices with ``results``."""
    if isinstance(structure, int):
        return results[structure]
    return type(cast(Any, structure))(
        _rebuild(item, results) for item in cast(Any, structure)
    )


def _flatten(value: object, results: list[TracedValue]) -> Any:
    if type(value) is TracedValue:
        results.append(value)
        return len(results) - 1
    if isinstance(value, (tuple, list)):
        return type(value)(_flatten(item, results) for item in value)
    raise TypeError(
        f"captured outputs must be traced values, got {type(value).__name__}"
    )


def capture(
    function: Callable[..., object],
    engine: Engine,
    arguments: Sequence[object],
    *,
    context: ir.Context | None = None,
    name: str = "entry",
    names: Mapping[int, str] | None = None,
    nested: bool = True,
) -> CapturedFunction:
    """Call ``function(*arguments)`` once and record its Engine calls.

    Ciphertext arguments become function arguments typed by their current
    state; other arguments are passed unchanged, and the values that the
    function consumes from them become located materials. ``names`` maps
    ``id(material)`` to the symbol that material receives instead of a
    generated one. With ``nested``, calls of compiled callables that are not
    inlined record calls of their specializations (:meth:`_Trace.call`);
    otherwise those callables are inlined.
    """

    from fhelium.distributed._value_collectives import _capture_values

    context = context or create_context()
    positions = tuple(
        i for i, a in enumerate(arguments) if isinstance(a, Ciphertext)
    )
    device = next(
        (arguments[i].data.device for i in positions),  # type: ignore[union-attr]
        None,
    )
    sources: dict[int, Path] = {}
    located: list[object] = []
    for index, argument in enumerate(arguments):
        if index not in positions:
            _locate(argument, (("index", index),), sources, located)
    with context, ir.Location.unknown(context):
        trace = _Trace(context, engine, device, sources, names, located, nested)
        module = trace.module = ir.Module.create()
        set_module_parameters(module.operation, engine.parameters)
        input_types = [
            trace.ciphertext_type(arguments[i])  # type: ignore[arg-type]
            for i in positions
        ]
        with ir.InsertionPoint(module.body):
            function_op = func.FuncOp(
                name, ir.FunctionType.get(input_types, [])
            )
        block = function_op.add_entry_block()
        call_arguments = list(arguments)
        for position, argument in zip(positions, block.arguments):
            call_arguments[position] = TracedValue(
                trace,
                argument,
                arguments[position].data.device,  # type: ignore[union-attr]
            )
        with ir.InsertionPoint(block):
            with (
                engine.capture_hook(trace.handle),
                _capture_values(trace.handle),
                constant_cache_overlay(),
                _TensorRecorder(trace),
                capturing(context),
            ):
                returned = function(*call_arguments)
            results: list[TracedValue] = []
            outputs = _flatten(returned, results)
            func.ReturnOp([result.value for result in results])
        function_op.attributes["function_type"] = ir.TypeAttr.get(
            ir.FunctionType.get(input_types, [r.value.type for r in results])
        )
    return CapturedFunction(
        context=context,
        module=module,
        parameters=engine.parameters,
        materials=trace.materials,
        outputs=outputs,
        name=name,
        arguments=positions,
        sources=trace.located,
        calls=trace.calls,
        derived=trace.derived,
        units=trace.units,
        termwise=bool(trace.termwise[0])
        and max(trace.termwise[1], trace.termwise[2]) >= 2,
        plaintext_sums=trace.plaintext_sums,
    )

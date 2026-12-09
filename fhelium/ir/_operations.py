r"""Catalog of FHElium operations by MLIR operation name, with the residue structure that Backend code generation reads.

Every operation that Eager dispatches or the Backend registry resolves has an entry in :data:`OPERATIONS`: its name (``fhelium_ckks.*``, ``fhelium_rns.*``, ``fhelium_ntt.*``, ``fhelium_dist.*``, ``fhelium_memory.*``) and its effect.

RNS and NTT operations declare their access patterns and component bodies in C++ (``csrc/include/fhelium/access.h``), which the compiler's region partitioning and the code generators share; :func:`operation_structure` returns that declaration for one operation instance as an :class:`OperationStructure`. Its operands have roles:

- ``data``: a residue bundle read at the result's coefficient, prime row and batch position;
- ``compact``: a compressed plaintext row read through its compression layout;
- ``key``: a two-component evaluation-key digit read at the result's QP rows;
- ``parameters`` and ``table``: per-row modulus constants and transform tables;
- ``index``: a per-coefficient index or sign table shared by all rows, components and batch entries;
- ``seed``: the seed rows from which a seeded key digit derives its second component;
- ``reuse``: an NTT/Montgomery value whose rows ``[reuse_start, reuse_start + reuse_count)`` give the result rows of a forward transform at the same row numbers.

The result layout states how result extents follow from the data operands. ``same`` keeps the first data operand's layout; ``select`` removes the component axis by selecting component ``component``; ``pack`` stacks single-component operands on a new component axis; ``key_product`` forms two components from one digit row; ``component_product`` forms three components from two two-component operands; ``transform`` is a polynomial transform along the coefficient axis, whose stages a Backend schedules. ``permute`` keeps the data layout and reads each result coefficient from the coefficient selected by the ``index`` operands. ``reduce_rows`` computes every result row at one coefficient from all prime rows of the data operand at that coefficient; the result row set is a subset of the input rows, and the per-row constants come from the ``parameters`` operands.

``body`` is None when the operation's arithmetic is not expressed as scalar component expressions; a code generator then needs an implementation specific to the layout. The body gives every result component as a :class:`Scalar` expression of operand components at one coefficient, row and batch position. Arithmetic is modulo the row's prime $q_i$: ``add`` and ``subtract`` give standard residues in $[0,q_i)$, ``add_lazy`` adds without the final reduction, ``negate`` maps $x\mapsto (q_i-x)\bmod q_i$, ``multiply`` is the Montgomery product $xyR^{-1}$, and ``to_montgomery``/``from_montgomery`` multiply by $R$ and $R^{-1}$. A ``compact`` node reads the compressed plaintext entry of the current coefficient; its first datum selects the compression layout (cyclic, contiguous or strided sparse).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Literal, TypeAlias, cast

Role: TypeAlias = Literal[
    "data", "compact", "key", "parameters", "table", "index", "seed", "reuse"
]
Layout: TypeAlias = Literal[
    "same",
    "select",
    "pack",
    "key_product",
    "component_product",
    "transform",
    "permute",
    "reduce_rows",
]
COMPRESSION_LAYOUTS = ("cyclic", "contiguous", "strided_sparse")

# Enumerator orders of fhelium/access.h.
_ROLES: tuple[Role, ...] = (
    "data",
    "compact",
    "key",
    "parameters",
    "table",
    "index",
    "seed",
    "reuse",
)
_LAYOUTS: tuple[Layout, ...] = (
    "same",
    "select",
    "pack",
    "key_product",
    "component_product",
    "transform",
    "permute",
    "reduce_rows",
)
_SCALAR_OPS = (
    "load",
    "compact",
    "multiply",
    "to_montgomery",
    "from_montgomery",
    "add_lazy",
    "add",
    "subtract",
    "negate",
)


@dataclass(frozen=True)
class Scalar:
    """One residue expression; ``load`` leaves carry ``(operand, component)``."""

    op: str
    args: tuple[Scalar, ...] = ()
    data: tuple[int, ...] = ()


ComponentBody: TypeAlias = Callable[[tuple[int, ...]], tuple[Scalar, ...]]
"""Map the component count of every operand position (0 for non-data roles) to the result components."""


@dataclass(frozen=True)
class OperationStructure:
    """Operand roles, result layout and component body of one operation instance.

    ``plaintext`` marks operations whose second ``data`` operand is a prepared plaintext row without a component axis. ``accepted`` is False when this instance's attributes select semantics the body does not express.
    """

    roles: tuple[Role, ...]
    layout: Layout
    body: ComponentBody | None = None
    component: int | None = None
    accepted: bool = True
    plaintext: bool = False

    def operands(self, *roles: Role) -> tuple[int, ...]:
        """Return operand positions with one of ``roles``."""
        return tuple(i for i, role in enumerate(self.roles) if role in roles)


OperationEffect = Literal["pure", "rng-write", "opaque"]
"""``pure`` operations depend only on their operands; ``rng-write`` operations draw randomness; ``opaque`` operations communicate with other processes."""


@dataclass(frozen=True)
class OperationInfo:
    """Effect of one named operation."""

    name: str
    effect: OperationEffect = "pure"


_EFFECTS: dict[str, OperationEffect] = {
    "fhelium_ckks.prepare_compressed": "rng-write",
    "fhelium_ckks.encode": "rng-write",
    "fhelium_ckks.encrypt": "rng-write",
    "fhelium_ckks.add_scalar": "rng-write",
    "fhelium_ckks.multiply_scalar": "rng-write",
    "fhelium_dist.broadcast": "opaque",
    "fhelium_dist.all_gather": "opaque",
    "fhelium_dist.gather": "opaque",
    "fhelium_dist.all_reduce_add_ciphertext": "opaque",
}

_NAMES = (
    *(
        f"fhelium_ckks.{name}"
        for name in (
            "prepare_compressed",
            "encode",
            "decode",
            "integer_coefficients_to_rns",
            "encrypt",
            "decrypt",
            "multiply",
            "relinearize",
            "switch_key",
            "conjugate",
            "rotate",
            "rotate_many",
            "rotation_sum",
            "grouped_rotation_weighted_sum",
            "modulus_raise",
            "encapsulated_modulus_raise",
            "add_scalar",
            "multiply_scalar",
            "tensor_call",
            "stack_batch",
            "select_batch",
        )
    ),
    *(
        f"fhelium_rns.{name}"
        for name in (
            "add_compressed_plaintext",
            "multiply_compressed_plaintext",
            "add_standard",
            "subtract_standard",
            "negate_standard",
            "add_plaintext",
            "multiply_plaintext",
            "rescale",
            "extract_component",
            "pack_two_components",
            "pack_three_components",
            "montgomery_multiply",
            "tensor_product",
            "key_switch_digit_product",
            "add_montgomery_lazy",
            "moddown_qp_to_q",
            "moddown_ntt_qp_to_q",
            "moddown_add_rescale",
            "coefficient_automorphism",
            "standard_to_montgomery",
            "montgomery_to_standard",
            "crt_basis_extend",
            "crt_modup_digit",
            "centered_basis_extend",
            "slice_rows",
            "scale_and_pad_rows",
            "rounded_trailing_quotient",
            "sum_standard_batch",
            "montgomery_weighted_sum",
            "montgomery_weighted_sums",
            "hybrid_modup_digit",
            "restrict_basis",
            "reinterpret_scale",
            "multiply_integer_scalar",
            "sum_integer_scalar_products",
            "fused",
        )
    ),
    *(
        f"fhelium_ntt.{name}"
        for name in (
            "automorphism",
            "coefficient_standard_to_ntt_montgomery",
            "coefficient_montgomery_to_ntt_montgomery",
            "ntt_montgomery_to_coefficient_standard",
            "ntt_montgomery_to_coefficient_montgomery",
        )
    ),
    *(
        f"fhelium_dist.{name}"
        for name in (
            "rank",
            "group_size",
            "broadcast",
            "all_gather",
            "gather",
            "all_reduce_add_ciphertext",
        )
    ),
    "fhelium_memory.transfer",
)

OPERATIONS: Mapping[str, OperationInfo] = MappingProxyType(
    {name: OperationInfo(name, _EFFECTS.get(name, "pure")) for name in _NAMES}
)
"""First-party operations by name."""


def _scalar(item: tuple) -> Scalar:
    op, args, data = item
    return Scalar(_SCALAR_OPS[op], tuple(map(_scalar, args)), tuple(data))


def _body(
    name: str,
    operand_count: int,
    attributes: dict[str, object],
    counts: tuple[int, ...],
) -> tuple[Scalar, ...]:
    from fhelium._mlir._mlir_libs import _fhelium_cost

    return tuple(
        map(
            _scalar,
            _fhelium_cost.access_body(
                name, operand_count, attributes, list(counts)
            ),
        )
    )


_RESOLVED: dict[object, OperationStructure | None] = {}


def operation_structure(
    name: str, operand_count: int, attributes: Mapping[str, object]
) -> OperationStructure | None:
    """Return the residue structure of one instance of operation ``name``, or None when it declares no access.

    ``attributes`` holds Python values; strings, integers and tuples of them select the instance and enter the memoization key.
    """
    facts: dict[str, object] = {
        k: v for k, v in attributes.items() if isinstance(v, (str, int, tuple))
    }
    key = (name, operand_count, tuple(sorted(facts.items())))
    structure = _RESOLVED.get(key, key)
    if structure is not key:
        return cast("OperationStructure | None", structure)
    from fhelium._mlir._mlir_libs import _fhelium_cost

    access = _fhelium_cost.access(name, operand_count, facts)
    if access is None:
        _RESOLVED[key] = None
        return None
    operands, layout, component, expressed, plaintext = cast("tuple", access)
    found = _LAYOUTS[layout]
    computed = found in ("transform", "permute", "reduce_rows")
    structure = _RESOLVED[key] = OperationStructure(
        tuple(_ROLES[role] for role, _, _ in operands),
        found,
        partial(_body, name, operand_count, facts) if expressed else None,
        component if component >= 0 else None,
        expressed or computed,
        plaintext,
    )
    return structure


__all__ = [
    "COMPRESSION_LAYOUTS",
    "OPERATIONS",
    "OperationEffect",
    "OperationInfo",
    "OperationStructure",
    "Scalar",
    "operation_structure",
]

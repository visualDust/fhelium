"""Shape constraints shared by Triton region selection and concrete binding."""

from __future__ import annotations

from collections.abc import Sequence

from fhelium.ir._operations import OperationStructure

Shape = tuple[int, ...] | None

GENERATED_LAYOUTS = frozenset(
    (
        "same",
        "select",
        "pack",
        "key_product",
        "component_product",
        "transform",
        "permute",
    )
)
"""Result layouts whose access the Triton code generator emits. A generated ``permute`` reads a region input through one unsigned index table; ``reduce_rows`` operations are region boundaries."""


def generated_structure(operation) -> OperationStructure | None:
    """Return the registered structure of a region operation when its layout is in :data:`GENERATED_LAYOUTS`."""
    structure = operation.structure
    if structure is None or structure.layout not in GENERATED_LAYOUTS:
        return None
    return structure


def polynomial_shape(state) -> tuple[int, ...] | None:
    """Recover polynomial storage extents from represented value state.

    Polynomial bundles store ``[component?, *batch, prime, coefficient]``: prime identities determine the row extent and ``components`` the leading component axis. Missing batch, prime or ring facts leave the shape unresolved.
    """
    batch, primes = state.get("batch_shape"), state.get("prime_ids")
    ring = state.get("ring_dimension")
    if batch is None or primes is None or not isinstance(ring, int):
        return None
    components = state.get("components")
    return (
        *((components,) if isinstance(components, int) else ()),
        *batch,
        len(primes),
        ring,
    )


def broadcast_batch(*shapes: Sequence[int]) -> tuple[int, ...]:
    """Right-aligned broadcast of batch shapes; a missing or size-one axis takes the other extent."""
    rank = max(map(len, shapes), default=0)
    batch = [1] * rank
    for shape in shapes:
        for axis, extent in enumerate(shape, rank - len(shape)):
            if extent != 1:
                if batch[axis] not in (1, extent):
                    raise ValueError(
                        f"Batch shapes {tuple(map(tuple, shapes))} do not broadcast"
                    )
                batch[axis] = extent
    return tuple(batch)


def batch_of(shape: tuple[int, ...], component_axis: bool) -> tuple[int, ...]:
    """Batch extents of ``[component?, *batch, prime, coefficient]`` storage."""
    return shape[1:-2] if component_axis else shape[:-2]


def result_layout(
    structure: OperationStructure,
    shapes: Sequence[Shape],
    component_axes: Sequence[bool],
) -> tuple[Shape, bool]:
    """Check known extents and infer an output layout; unknown shapes stay unknown.

    ``shapes`` and ``component_axes`` describe the operands with ``data`` or ``compact`` roles, in operand order. Operand batch axes broadcast right-aligned after any component axis; the result has the broadcast batch shape.
    """
    first = shapes[0]
    axis = component_axes[0]
    for shape in shapes:
        if shape is not None and len(shape) < 2:
            raise ValueError(
                "Triton RNS values require prime and polynomial axes"
            )
    if structure.layout == "select":
        component = structure.component
        if not axis:
            raise ValueError(
                "Fusion component extraction requires a component axis"
            )
        if (
            component is None
            or component < 0
            or first is not None
            and component >= first[0]
        ):
            raise ValueError(
                "Fusion component extraction is outside its source extent"
            )
        return (None if first is None else first[1:]), False
    if structure.layout == "pack":
        if any(component_axes):
            raise ValueError("Fusion packing requires polynomial operands")
        if any(shape is None for shape in shapes):
            return None, True
        if any(shape[-2:] != first[-2:] for shape in shapes):  # type: ignore[index]
            raise ValueError("Fusion packing requires equal polynomial extents")
        batch = broadcast_batch(*(shape[:-2] for shape in shapes))  # type: ignore[index]
        return (len(shapes), *batch, *first[-2:]), True  # type: ignore[index]
    if structure.layout == "key_product":
        if axis:
            raise ValueError(
                "A key-switch digit requires one polynomial bundle"
            )
        return (None if first is None else (2, *first)), True
    if structure.layout == "component_product":
        if not all(component_axes) or any(
            shape is not None and shape[0] != 2 for shape in shapes
        ):
            raise ValueError("A tensor product requires two-component operands")
        if any(shape is None for shape in shapes):
            return None, True
        if any(shape[-2:] != first[-2:] for shape in shapes):  # type: ignore[index]
            raise ValueError(
                "A tensor product requires equal polynomial extents"
            )
        batch = broadcast_batch(*(shape[1:-2] for shape in shapes))  # type: ignore[index]
        return (3, *batch, *first[-2:]), True  # type: ignore[index]
    compact = "compact" in structure.roles
    plaintext = structure.plaintext
    batches = [] if first is None else [batch_of(first, axis)]
    for shape, rhs_axis in zip(shapes[1:], component_axes[1:], strict=True):
        if plaintext and rhs_axis:
            raise ValueError("Prepared plaintext cannot carry a component axis")
        if first is None or shape is None:
            continue
        if (
            shape[-2] != first[-2]
            or (not compact and shape[-1] != first[-1])
            or (compact and (shape[-1] <= 0 or first[-1] % shape[-1]))
        ):
            raise ValueError(
                "Fusion arithmetic requires matching prime and polynomial extents"
            )
        batches.append(batch_of(shape, rhs_axis))
        lhs_components = first[0] if axis else 1
        rhs_components = shape[0] if rhs_axis else 1
        if not plaintext and rhs_components not in (1, lhs_components):
            raise ValueError("Fusion arithmetic component extents differ")
    if first is None or len(batches) < len(shapes):
        return None, axis
    batch = broadcast_batch(*batches)
    return (*first[: int(axis)], *batch, *first[-2:]), axis


def check_ntt_extent(n: int | None) -> None:
    if n is not None and (n < 256 or n & (n - 1)):
        raise ValueError(
            "Compact NTT fusion requires a power-of-two extent >= 256"
        )


def check_ntt_layouts(layouts: Sequence[tuple[Shape, bool]]) -> None:
    """Require common known transform/output batches and a supported polynomial extent."""
    known = [(shape, axis) for shape, axis in layouts if shape is not None]
    if not known:
        return
    first, first_axis = known[0]
    assert first is not None
    batch = first[1:-2] if first_axis else first[:-2]
    for shape, axis in known:
        assert shape is not None
        if (
            shape[-2:] != first[-2:]
            or (shape[1:-2] if axis else shape[:-2]) != batch
        ):
            raise ValueError(
                "One NTT fusion region requires a common batch shape and prime extent"
            )
        check_ntt_extent(shape[-1])

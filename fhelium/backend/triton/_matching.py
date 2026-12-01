"""Check that a fused region consists of RNS expressions and NTT transforms the Triton code generator implements."""

from __future__ import annotations

import torch

from fhelium.backend.fusion import FusedRegion, RegionOperation, RegionValue

from ._layout import check_ntt_extent, check_ntt_layouts, generated_structure


def transform(operation: RegionOperation) -> bool:
    structure = generated_structure(operation)
    return structure is not None and structure.layout == "transform"


def compact(value: RegionValue) -> bool:
    """Whether ``value`` holds compressed plaintext rows rather than full polynomial rows."""
    if value.kind == "compressed":
        return True
    if value.component_axis:
        return False
    for operation, index in value.uses:
        structure = generated_structure(operation)
        if (
            structure is not None
            and index < len(structure.roles)
            and structure.roles[index] == "compact"
        ):
            return True
    return False


def _boundary(
    value: RegionValue,
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Polynomial extent and batch shape of a value that crosses the boundary of an NTT region."""
    shape = value.shape
    if shape is not None:
        check_ntt_layouts([(shape, value.component_axis)])
        return shape[-2:], shape[1:-2] if value.component_axis else shape[:-2]
    dimension = value.state.get("ring_dimension")
    check_ntt_extent(dimension if isinstance(dimension, int) else None)
    batch = value.state.get("batch_shape")
    return None, None if batch is None else tuple(batch)  # type: ignore[arg-type]


class _Region:
    def __init__(self, include_ntt: bool) -> None:
        self.include_ntt = include_ntt
        self.count = 0
        self.anchors = 0
        self.device: torch.device | None = None
        self.known: dict[str, object] = {}
        self.parameter: RegionValue | None = None

    def place(self, current: torch.device) -> bool:
        """Join the CUDA device of one numeric value; an unspecified index may still refine."""
        if (
            self.device is not None
            and self.device.index is not None
            and current.index is not None
            and current.index != self.device.index
        ):
            return False
        if self.device is None or current.index is not None:
            self.device = current
        return True

    def value(self, value: RegionValue) -> bool:
        state = value.state
        for name in ("basis", "prime_ids", "ring_dimension", "dtype"):
            fact = state.get(name)
            if fact is None or fact == "unknown":
                continue
            if name == "dtype":
                fact = str(fact).removeprefix("torch.")
                if fact not in ("int32", "int64"):
                    return False
            if name == "prime_ids" and not fact:
                return False
            if self.known.setdefault(name, fact) != fact:
                return False
        device = state.get("device")
        if device is not None and device != "unknown":
            current = torch.device(str(device))
            if current.type != "cuda" or not self.place(current):
                return False
        shape = value.shape
        if shape is None:
            return True
        if len(shape) < 2:
            return False
        if compact(value):
            return True
        if self.known.setdefault("extent", shape[-2:]) != shape[-2:]:
            return False
        ids = state.get("prime_ids")
        return not isinstance(ids, tuple) or len(ids) == shape[-2]

    def operation(self, operation: RegionOperation) -> bool:
        structure = generated_structure(operation)
        if structure is None or not structure.accepted:
            return False
        if structure.layout == "transform" and not self.include_ntt:
            return False
        # A generated permutation gathers a region input, or a component of
        # one, through one index table.
        if structure.layout == "permute":
            source = operation.operands[0]
            while source.owner is not None and (
                (selected := generated_structure(source.owner)) is not None
                and selected.layout == "select"
            ):
                source = source.owner.operands[0]
            if (
                structure.operands("parameters")
                or len(structure.operands("index")) != 1
                or source.owner is not None
            ):
                return False
        # Generated key products address the active Q rows as one stored slice.
        if "key_q_rows" in operation.attributes:
            return False
        # Natively a tensor product takes five kernels, so one product alone
        # meets the minimum region size.
        self.count += 2 if structure.layout == "component_product" else 1
        self.anchors += structure.layout == "transform"
        # Table placement is part of the numerical ABI as well. Do not infer a
        # CUDA table from the placement of the polynomial payload.
        for index in structure.operands("parameters", "table", "key", "seed"):
            device = operation.operands[index].state.get("device")
            if device is not None and device != "unknown":
                current = torch.device(str(device))
                if current.type != "cuda" or (
                    self.device is not None and current != self.device
                ):
                    return False
                self.device = current
        parameters = structure.operands("parameters")
        if parameters and structure.layout != "transform":
            parameter = operation.operands[parameters[0]]
            if self.parameter is not None and self.parameter is not parameter:
                return False
            self.parameter = parameter
        return all(
            self.value(value)
            for value in (
                *(
                    operation.operands[i]
                    for i in structure.operands("data", "compact")
                ),
                *operation.results,
            )
        )


def match_region(
    region: FusedRegion,
    *,
    include_ntt: bool,
    max_anchors: int | None = None,
) -> int | None:
    """Return the number of computational operations of a supported region, zero for a region of data movement only, or None.

    Every operation must have a generated structure; data operands and results must share their basis, prime rows, ring dimension, integer residue dtype, polynomial extent and CUDA device, and non-transform operations must read one RNS parameter table. A region with NTT transforms requires one batch shape and extent for every transform input and region output, and at most ``max_anchors`` transforms.
    """
    state = _Region(include_ntt)
    try:
        if not all(
            state.operation(operation) for operation in region.operations
        ):
            return None
        if state.count and state.parameter is None:
            return None
        if max_anchors is not None and state.anchors > max_anchors:
            return None
        if state.anchors:
            boundaries = [
                _boundary(operation.operands[0])
                for operation in region.operations
                if transform(operation)
            ] + [_boundary(value) for value in region.outputs]
            if (
                len({extent for extent, _ in boundaries if extent is not None})
                > 1
            ):
                return None
            if len({batch for _, batch in boundaries if batch is not None}) > 1:
                return None
    except (ValueError, TypeError, IndexError):
        return None
    return state.count if state.count == 0 or state.device is not None else None


__all__ = ["compact", "match_region", "transform"]

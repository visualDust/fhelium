"""Describe ``fhelium_rns.fused`` regions for fusion implementations.

A :class:`FusedRegion` is the dataflow of one fused region: its inputs are the distinct Tensors the region reads, in operand order of the lowered call, its operations are RNS and NTT operations in program order and its outputs are the values the region returns. Each value carries the storage and residue facts that code generation reads; each operation carries its name, attribute values and the residue structure registered for it in :mod:`fhelium.ir._operations`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from fhelium.ir._operations import OperationStructure, operation_structure

ValueKind = Literal["polynomial", "compressed", "key", "parameters", "table"]
"""Role of a region value: RNS polynomial data (a ciphertext or plaintext bundle), compressed plaintext rows, evaluation key data, an RNS parameter table, or another table such as NTT twiddles or key seeds."""


class RegionValue:
    """One value of a fused region.

    ``state`` holds the facts known for the value: ``shape``, ``strides``, ``dtype`` and ``device`` of its storage, and residue facts such as ``prime_ids``, ``ring_dimension``, ``batch_shape``, ``components`` (present when storage has a leading component axis), ``polynomial_domain`` and ``residue_representation``. ``owner`` is the operation that defines the value, or None for a region input; ``uses`` lists its consumers as ``(operation, operand index)``.
    """

    __slots__ = ("kind", "state", "owner", "uses")

    def __init__(
        self,
        kind: ValueKind,
        state: Mapping[str, object],
        owner: RegionOperation | None = None,
    ) -> None:
        self.kind = kind
        self.state = state
        self.owner = owner
        self.uses: list[tuple[RegionOperation, int]] = []

    @property
    def component_axis(self) -> bool:
        """Whether storage has a leading ciphertext component axis."""
        return "components" in self.state

    @property
    def shape(self) -> tuple[int, ...] | None:
        shape = self.state.get("shape")
        return None if shape is None else tuple(shape)  # type: ignore[arg-type]


@dataclass(eq=False)
class RegionOperation:
    """One operation of a fused region with its attribute values and registered residue structure."""

    name: str
    operands: tuple[RegionValue, ...]
    results: tuple[RegionValue, ...]
    attributes: Mapping[str, object]
    structure: OperationStructure | None = field(init=False)

    def __post_init__(self) -> None:
        self.structure = operation_structure(
            self.name, len(self.operands), self.attributes
        )
        for index, operand in enumerate(self.operands):
            operand.uses.append((self, index))


@dataclass(eq=False)
class FusedRegion:
    """Dataflow of one ``fhelium_rns.fused`` region and the fusion implementation it names."""

    inputs: tuple[RegionValue, ...]
    operations: tuple[RegionOperation, ...]
    outputs: tuple[RegionValue, ...]
    implementation: str
    montgomery_sites: int

    def add(
        self,
        name: str,
        operands: Sequence[RegionValue],
        results: Sequence[tuple[ValueKind, Mapping[str, object]]],
        attributes: Mapping[str, object],
    ) -> RegionOperation:
        """Append an operation whose results have the given kinds and states."""
        operation = RegionOperation(name, tuple(operands), (), attributes)
        operation.results = tuple(
            RegionValue(kind, state, operation) for kind, state in results
        )
        self.operations = (*self.operations, operation)
        return operation

    def key(self) -> tuple[object, ...]:
        """Return a hashable description of the region.

        Regions with equal keys name the same implementation and have the same value kinds and states, operation names and attributes, and dataflow, so one prepared fusion serves both.
        """
        number = {id(value): index for index, value in enumerate(self.inputs)}
        parts: list[object] = [
            self.implementation,
            self.montgomery_sites,
            tuple((value.kind, _facts(value.state)) for value in self.inputs),
        ]
        for operation in self.operations:
            operands = tuple(number[id(value)] for value in operation.operands)
            for value in operation.results:
                number[id(value)] = len(number)
            parts.append(
                (
                    operation.name,
                    operands,
                    _facts(operation.attributes),
                    tuple(
                        (value.kind, _facts(value.state))
                        for value in operation.results
                    ),
                )
            )
        parts.append(tuple(number[id(value)] for value in self.outputs))
        return tuple(parts)

    def escapes(self, value: RegionValue) -> bool:
        """Whether ``value`` is a region output."""
        return any(output is value for output in self.outputs)


def _facts(mapping: Mapping[str, object]) -> str:
    return repr(sorted(mapping.items()))


__all__ = ["FusedRegion", "RegionOperation", "RegionValue", "ValueKind"]

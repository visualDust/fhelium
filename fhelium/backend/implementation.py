"""Register and resolve operation implementations contributed by Backend components.

Implementation classes declare the operation names they support and a stable implementation name. The registry stores supplied implementation objects, rejects duplicate identities, and resolves an operation name with an optional implementation selection.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, runtime_checkable

import torch

from fhelium.ir._operations import OPERATIONS, OperationEffect, OperationInfo

from .resources import BoundResource, ResourceRequirement

if TYPE_CHECKING:
    from .fusion import FusedRegion
    from .lowering import ExecBuilder


InvocationAttributes: TypeAlias = Mapping[str, Any]
"""Invocation attribute values keyed by name; each operation definition determines the value types."""


@dataclass(frozen=True)
class OperationInvocation:
    """Describe one operation call: its name, operand/result counts, attributes and represented value metadata."""

    operation: str
    operand_count: int
    result_count: int
    attributes: InvocationAttributes = field(default_factory=dict)
    operand_prime_ids: tuple[tuple[int, ...] | None, ...] = ()
    operand_bases: tuple[str | None, ...] = ()
    operand_components: tuple[int | None, ...] = ()
    result_prime_ids: tuple[tuple[int, ...] | None, ...] = ()
    in_place: bool = False

    @classmethod
    def _from_eager(
        cls,
        operation: str,
        operand_count: int,
        result_count: int,
        attributes: InvocationAttributes,
        operand_bases: tuple[str | None, ...] = (),
        in_place: bool = False,
    ) -> OperationInvocation:
        """Construct a descriptor from Engine-owned typed call metadata."""

        invocation = object.__new__(cls)
        object.__setattr__(invocation, "operation", operation)
        object.__setattr__(invocation, "operand_count", operand_count)
        object.__setattr__(invocation, "result_count", result_count)
        object.__setattr__(invocation, "attributes", attributes)
        object.__setattr__(invocation, "operand_prime_ids", ())
        object.__setattr__(
            invocation,
            "operand_bases",
            operand_bases or (None,) * operand_count,
        )
        object.__setattr__(invocation, "operand_components", ())
        object.__setattr__(invocation, "result_prime_ids", ())
        object.__setattr__(invocation, "in_place", in_place)
        return invocation

    def __post_init__(self) -> None:
        if not isinstance(self.operation, str) or not self.operation:
            raise TypeError("Backend invocation requires an operation name")
        if type(self.operand_count) is not int or self.operand_count < 0:
            raise ValueError(
                "Backend invocation operand_count must be nonnegative"
            )
        if type(self.result_count) is not int or self.result_count < 0:
            raise ValueError(
                "Backend invocation result_count must be nonnegative"
            )
        values = dict(self.attributes)
        if any(not isinstance(name, str) or not name for name in values):
            raise ValueError(
                "Backend invocation attribute names must be non-empty"
            )
        object.__setattr__(self, "attributes", MappingProxyType(values))
        for field_name in (
            "operand_prime_ids",
            "operand_bases",
            "operand_components",
        ):
            entries = getattr(self, field_name)
            if not entries:
                object.__setattr__(
                    self,
                    field_name,
                    (None,) * self.operand_count,
                )
            elif len(entries) != self.operand_count:
                raise ValueError(
                    f"Backend invocation {field_name} must match operand_count"
                )
        if not self.result_prime_ids:
            object.__setattr__(
                self,
                "result_prime_ids",
                (None,) * self.result_count,
            )
        elif len(self.result_prime_ids) != self.result_count:
            raise ValueError(
                "Backend invocation result_prime_ids must match result_count"
            )


@runtime_checkable
class OperationImplementation(Protocol):
    """Lower one or more registered operations to an exec schedule.

    ``lower`` runs once per operation and operand layout. It receives the Tensor operands as placeholders with static layouts and expresses the operation with PyTorch and native operator calls on them; ``builder`` records those calls and supplies kernel launches, Python calls and mutable resource state. Placeholder data is unavailable while lowering, so each decision depends only on the invocation, the layouts and the bound resources. With ``invocation.in_place``, the first operand is the result's storage.

    An implementation may define ``requires_request = True``. Such an implementation is selected only when an operation names it or a fusion region requests it; default resolution of an unannotated operation skips it.
    """

    @property
    def name(self) -> str: ...

    @property
    def operations(self) -> tuple[str, ...]: ...

    @property
    def supports_in_place(self) -> bool: ...

    def resource_requirements(
        self, invocation: OperationInvocation
    ) -> tuple[ResourceRequirement, ...]: ...

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]: ...


RegionCallable = Callable[[tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]]


class FusionImplementation(OperationImplementation, Protocol):
    """Implement ``fhelium_rns.fused`` regions with generated code.

    ``match_fusion`` inspects a complete region description; ``prepare_region`` returns the implementation that lowers the ``fhelium_rns.fused`` call of that region. ``device_types`` names the Torch device types of the region Tensors that its generated code reads.
    """

    @property
    def device_types(self) -> tuple[str, ...]: ...

    def match_fusion(self, region: FusedRegion) -> int | None:
        """Return the region's computational-operation count, or None when the region is unsupported.

        Zero denotes a region of data movement only.
        """
        ...

    def prepare_region(
        self, region: FusedRegion
    ) -> OperationImplementation: ...


class ImplementationRegistry[ImplementationT: OperationImplementation]:
    """Store implementations by supported operation name and stable implementation name.

    Backend assembly supplies the implementation objects and their declarations. Resolution selects among those registered candidates.
    """

    def __init__(
        self,
        implementations: Sequence[ImplementationT] = (),
        *,
        category: str,
    ) -> None:
        if not isinstance(category, str) or not category:
            raise ValueError(
                "Implementation registry category must be non-empty"
            )
        entries: dict[tuple[str, str], ImplementationT] = {}
        available: dict[str, list[str]] = {}
        operations: list[str] = []
        seen_operations: set[str] = set()
        for implementation in implementations:
            name = implementation.name
            supported = implementation.operations
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"{category} implementation name must be non-empty"
                )
            if not isinstance(supported, tuple) or not supported:
                raise ValueError(
                    f"{category} implementation must declare operation names"
                )
            if any(not isinstance(operation, str) for operation in supported):
                raise TypeError(
                    f"{category} operations must be operation names"
                )
            for operation in supported:
                identity = (operation, name)
                if identity in entries:
                    raise ValueError(
                        f"{category} implementation is registered twice: "
                        f"{operation}/{name}"
                    )
                entries[identity] = implementation
                available.setdefault(operation, []).append(name)
                if operation not in seen_operations:
                    seen_operations.add(operation)
                    operations.append(operation)
        self._category = category
        self._implementations = tuple(implementations)
        self._entries = MappingProxyType(entries)
        self._available = MappingProxyType(
            {identity: tuple(names) for identity, names in available.items()}
        )
        self._operations = tuple(operations)

    @property
    def operations(self) -> tuple[str, ...]:
        """Return operation classes in first declaration order."""

        return self._operations

    @property
    def implementations(self) -> tuple[ImplementationT, ...]:
        """Return implementation contributions in construction order."""

        return self._implementations

    def available(self, operation: str) -> tuple[str, ...]:
        """Return implementation names in declaration order."""

        return self._available.get(operation, ())

    def supports(
        self,
        operation: str,
        *,
        name: str | None = None,
    ) -> bool:
        """Return whether at least one matching implementation is registered."""

        if name is None:
            return bool(self.available(operation))
        return (operation, name) in self._entries

    def resolve(
        self,
        operation: str,
        *,
        requested: str | None,
    ) -> ImplementationT:
        """Resolve one named implementation, refusing ambiguous defaults.

        An unrequested operation resolves to its only implementation that does not set ``requires_request``. An implementation with ``requires_request = True`` is selected only when the operation names it or a fusion region requests it.
        """

        choices = self.available(operation)
        selected = requested
        if selected is None:
            choices = tuple(
                name
                for name in choices
                if not getattr(
                    self._entries[(operation, name)],
                    "requires_request",
                    False,
                )
            )
            if len(choices) != 1:
                raise ValueError(
                    f"{self._category} operation {operation!r} has "
                    f"{len(choices)} available implementations; "
                    f"selection is required: {choices}"
                )
            selected = choices[0]
        try:
            return self._entries[(operation, selected)]
        except KeyError:
            raise KeyError(
                f"{self._category} operation {operation!r} has no "
                f"implementation {selected!r}; available={choices}"
            ) from None


class OperationImplementationRegistry:
    """Resolve implementations by operation name and implementation name.

    ``catalog`` maps every operation name an implementation declares to its :class:`OperationInfo`; it defaults to the first-party operations, and an extension that adds operations supplies a catalog that includes them.
    """

    def __init__(
        self,
        implementations: Sequence[OperationImplementation] = (),
        *,
        catalog: Mapping[str, OperationInfo] = OPERATIONS,
    ) -> None:
        for implementation in implementations:
            if not isinstance(implementation, OperationImplementation):
                raise TypeError(
                    "Operation implementation does not satisfy its protocol"
                )
            for operation in implementation.operations:
                if operation not in catalog:
                    raise KeyError(
                        f"Implementation {implementation.name!r} declares operation {operation!r}, which the catalog does not define"
                    )
        self._implementations = ImplementationRegistry(
            tuple(implementations), category="Operation"
        )
        self._catalog = catalog

    @property
    def operations(self) -> tuple[str, ...]:
        """Return operation names in first declaration order."""

        return self._implementations.operations

    @property
    def catalog(self) -> Mapping[str, OperationInfo]:
        return self._catalog

    @property
    def implementations(self) -> tuple[OperationImplementation, ...]:
        """Return implementation contributions in construction order."""

        return self._implementations.implementations

    def with_implementations(
        self,
        implementations: Sequence[OperationImplementation],
        *,
        catalog: Mapping[str, OperationInfo] | None = None,
    ) -> OperationImplementationRegistry:
        """Return this registry extended by caller-supplied contributions and, optionally, operations."""

        return OperationImplementationRegistry(
            (*self.implementations, *implementations),
            catalog=self._catalog
            if catalog is None
            else {**self._catalog, **catalog},
        )

    def available(self, operation: str) -> tuple[str, ...]:
        return self._implementations.available(operation)

    def supports(
        self, operation: str, *, implementation: str | None = None
    ) -> bool:
        return self._implementations.supports(operation, name=implementation)

    def resolve(
        self,
        operation: str,
        *,
        requested: str | None,
        in_place: bool = False,
    ) -> OperationImplementation:
        implementation = self._implementations.resolve(
            operation, requested=requested
        )
        if in_place and not implementation.supports_in_place:
            raise ValueError(
                f"Implementation {implementation.name!r} does not support "
                "in-place execution"
            )
        return implementation

    def effect(self, operation: str) -> OperationEffect:
        """Return the catalog effect of operation ``operation``."""

        return self._catalog[operation].effect


__all__ = [
    "FusionImplementation",
    "ImplementationRegistry",
    "OperationImplementation",
    "OperationImplementationRegistry",
    "OperationInvocation",
    "RegionCallable",
]

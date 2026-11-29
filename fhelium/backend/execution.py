"""Backend operation implementations and the live workspace they resolve resources from."""

from __future__ import annotations

from dataclasses import dataclass

from .implementation import OperationImplementationRegistry
from .resources import ResourceBindings, ResourceMaterializer
from .workspace import BackendWorkspace


def _default_operation_registry() -> OperationImplementationRegistry:
    from .assembly import create_builtin_operation_registry

    return create_builtin_operation_registry(ntt_backend_name=None)


@dataclass(frozen=True, init=False)
class OperationBackend:
    """Own operation implementations and one live Backend workspace."""

    registry: OperationImplementationRegistry
    workspace: BackendWorkspace

    def __init__(
        self,
        registry: OperationImplementationRegistry | None = None,
        workspace: BackendWorkspace | None = None,
        *,
        named_resources: ResourceBindings | None = None,
        materializer: ResourceMaterializer | None = None,
    ) -> None:
        base = BackendWorkspace() if workspace is None else workspace
        selected_workspace = BackendWorkspace(
            named_resources=(
                base.named_resources
                if named_resources is None
                else named_resources
            ),
            materializer=(
                base.materializer if materializer is None else materializer
            ),
        )
        object.__setattr__(
            self,
            "registry",
            _default_operation_registry() if registry is None else registry,
        )
        object.__setattr__(self, "workspace", selected_workspace)

    @property
    def named_resources(self) -> ResourceBindings:
        """Return named low-level resources configured before linking."""

        return self.workspace.named_resources

    def with_named_resources(
        self,
        resources: ResourceBindings,
        *,
        override: bool = True,
    ) -> OperationBackend:
        """Return this implementation set with an extended resource table."""

        return OperationBackend(
            self.registry,
            self.workspace.with_named_resources(
                resources,
                override=override,
            ),
        )

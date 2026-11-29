"""Stack and select batch items of CKKS value payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch

from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.lowering import ExecBuilder
from fhelium.backend.resources import BoundResource, ResourceRequirement


@dataclass(frozen=True)
class BatchImplementation:
    """Stack payloads on a new storage axis, or select one item of a storage axis.

    ``fhelium_ckks.stack_batch`` stacks its operands on storage axis ``dim``; ``fhelium_ckks.select_batch`` returns the view of item ``index`` of storage axis ``dim``. A ciphertext payload ``[component, *batch, row, coefficient]`` has its first batch axis at storage axis 1, a plaintext payload at storage axis 0.
    """

    name: str = "torch-batch"
    operations: tuple[str, ...] = (
        "fhelium_ckks.stack_batch",
        "fhelium_ckks.select_batch",
    )
    supports_in_place: bool = False

    def resource_requirements(
        self, invocation: OperationInvocation
    ) -> tuple[ResourceRequirement, ...]:
        return ()

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        dim = cast(int, invocation.attributes["dim"])
        if invocation.operation == "fhelium_ckks.stack_batch":
            return (torch.stack(values, dim=dim),)
        return (
            values[0].select(dim, cast(int, invocation.attributes["index"])),
        )


__all__ = ["BatchImplementation"]

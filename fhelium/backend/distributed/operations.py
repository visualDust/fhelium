"""Rank-local implementations of distributed IR operations as process-group collectives of the schedule.

Rank and group size are read from the bound process group when the schedule runs. A ciphertext sum reduce-scatters the residue payloads with integer addition, reduces each rank's row block modulo its primes and all-gathers the blocks; every rank holds the same bits because the integer sum does not depend on the summation order. A sum without a root over at most two ranks, and an int64 sum whose integer total could exceed the payload range, instead gather every rank's payload with ``all_gather`` and fold the gathered payloads in group rank order with modular addition.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import torch

from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.resources import BoundResource, ResourceRequirement

from .resources import ProcessGroupExecutionResource
from fhelium.backend.lowering import ExecBuilder

TensorCombine = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""Combine two rank-local Tensor payloads into a functional result."""


def _bound_group(
    resources: tuple[BoundResource, ...],
) -> tuple[BoundResource, ProcessGroupExecutionResource]:
    if not resources:
        raise ValueError(
            "Distributed operation requires a process-group resource"
        )
    return resources[0], cast(ProcessGroupExecutionResource, resources[0].value)


def _fold(
    builder: ExecBuilder,
    value: torch.Tensor,
    resources: tuple[BoundResource, ...],
    combine: TensorCombine,
) -> torch.Tensor:
    """All-gather equal-layout payloads and fold them in group rank order."""
    bound, group = _bound_group(resources)
    local = value.contiguous()
    gathered = builder.alloc(
        (group.size, *local.shape), dtype=local.dtype, device=local.device
    )
    builder.collective("all_gather", bound, (local,), (gathered,))
    result = gathered[0]
    for rank in range(1, group.size):
        result = combine(result, gathered[rank])
    return result


class _OperandResourceImplementation:
    """Declare that the process group arrives as an IR resource operand."""

    def resource_requirements(
        self, invocation: OperationInvocation
    ) -> tuple[ResourceRequirement, ...]:
        del invocation
        return ()


@dataclass(frozen=True)
class TorchProcessGroupQueryImplementation(_OperandResourceImplementation):
    """Read group rank and size from the bound process group when the schedule runs."""

    name: str = "torch-process-group-query"
    supports_in_place: bool = False
    operations: tuple[str, ...] = (
        "fhelium_dist.rank",
        "fhelium_dist.group_size",
    )

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del inputs
        bound, group = _bound_group(resources)
        kind = "rank" if invocation.operation == "fhelium_dist.rank" else "size"
        # The result is a host integer read from the group when the schedule
        # runs; the lowering returns it as a 0-dim int64 CPU Tensor, or uses
        # the current value when it drives structured control flow.
        value = builder.group_query(
            kind, bound, group.rank if kind == "rank" else group.size
        )
        return (cast(torch.Tensor, value),)


@dataclass(frozen=True)
class TorchBroadcastImplementation(_OperandResourceImplementation):
    """Broadcast one equal-layout Tensor from a group rank into a new buffer."""

    name: str = "torch-broadcast"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_dist.broadcast",)

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        bound, group = _bound_group(resources)
        root = cast(int, invocation.attributes["root"])
        if not 0 <= root < group.size:
            raise IndexError(f"group rank {root} is outside [0, {group.size})")
        if inputs:
            local = inputs[0].contiguous()
            output = builder.alloc(
                local.shape, dtype=local.dtype, device=local.device
            )
        else:
            output = builder.alloc(
                cast(tuple[int, ...], invocation.attributes["shape"]),
                dtype=cast(torch.dtype, invocation.attributes["dtype"]),
                device=cast(torch.device, invocation.attributes["device"]),
            )
            local = output
        builder.collective("broadcast", bound, (local,), (output,), (root,))
        return (output,)


@dataclass(frozen=True)
class TorchAllGatherImplementation(_OperandResourceImplementation):
    """Gather independent payloads and return views in process-group rank order."""

    name: str = "torch-all-gather"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_dist.all_gather",)

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        bound, group = _bound_group(resources)
        local = inputs[0].contiguous()
        output = builder.alloc(
            (group.size, *local.shape), dtype=local.dtype, device=local.device
        )
        builder.collective("all_gather", bound, (local,), (output,))
        return tuple(output.unbind(0))


@dataclass(frozen=True)
class TorchGatherImplementation(_OperandResourceImplementation):
    """Gather payloads to the root and return its group-rank-ordered views."""

    name: str = "torch-gather"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_dist.gather",)

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        bound, group = _bound_group(resources)
        root = cast(int, invocation.attributes["root"])
        local = inputs[0].contiguous()
        receives = group.rank == root
        output = builder.alloc(
            (group.size if receives else 0, *local.shape),
            dtype=local.dtype,
            device=local.device,
        )
        builder.collective("gather", bound, (local,), (output,), (root,))
        return tuple(output.unbind(0)) if receives else ()


def _modular_reduction(
    builder: ExecBuilder,
    value: torch.Tensor,
    resources: tuple[BoundResource, ...],
    moduli: tuple[int, ...],
    root: int | None,
) -> torch.Tensor:
    """Sum residue payloads across the group modulo the moduli of their rows.

    ``value`` has shape ``[..., L, N]`` with row ``l`` modulo ``moduli[l]``. Every rank receives the sum, or with ``root`` only that group rank does and the other ranks receive zeros.
    """
    bound, group = _bound_group(resources)
    size = group.size
    local = value.contiguous()
    shape = local.shape
    coefficients, limbs = shape[-1], len(moduli)
    rows = local.numel() // coefficients
    owned = -(-rows // size)
    padded = owned * size
    largest = max(moduli)
    narrow = local.dtype == torch.int32
    # Signed SUM wraps in two's complement, so the summed bits read as
    # unsigned are exact while P * r_max <= B, with r_max = 2q - 1 for lazy
    # residues or q - 1 after normalization, and B = 2^32 - 1 for int32
    # payloads (read through a 32-bit mask) or 2^63 - 1 for int64 payloads.
    # P, q and the dtype are static: int32 beyond the reduced bound is widened
    # to int64, int64 beyond it is all-gathered and folded modulo q.
    bound_sum = (1 << 32) - 1 if narrow else (1 << 63) - 1
    widen = size * (largest - 1) > bound_sum
    normalize = not widen and size * (2 * largest - 1) > bound_sum
    if widen and not narrow:
        return _fold(
            builder,
            local,
            resources,
            lambda lhs, rhs: _modular_add(lhs, rhs, moduli),
        )
    row_moduli = torch.tensor(
        [moduli[row % limbs] for row in range(padded)],
        dtype=torch.int64,
        device=local.device,
    )
    flat = local.view(rows, coefficients)
    dtype = torch.int64 if widen else local.dtype
    if normalize or widen or padded != rows:
        source = builder.alloc(
            (padded, coefficients),
            dtype=dtype,
            device=local.device,
            zero=padded != rows,
        )
        if normalize:
            modulus = row_moduli[:rows].view(rows, 1).to(local.dtype)
            flat = torch.where(flat >= modulus, flat - modulus, flat)
        builder.copy(source[:rows], flat.to(dtype) if widen else flat)
    else:
        source = flat
    chunk = builder.alloc(
        (owned, coefficients), dtype=dtype, device=local.device
    )
    builder.collective("reduce_scatter", bound, (source,), (chunk,))
    with builder.host_arguments():
        rank = torch.ops.aten.full.default(
            [1],
            builder.group_query("rank", bound, group.rank),
            dtype=torch.int64,
            device=local.device,
        )
    modulus = torch.index_select(row_moduli.view(size, owned), 0, rank).view(
        owned, 1
    )
    summed = chunk.to(torch.int64)
    if narrow and not widen:
        summed = torch.bitwise_and(summed, (1 << 32) - 1)
    reduced = torch.remainder(summed, modulus).to(local.dtype)
    gathered = builder.alloc(
        (padded, coefficients),
        dtype=local.dtype,
        device=local.device,
        zero=root is not None,
    )
    if root is None:
        builder.collective("all_gather", bound, (reduced,), (gathered,))
    else:
        builder.collective("gather", bound, (reduced,), (gathered,), (root,))
    return gathered[:rows].view(shape)


def _modular_add(
    lhs: torch.Tensor, rhs: torch.Tensor, moduli: tuple[int, ...]
) -> torch.Tensor:
    """Add int64 residue payloads of lazy range and reduce each row modulo its prime."""
    modulus = torch.tensor(moduli, dtype=lhs.dtype, device=lhs.device).view(
        len(moduli), 1
    )
    return torch.remainder(lhs + rhs, modulus)


@dataclass(frozen=True)
class TorchCiphertextAllReduceImplementation(_OperandResourceImplementation):
    """Sum ciphertext payloads modulo their primes.

    Over more than two ranks, or with ``root``, each rank receives the integer sum of its row block of every rank's payload, reduces it modulo the rows' primes and all-gathers the reduced blocks; with ``root``, the blocks are gathered on that group rank only. Over two ranks without ``root``, the ranks all-gather their payloads and add them modulo the primes, which moves the same bytes with one collective. The ``moduli`` attribute holds the prime of each payload row.
    """

    name: str = "torch-ciphertext-all-reduce"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_dist.all_reduce_add_ciphertext",)

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        moduli = tuple(cast(Sequence[int], invocation.attributes["moduli"]))
        root = invocation.attributes.get("root")
        if root is None and _bound_group(resources)[1].size <= 2:
            return (
                _fold(
                    builder,
                    inputs[0],
                    resources,
                    lambda lhs, rhs: _modular_add(
                        lhs.to(torch.int64), rhs.to(torch.int64), moduli
                    ).to(lhs.dtype),
                ),
            )
        return (
            _modular_reduction(
                builder,
                inputs[0],
                resources,
                moduli,
                None if root is None else int(cast(int, root)),
            ),
        )


def distributed_operation_contributions() -> tuple[
    TorchProcessGroupQueryImplementation
    | TorchBroadcastImplementation
    | TorchAllGatherImplementation
    | TorchGatherImplementation
    | TorchCiphertextAllReduceImplementation,
    ...,
]:
    """Return the distributed implementations of the default registry."""
    return (
        TorchProcessGroupQueryImplementation(),
        TorchBroadcastImplementation(),
        TorchAllGatherImplementation(),
        TorchGatherImplementation(),
        TorchCiphertextAllReduceImplementation(),
    )


__all__ = [
    "TorchBroadcastImplementation",
    "TorchAllGatherImplementation",
    "TorchGatherImplementation",
    "TorchCiphertextAllReduceImplementation",
    "TorchProcessGroupQueryImplementation",
    "TensorCombine",
    "distributed_operation_contributions",
]

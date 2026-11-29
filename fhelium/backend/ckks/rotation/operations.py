"""Independent, hoisted, and weighted CKKS rotation implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.resources import BoundResource, ResourceRequirement
from fhelium.backend._native_operands import (
    galois_operands,
    named_tables,
    rotation_sum_rescale,
    seeded_key_operands,
)
from fhelium.native.wrapper import ckks_ops

from fhelium.backend.lowering import ExecBuilder


@dataclass(frozen=True)
class NativeRotateImplementation:
    """Rotate CT2 through one automorphism and streaming hybrid key switch."""

    supports_in_place: bool = False
    name: str = "native-rotate-streaming"
    operations: tuple[str, ...] = ("fhelium_ckks.rotate",)

    def resource_requirements(
        self, invocation: OperationInvocation
    ) -> tuple[ResourceRequirement, ...]:
        return ()

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del resources
        attributes = invocation.attributes
        options, end = seeded_key_operands(attributes, inputs, 2, 1)
        galois, _ = galois_operands(inputs, end, 1)
        return (
            ckks_ops.rotate(
                inputs[0],
                inputs[1],
                galois,
                named_tables(
                    "key_switch", attributes["parameter_names"], inputs[end:]
                ),
                **options,
            ),
        )


@dataclass(frozen=True)
class NativeRotationSumImplementation:
    """Stream all rotation key products and execute one quotient tail."""

    name: str = "native-rotation-sum-aggregate"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_ckks.rotation_sum",)

    def resource_requirements(self, invocation):
        return ()

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del resources
        attributes = invocation.attributes
        count = int(attributes["source_count"])
        steps = [int(step) for step in attributes["rotation_steps"]]
        key_count = sum(step != 0 for step in steps)
        options, end = seeded_key_operands(
            attributes, inputs, count + key_count, key_count
        )
        galois, _ = galois_operands(inputs, end, len(steps))
        return (
            ckks_ops.rotation_sum(
                list(inputs[:count]),
                list(inputs[count : count + key_count]),
                steps,
                galois,
                named_tables(
                    "key_switch", attributes["parameter_names"], inputs[end:]
                ),
                **options,
                **rotation_sum_rescale(attributes),
            ),
        )


@dataclass(frozen=True)
class NativeHoistedRotateManyImplementation:
    """Execute one scheduled rotation group without changing its membership."""

    supports_in_place: bool = False
    name: str = "native-rotate-many-hoisted"
    operations: tuple[str, ...] = ("fhelium_ckks.rotate_many",)

    def resource_requirements(
        self, invocation: OperationInvocation
    ) -> tuple[ResourceRequirement, ...]:
        return ()

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del resources
        attributes = invocation.attributes
        count = invocation.result_count
        options, end = seeded_key_operands(attributes, inputs, 1 + count, count)
        galois, _ = galois_operands(inputs, end, count)
        return tuple(
            ckks_ops.rotate_many(
                inputs[0],
                list(inputs[1 : 1 + count]),
                galois,
                named_tables(
                    "key_switch", attributes["parameter_names"], inputs[end:]
                ),
                **options,
            )
        )


@dataclass(frozen=True)
class NativeGroupedRotationWeightedSumImplementation:
    """Execute one supplied direct-rotation/plaintext group matrix."""

    supports_in_place: bool = False
    name: str = "native-grouped-rotation-weighted-sum"
    operations: tuple[str, ...] = (
        "fhelium_ckks.grouped_rotation_weighted_sum",
    )

    def resource_requirements(
        self, invocation: OperationInvocation
    ) -> tuple[ResourceRequirement, ...]:
        return ()

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del resources
        attributes = invocation.attributes
        steps = [int(step) for step in attributes["baby_steps"]]
        term_count = int(cast(int, attributes["term_count"]))
        group_count = int(cast(int, attributes["group_count"]))
        key_count = sum(step != 0 for step in steps)
        end = 1 + key_count + term_count * group_count
        options, tables = seeded_key_operands(
            attributes, inputs, end, key_count
        )
        galois, _ = galois_operands(inputs, tables, len(steps))
        return (
            ckks_ops.grouped_rotation_weighted_sum(
                inputs[0],
                list(inputs[1 : 1 + key_count]),
                steps,
                galois,
                list(inputs[1 + key_count : end]),
                group_count,
                named_tables(
                    "key_switch", attributes["parameter_names"], inputs[tables:]
                ),
                **options,
            ),
        )

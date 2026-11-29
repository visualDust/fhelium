"""Hybrid RNS key switching for CKKS ciphertext components."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.resources import BoundResource, ResourceRequirement
from fhelium.backend._native_operands import (
    galois_operands,
    named_tables,
    seeded_key_operands,
)
from fhelium.native.tables import table_slots
from fhelium.native.wrapper import ckks_ops

from fhelium.backend.lowering import ExecBuilder


@dataclass(frozen=True)
class NativeKeySwitchImplementation:
    r"""Switch CT2 secret relations with one streaming QP accumulator.

    For input phase $c_0+c_1s_{src}$, the key produces corrections
    $(d_0,d_1)$ under $s_{dst}$ and the result is $(c_0+d_0,d_1)$.
    Conjugation first applies $X\mapsto X^{-1}$ to both components.
    Inputs and outputs use coefficient-domain standard Q residues.
    """

    supports_in_place: bool = False
    name: str = "native-key-switch-streaming"
    operations: tuple[str, ...] = (
        "fhelium_ckks.switch_key",
        "fhelium_ckks.conjugate",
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
        options, end = seeded_key_operands(attributes, inputs, 2, 1)
        return (
            ckks_ops.key_switch(
                inputs[0],
                inputs[1],
                named_tables(
                    "key_switch", attributes["parameter_names"], inputs[end:]
                ),
                galois_operands(inputs, end, 1)[0]
                if invocation.operation == "fhelium_ckks.conjugate"
                else [],
                **options,
            ),
        )


@dataclass(frozen=True)
class NativeRelinearizeImplementation:
    """Relinearize CT3 through one streaming hybrid key-switch schedule."""

    supports_in_place: bool = False
    name: str = "native-relinearize-streaming"
    operations: tuple[str, ...] = ("fhelium_ckks.relinearize",)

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
        rescale = bool(attributes.get("rescale", False))
        options, end = seeded_key_operands(attributes, inputs, 2, 1)
        names = list(attributes["parameter_names"])
        tensors = dict(zip(names, inputs[len(inputs) - len(names) :]))
        drop_count = attributes.get("joint_drop_count")
        if rescale and drop_count is None:
            drop_count = tensors["joint_drop_positions"].numel()
        return (
            ckks_ops.relinearize(
                inputs[0],
                inputs[1],
                table_slots("key_switch", tensors),
                **options,
                rescale=rescale,
                q_count=int(attributes.get("q_count", 0)),
                joint_drop_count=int(drop_count or 0),
                joint_drop_is_prefix=bool(
                    attributes.get("joint_drop_is_prefix", False)
                ),
            ),
        )

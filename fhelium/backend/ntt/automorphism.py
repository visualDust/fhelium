"""Galois permutations of bit-reversed NTT evaluations."""

from __future__ import annotations
from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.resources import BoundResource, ResourceRequirement
import torch

from fhelium.backend.lowering import ExecBuilder


class NativeNttAutomorphismImplementation:
    """Execute the supplied NTT index gather without modifying its operands."""

    name = "native-ntt-automorphism"
    supports_in_place = False
    operations: tuple[str, ...] = ("fhelium_ntt.automorphism",)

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
        from fhelium.native.wrapper import ckks_ops

        value, indices = values
        return (ckks_ops.apply_ntt_galois_automorphism(value, indices),)

"""Whole ciphertext convolution and compressed-plaintext arithmetic."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.resources import BoundResource, ResourceRequirement
from fhelium.native.wrapper import ckks_ops
from fhelium.backend.lowering import ExecBuilder


@dataclass(frozen=True)
class NativeCiphertextMultiplyImplementation:
    """Execute whole two-component CKKS convolution in one native call."""

    supports_in_place: bool = False
    name: str = "native-ct2-convolution"
    operations: tuple[str, ...] = ("fhelium_ckks.multiply",)

    def resource_requirements(
        self, invocation: OperationInvocation
    ) -> tuple[ResourceRequirement, ...]:
        del invocation
        return ()

    def lower(
        self,
        invocation: OperationInvocation,
        inputs: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del invocation, resources
        lhs, rhs, parameters = inputs
        return (
            ckks_ops.multiply_two_component_ntt_montgomery(
                lhs,
                rhs,
                parameters,
            ),
        )


@dataclass(frozen=True)
class NativeCompressedPlaintextImplementation:
    """Evaluate compact plaintext layouts without expanding plaintext storage.

    Coefficient addition consumes pR. NTT addition first represents the compact
    plaintext as pR², then reuses the coefficient primitive's REDC to compute
    cR+pR. Sparse multiplication fills implicit positions using a one-value
    cyclic row and replaces the strided explicit positions with their products.
    """

    supports_in_place = True
    name = "native-compressed-plaintext"
    operations: tuple[str, ...] = (
        "fhelium_rns.add_compressed_plaintext",
        "fhelium_rns.multiply_compressed_plaintext",
    )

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
        parameters = inputs[-1]
        ciphertext, compressed = inputs[:2]
        layout = str(invocation.attributes["compression_layout"])
        implicit = inputs[2] if layout == "strided_sparse" else None
        if invocation.operation == "fhelium_rns.add_compressed_plaintext":
            domain = str(
                invocation.attributes.get("polynomial_domain", "coefficient")
            )
            add = (
                ckks_ops.add_compressed_plaintext_
                if invocation.in_place
                else ckks_ops.add_compressed_plaintext
            )
            return (
                add(
                    ciphertext, compressed, implicit, parameters, layout, domain
                ),
            )
        multiply = (
            ckks_ops.multiply_compressed_plaintext_
            if invocation.in_place
            else ckks_ops.multiply_compressed_plaintext
        )
        return (multiply(ciphertext, compressed, implicit, parameters, layout),)

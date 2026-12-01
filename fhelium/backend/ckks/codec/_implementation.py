"""Registered CKKS codec implementations over numerical Tensor operands."""

from __future__ import annotations

from typing import cast

import torch

from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.resources import BoundResource, ResourceRequirement
from fhelium.native.wrapper import ckks_ops, rns_ops
from fhelium.backend.lowering import ExecBuilder


class NativeEncodeImplementation:
    """Encode slots into stochastically rounded integer coefficients.

    The libfhelium ``encode`` operation pads the message to the slot count,
    applies the inverse slot embedding, and rounds the scaled coefficients
    with the rounding state, which then advances. The result is an
    integer-valued float64 Tensor. Scaled coefficients must have magnitude
    below the ``coefficient_bound`` attribute, $Q_d/2$ for the Q primes of
    the plaintext depth.
    """

    name = "native-ckks-encode"
    operations: tuple[str, ...] = ("fhelium_ckks.encode",)
    supports_in_place = False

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
        message, pre, twister, rounding_state = inputs
        coefficients = ckks_ops.encode(
            message,
            pre,
            twister,
            rounding_state,
            float(cast(float, invocation.attributes["scale"])),
            float(cast(float, invocation.attributes["coefficient_bound"])),
        )
        return (coefficients,)


class NativeDecodeImplementation:
    """Decode coefficients on the operation input device."""

    name = "native-ckks-decode"
    operations: tuple[str, ...] = ("fhelium_ckks.decode",)
    supports_in_place = False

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
        return (
            ckks_ops.decode(
                inputs[0],
                inputs[1],
                inputs[2],
                float(cast(float, invocation.attributes["scale"])),
                bool(invocation.attributes["is_real"]),
            ),
        )


class NativeIntegerCoefficientsToRnsImplementation:
    """Reduce integer coefficients using the supplied twice-modulus rows."""

    name = "native-ckks-integer-coefficients-to-rns"
    operations: tuple[str, ...] = ("fhelium_ckks.integer_coefficients_to_rns",)
    supports_in_place = False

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
        return (rns_ops.lift_integer_coefficients(inputs[0], inputs[1]),)


__all__ = [
    "NativeDecodeImplementation",
    "NativeEncodeImplementation",
    "NativeIntegerCoefficientsToRnsImplementation",
]

"""Centered CKKS basis raising and low-basis key encapsulation."""

from __future__ import annotations

from dataclasses import dataclass

from fhelium.backend._native_operands import key_switch_options, named_tables
from fhelium.native.wrapper import ckks_ops, rns_ops
import torch

from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.lowering import ExecBuilder
from fhelium.backend.resources import BoundResource


@dataclass(frozen=True)
class NativeModulusRaiseImplementation:
    """Execute centered or encapsulated basis raising from bound Tensor operands."""

    name: str = "native-modulus-raise"
    supports_in_place: bool = False
    operations: tuple[str, ...] = (
        "fhelium_ckks.modulus_raise",
        "fhelium_ckks.encapsulated_modulus_raise",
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
        attributes = invocation.attributes
        if invocation.operation != "fhelium_ckks.encapsulated_modulus_raise":
            return (
                rns_ops.centered_basis_extend(
                    inputs[0],
                    named_tables(
                        "basis_extension",
                        attributes["parameter_names"],
                        inputs[1:],
                    ),
                ),
            )
        low = key_switch_options(attributes, prefix="low_")
        low["key_rounds"] = int(attributes.get("key_rounds", 0))
        end = 3
        if low["key_rounds"]:
            # Seeded low and return keys supply their seeds after the keys.
            low["key_seeds"] = list(inputs[3:5])
            end = 5
        low["moddown_rounding"] = str(
            attributes.get("moddown_rounding", "nearest")
        )
        return (
            ckks_ops.encapsulated_modulus_raise(
                inputs[0],
                inputs[1],
                inputs[2],
                named_tables(
                    "encapsulation", attributes["parameter_names"], inputs[end:]
                ),
                **low,
                return_drop_count=int(attributes["return_drop_count"]),
                target_row_start=int(attributes["target_row_start"]),
                q_count=int(attributes["target_row_start"])
                + int(attributes["target_row_count"]),
            ),
        )

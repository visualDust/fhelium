r"""Coefficient indexing and RNS execution of polynomial automorphisms."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.resources import BoundResource, ResourceRequirement
from fhelium.native.tables import galois_tables
from fhelium.native.wrapper import ckks_ops

from fhelium.backend.lowering import ExecBuilder


def apply_coefficient_galois_automorphism(
    residues: torch.Tensor,
    galois_element: int,
    moduli: torch.Tensor,
) -> torch.Tensor:
    r"""Return non-aliasing coefficient residues for $\sigma_g$.

    ``residues`` has integral ``[*batch, limb, coefficient]`` layout on one
    device in either standard or Montgomery representation. The gather and
    sign change preserve that representation and prime-row order.
    ``moduli`` is a same-dtype/device vector containing the modulus for
    each limb; reducing against it maps signed gather results into
    $[0,q_i)$ representatives before any NTT or key-switch consumer. The
    output has identical shape, dtype, and device, owns independent storage,
    and neither input is mutated.
    """

    if (
        moduli.ndim != 1
        or moduli.numel() != residues.size(-2)
        or moduli.dtype != residues.dtype
        or moduli.device != residues.device
    ):
        raise ValueError(
            "moduli must be a same-dtype/device vector aligned with the "
            "residue limb axis"
        )
    _, source_indices, source_sign = galois_tables(
        residues.size(-1), galois_element, residues.device
    )
    transformed = (
        residues.index_select(-1, source_indices.to(torch.long)) * source_sign
    )
    return transformed.remainder(
        moduli.view(*([1] * (residues.ndim - 2)), moduli.numel(), 1)
    )


@dataclass(frozen=True)
class NativeCoefficientAutomorphismImplementation:
    """Apply one coefficient-domain Galois automorphism through the native op."""

    name: str = "native-coefficient-automorphism"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_rns.coefficient_automorphism",)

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
        del invocation, resources
        source, parameters, source_indices, source_sign = values
        return (
            ckks_ops.apply_coefficient_galois_automorphism(
                source,
                source_indices,
                source_sign,
                parameters[0],
            ),
        )

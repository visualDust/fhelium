"""Numerical reconstruction tables consumed by CKKS decryption."""

from __future__ import annotations
from dataclasses import dataclass, field
import torch
from fhelium.backend.rns.context import RnsContext
from fhelium.native.wrapper import ckks_ops


@dataclass(frozen=True)
class DecryptReconstructionTables:
    """Hold device tables for centered reconstruction of the complete active Q basis."""

    context: RnsContext
    _tables: dict[tuple[int, ...], tuple[torch.Tensor, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def device(self) -> torch.device:
        return self.context.device

    def tensor_operands(
        self, basis: tuple[int, ...]
    ) -> tuple[torch.Tensor, ...]:
        """Return the Q parameters and mixed-radix reconstruction tables of the Q basis ``basis``."""
        tables = self._tables.get(basis)
        if tables is None:
            context = self.context
            _, (_, normalizers, propagation, half_digits) = (
                ckks_ops.reconstruction_table_set(
                    context.rns_parameter_tensor,
                    list(context.parameters.primes),
                    context.parameters.ring.logN,
                    list(basis),
                )
            )
            tables = self._tables[basis] = (
                context.rns_parameters_for_prime_ids(basis),
                normalizers,
                propagation,
                half_digits,
            )
        return tables

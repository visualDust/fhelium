r"""Rational scaling of RNS integers with a change of basis.

For residues of an integer $x$ over a source basis $A$ with product $Q_A$, :class:`ScaledBasisConversion` returns the residues of $\lfloor Kx/D\rceil$ over a target basis $B$, where $D$ is the product of conversion primes $C$ disjoint from $B$ and $K=\lfloor rD\rceil$ approximates a rational ratio $r$. The quotient is the same for every integer congruent to $Kx$ modulo the product of $W=B\cup C$, because that product divided by $D$ is a multiple of every target prime; only the residues of $x$ on $W$ are needed. The computation composes three existing operations: the centered basis extension of $x\in(-Q_A/2,Q_A/2]$ from $A$ to $W=B\cup C$, multiplication of every row by $K\bmod w$, and the nearest-rounding rational rescale from $W$ to $B$, which divides by $D$.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import math

import torch

from fhelium.native.tables import table_slots
from fhelium.native.wrapper import rns_ops

from .context import RnsContext
from .tables import centered_basis_extension_tables, rescale_tables


_GUARD_BITS = 64
"""Bits by which the conversion product $D$ exceeds the magnitude bound when the catalog allows it."""


def conversion_prime_ids(
    moduli: Sequence[int],
    target_prime_ids: Sequence[int],
    magnitude_bits: int,
) -> tuple[int, ...]:
    r"""Select conversion primes $C$ outside the target basis for inputs $|x|<2^m$, $m=$ ``magnitude_bits``.

    Catalog primes outside the target basis are taken in catalog order until $D=\prod_{c\in C}q_c\ge2^{m+64}$, or all of them when their product is smaller. A ``ValueError`` reports a product below $2^m$.
    """

    target = set(target_prime_ids)
    selected: list[int] = []
    product = 1
    for prime_id, modulus in enumerate(moduli):
        if product.bit_length() > magnitude_bits + _GUARD_BITS:
            break
        if prime_id not in target:
            selected.append(prime_id)
            product *= modulus
    if product.bit_length() <= magnitude_bits:
        raise ValueError(
            "the catalog primes outside the target basis have product "
            f"2^{math.log2(product):.1f}, below the magnitude bound "
            f"2^{magnitude_bits}"
        )
    return tuple(selected)


@dataclass(frozen=True)
class ScaledBasisConversion:
    r"""Prepared tables of $x\mapsto\lfloor Kx/D\rceil$ from basis $A$ to basis $B$.

    For $|x|<2^m$ and $K=\lfloor rD\rceil$, the result $y$ satisfies $|y-rx|\le\tfrac12+|x|/(2D)$, so $y=\lfloor rx\rceil$ except where $rx$ lies within $2^m/(2D)$ of a half-integer, where it may be the other neighbor; $D\ge2^{m+64}$ when the catalog allows it. ``extension`` and ``rescale`` are the table slots of the centered extension from $A$ to $W=B\cup C$ and of the rescale from $W$ to $B$.
    """

    context: RnsContext
    source_prime_ids: tuple[int, ...]
    target_prime_ids: tuple[int, ...]
    conversion_prime_ids: tuple[int, ...]
    extension: list[torch.Tensor | None]
    rescale: list[torch.Tensor | None]
    work_parameters: torch.Tensor

    @classmethod
    def prepare(
        cls,
        context: RnsContext,
        source_prime_ids: Sequence[int],
        target_prime_ids: Sequence[int],
        magnitude_bits: int,
    ) -> ScaledBasisConversion:
        source = tuple(int(i) for i in source_prime_ids)
        target = tuple(int(i) for i in target_prime_ids)
        conversion = conversion_prime_ids(
            context.parameters.primes, target, magnitude_bits
        )
        work = target + conversion
        tensors, _ = rescale_tables(context, work, target)
        return cls(
            context=context,
            source_prime_ids=source,
            target_prime_ids=target,
            conversion_prime_ids=conversion,
            extension=table_slots(
                "basis_extension",
                centered_basis_extension_tables(context, context, source, work),
            ),
            rescale=table_slots("rescale", tensors),
            work_parameters=context.rns_parameters_for_prime_ids(work),
        )

    @property
    def divisor(self) -> int:
        """Return the conversion product $D$."""

        moduli = self.context.parameters.primes
        return math.prod(moduli[i] for i in self.conversion_prime_ids)

    def multiplier(self, ratio: Fraction | int | float) -> int:
        r"""Return $K=\lfloor rD\rceil$ for the ratio $r$."""

        scaled = Fraction(ratio) * self.divisor
        return math.floor(scaled + Fraction(1, 2))

    def __call__(
        self, residues: torch.Tensor, ratio: Fraction | int | float
    ) -> torch.Tensor:
        r"""Return standard residues ``[*batch, len(B), N]`` of $\lfloor Kx/D\rceil$ for standard residues ``[*batch, len(A), N]`` of $x$."""

        multiplier = self.multiplier(ratio)
        moduli = self.context.parameters.primes
        radix = self.context.montgomery_parameters.R
        work = self.target_prime_ids + self.conversion_prime_ids
        scalars = torch.tensor(
            [multiplier % moduli[i] * radix % moduli[i] for i in work],
            dtype=residues.dtype,
            device=residues.device,
        )
        extended = rns_ops.centered_basis_extend(
            residues.contiguous(), self.extension
        )
        scaled = rns_ops.montgomery_mul_row_scalars_standard(
            extended, scalars, self.work_parameters
        )
        return rns_ops.rational_rescale(scaled, self.rescale, "coefficient", "")


__all__ = ["ScaledBasisConversion", "conversion_prime_ids"]

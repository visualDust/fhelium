"""Placement-independent RNS row and hybrid-decomposition metadata."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fhelium.config.ckks import CkksParameters

from fhelium.backend.rns.decomposition import (
    HybridRnsDecomposition,
)


@dataclass(frozen=True)
class RnsDigitSpec:
    """One active hybrid-RNS digit of a Q basis.

    ``digit_index`` is the digit's position among the digits active on ``basis``. ``key_digit_index`` is its position in the decomposition of the chain primes, which selects the stored key planes; dropped Q rows may make these values differ. ``prime_ids`` identify pool primes, while ``component_row_ids`` index the rows of a component on ``basis``.
    """

    basis: tuple[int, ...]
    digit_index: int
    key_digit_index: int
    prime_ids: tuple[int, ...]
    component_row_ids: tuple[int, ...]


class RnsLayout:
    r"""Mathematical Q/P row layout independent of execution placement.

    The Q primes are the chain primes and the P primes the pool primes outside every chain basis (:attr:`CkksParameters.spare_prime_ids`). For any tensor ``[..., limb, coefficient_or_ntt_index]``, limb ``j`` uses prime ``prime_ids(...)[j]``. ``include_p`` chooses between the internal $Q_B$ and $Q_BP$ row sets of a basis $B$; semantic values carry ``modulus_basis`` separately.
    """

    def __init__(self, parameters: CkksParameters) -> None:
        self.chain = parameters.chain
        self.q_prime_ids = parameters.chain.prime_ids
        self.p_prime_ids = parameters.spare_prime_ids
        self.hybrid_decomposition = HybridRnsDecomposition(
            self.q_prime_ids,
            parameters.moduli_of(self.q_prime_ids),
            parameters.moduli_of(self.p_prime_ids),
        )
        self._digit_specs: dict[tuple[int, ...], tuple[RnsDigitSpec, ...]] = {}
        counts = [len(basis) for basis in self.chain]
        self._basis_by_row_count = {
            include_p: {
                count + (len(self.p_prime_ids) if include_p else 0): basis
                for basis, count in zip(self.chain, counts)
                if counts.count(count) == 1
            }
            for include_p in (False, True)
        }

    @classmethod
    def from_parameters(cls, parameters: CkksParameters) -> RnsLayout:
        """Build the Q/P rows and hybrid digits of CKKS parameters."""

        return cls(parameters)

    @property
    def qp_prime_ids(self) -> tuple[int, ...]:
        """Every Q prime followed by every P prime."""

        return self.q_prime_ids + self.p_prime_ids

    @property
    def key_digit_count(self) -> int:
        return self.hybrid_decomposition.digit_count

    def prime_ids(
        self, basis: Sequence[int], *, include_p: bool = False
    ) -> tuple[int, ...]:
        """Return modulus ids in tensor limb order."""

        basis = tuple(basis)
        return basis + self.p_prime_ids if include_p else basis

    def row_count(
        self, basis: Sequence[int], *, include_p: bool = False
    ) -> int:
        return len(basis) + (len(self.p_prime_ids) if include_p else 0)

    def basis_for_row_count(
        self,
        row_count: int,
        *,
        include_p: bool = False,
    ) -> tuple[int, ...]:
        """Return the chain basis represented by one complete active row set.

        A complete Q or QP tensor's row count identifies its chain basis when no other chain basis has the same row count. A digit, an arbitrary prime interval, or a basis whose row count is shared cannot use this lookup; those callers supply prime ids.
        """

        if type(row_count) is not int or row_count <= 0:
            raise ValueError("active RNS row count must be a positive integer")
        basis = self._basis_by_row_count[include_p].get(row_count)
        if basis is None:
            raise ValueError(
                "active RNS row count does not identify a chain basis: "
                f"rows={row_count}, include_p={include_p}"
            )
        return basis

    def select_values(
        self,
        basis: Sequence[int],
        values: Sequence[int],
        *,
        include_p: bool = False,
    ) -> tuple[int, ...]:
        """Select prime-id-indexed values in the active basis order."""

        return tuple(
            values[prime_id]
            for prime_id in self.prime_ids(basis, include_p=include_p)
        )

    def digit_specs(self, basis: Sequence[int]) -> tuple[RnsDigitSpec, ...]:
        basis = tuple(basis)
        specs = self._digit_specs.get(basis)
        if specs is None:
            position = {prime_id: index for index, prime_id in enumerate(basis)}
            specs = self._digit_specs[basis] = tuple(
                RnsDigitSpec(
                    basis=basis,
                    digit_index=digit_index,
                    key_digit_index=digit.key_digit_index,
                    prime_ids=digit.prime_ids,
                    component_row_ids=tuple(
                        position[prime_id] for prime_id in digit.prime_ids
                    ),
                )
                for digit_index, digit in enumerate(
                    self.hybrid_decomposition.digits_on(basis)
                )
            )
        return specs

    def digit_rows(
        self, basis: Sequence[int], *, include_p: bool = False
    ) -> tuple[tuple[int, ...], ...]:
        """Parameter rows for active hybrid-RNS digits."""

        rows = tuple(spec.prime_ids for spec in self.digit_specs(basis))
        return rows + (self.p_prime_ids,) if include_p else rows

    def component_digit_rows(
        self, basis: Sequence[int]
    ) -> tuple[tuple[int, ...], ...]:
        """Return local limb indices for each active Q decomposition digit."""

        return tuple(spec.component_row_ids for spec in self.digit_specs(basis))

    def digit_spec(
        self, basis: Sequence[int], digit_index: int
    ) -> RnsDigitSpec:
        specs = self.digit_specs(basis)
        if not 0 <= digit_index < len(specs):
            raise ValueError(
                f"digit_index must be in [0, {len(specs)}) for "
                f"basis={tuple(basis)}; got {digit_index}"
            )
        return specs[digit_index]

    def __str__(self) -> str:
        return (
            f"RnsLayout(Q={len(self.q_prime_ids)}, "
            f"P={len(self.p_prime_ids)}, "
            f"chain_length={len(self.chain)}, "
            f"key_digits={self.key_digit_count})"
        )

    __repr__ = __str__

"""Hybrid-RNS key-switch decomposition metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fhelium.config import CkksParameters

from fhelium.native.wrapper import ckks_ops


def _partition_q_digits(
    q_prime_ids: tuple[int, ...],
    q_moduli: tuple[int, ...],
    p_moduli: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    """Partition aligned Q rows below product(P), retaining oversized singletons."""
    digits: list[tuple[int, ...]] = []
    start = 0
    for size in ckks_ops.key_digit_sizes(list(q_moduli), list(p_moduli)):
        digits.append(tuple(q_prime_ids[start : start + size]))
        start += size
    return tuple(digits)


@dataclass(frozen=True)
class RnsDecompositionDigit:
    """One active hybrid-RNS digit and its stable key-storage digit index."""

    key_digit_index: int
    prime_ids: tuple[int, ...]


class HybridRnsDecomposition:
    r"""Partition the chain primes $Q$ into composite RNS digits for hybrid key switching.

    Consecutive chain primes form digits whose product is below the special modulus $P$ of the spare primes. A single prime at or above $P$ forms its own digit. A basis that holds only some chain primes may remove primes from a digit or remove it, but every remaining digit keeps its ``key_digit_index``, which selects the stored planes of a key generated for the whole chain.
    """

    def __init__(
        self,
        q_prime_ids: tuple[int, ...],
        q_moduli: tuple[int, ...],
        p_moduli: tuple[int, ...],
    ) -> None:
        self.digits = _partition_q_digits(q_prime_ids, q_moduli, p_moduli)

    @property
    def digit_count(self) -> int:
        return len(self.digits)

    def digits_on(
        self, basis: tuple[int, ...]
    ) -> tuple[RnsDecompositionDigit, ...]:
        """The digits restricted to the primes of ``basis``, without empty digits."""

        members = set(basis)
        active: list[RnsDecompositionDigit] = []
        for key_digit_index, fixed_digit in enumerate(self.digits):
            prime_ids = tuple(
                prime_id for prime_id in fixed_digit if prime_id in members
            )
            if prime_ids:
                active.append(RnsDecompositionDigit(key_digit_index, prime_ids))
        return tuple(active)


def key_decomposition_facts(
    parameters: CkksParameters, basis, key_prime_ids, digit_prime_ids
) -> dict[str, object]:
    """Describe intersections of the source basis with the Q supports encrypted in stored key planes."""
    q_ids = tuple(basis)
    key_prime_ids = tuple(key_prime_ids)
    digit_prime_ids = tuple(tuple(rows) for rows in digit_prime_ids)
    stored_q = tuple(i for rows in digit_prime_ids for i in rows)
    p_ids = key_prime_ids[len(stored_q) :]
    if (
        key_prime_ids[: len(stored_q)] != stored_q
        or not p_ids
        or len(set(key_prime_ids)) != len(key_prime_ids)
        or any(not 0 <= i < len(parameters.primes) for i in key_prime_ids)
    ):
        raise ValueError(
            "Key rows must store their Q supports before distinct auxiliary pool rows"
        )
    active = tuple(
        (index, tuple(i for i in rows if i in q_ids))
        for index, rows in enumerate(digit_prime_ids)
    )
    active = tuple((index, rows) for index, rows in active if rows)
    if tuple(i for _, rows in active for i in rows) != q_ids:
        raise ValueError(
            "Key digit supports do not partition the active Q basis"
        )
    q_rows = tuple(key_prime_ids.index(i) for i in q_ids)
    key_row_start = q_rows[0]
    key_p_row_start = len(stored_q)
    qp_ids = (*q_ids, *p_ids)
    contiguous = q_rows == tuple(
        range(key_row_start, key_row_start + len(q_ids))
    )
    return {
        "digits": tuple(
            (q_ids.index(rows[0]), q_ids.index(rows[-1]) + 1, index)
            for index, rows in active
        ),
        "q_count": len(q_ids),
        "p_count": len(p_ids),
        "q_prime_ids": q_ids,
        "p_prime_ids": p_ids,
        "qp_prime_ids": qp_ids,
        "key_row_start": key_row_start,
        "key_p_row_start": key_p_row_start,
        "key_q_rows": () if contiguous else q_rows,
        "key_prime_ids": key_prime_ids,
        "digit_prime_ids": digit_prime_ids,
    }

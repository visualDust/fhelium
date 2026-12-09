"""Validation and inventory helpers shared by polynomial evaluators."""

from __future__ import annotations

from collections.abc import Mapping

import math
from typing import TYPE_CHECKING

from fhelium.values import EvaluationKeySet, Ciphertext, RelinearizationKey

if TYPE_CHECKING:
    from fhelium.eager import Engine
    from fhelium.algorithms.polynomial._approximation import (
        Polynomial,
    )


def _inventory(
    *,
    ciphertext_multiplications: int,
    coefficient_multiplications: int,
    alignment_multiplications: int,
    coefficient_rescales: int | None = None,
) -> dict[str, int]:
    """Return one JSON-compatible multiplication inventory."""

    total = (
        ciphertext_multiplications
        + coefficient_multiplications
        + alignment_multiplications
    )
    return {
        'ciphertext_multiplications': ciphertext_multiplications,
        'coefficient_multiplications': coefficient_multiplications,
        'alignment_multiplications': alignment_multiplications,
        'relinearizations': ciphertext_multiplications,
        'rescale_operations': (
            ciphertext_multiplications
            + alignment_multiplications
            + (
                coefficient_multiplications
                if coefficient_rescales is None
                else coefficient_rescales
            )
        ),
        'total_multiplications': total,
    }


def _validate_polynomial_coefficients(
    polynomial: Polynomial,
) -> None:
    """Reject non-finite coefficients before allocating encrypted temporaries."""

    if any(
        not math.isfinite(coefficient.real)
        or not math.isfinite(coefficient.imag)
        for coefficient in polynomial.coefficients
    ):
        raise ValueError('polynomial coefficients must be finite')


def _validate_encrypted_evaluation(
    engine: Engine,
    ciphertext: Ciphertext,
    polynomial: Polynomial,
    *,
    consumed_levels: int,
    relinearization_key: RelinearizationKey
    | EvaluationKeySet
    | Mapping[int, RelinearizationKey]
    | None,
    requires_relinearization: bool,
    evaluator_name: str,
) -> None:
    """Validate all polynomial-evaluator entry requirements."""

    _validate_polynomial_coefficients(polynomial)
    engine.validate_ciphertext(ciphertext)
    if (
        ciphertext.polynomial_domain,
        ciphertext.residue_representation,
    ) not in {('coefficient', 'standard'), ('ntt', 'montgomery')}:
        raise ValueError(
            f'{evaluator_name} requires coefficient/standard or '
            'NTT/Montgomery ciphertext input'
        )
    ciphertext.assert_state(modulus_basis='Q', components=2)
    remaining = engine.levels_remaining(ciphertext)
    if consumed_levels > remaining:
        raise ValueError(
            f'{evaluator_name} needs {consumed_levels} rescales, but the '
            f'modulus chain has {remaining} after the input basis'
        )
    if requires_relinearization:
        if relinearization_key is None:
            raise ValueError(f'{evaluator_name} requires a relinearization key')
        if isinstance(relinearization_key, (EvaluationKeySet, Mapping)):
            # The aligned product determines the level-specific key at consumption.
            return
        if type(relinearization_key) is not RelinearizationKey:
            raise TypeError(
                "relinearization_key must be a primitive key, an inventory, or bound level references"
            )
        engine.validate_key_switch_key(relinearization_key)
        if relinearization_key.modulus_basis != 'QP':
            raise ValueError("relinearization_key requires QP basis")

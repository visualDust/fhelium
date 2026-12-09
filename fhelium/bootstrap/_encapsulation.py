r"""Auxiliary moduli, keys and execution of encapsulated modulus raising.

The auxiliary primes are the largest spare pool primes, outside every chain basis.
The low relation uses the source Q basis with one auxiliary prime
$P_{low}$. The return relation uses the next prime as guard $g$ and the
fewest following primes $P_{ret}$ with $\log_2(gP_{ret})\ge\log_2 q_b+\log_2 g$,
where $q_b$ is the source Q product.
"""

from __future__ import annotations

import math
from typing import TypedDict

import torch
from torch.utils._python_dispatch import _disable_current_modes

from fhelium.values import Ciphertext, EncapsulationKey, EvaluationKeySet


class _AuxiliaryModuli(TypedDict):
    low_p_moduli: tuple[int, ...]
    return_prime: int
    return_p_moduli: tuple[int, ...]


def _auxiliary_moduli(
    parameters, source_basis: tuple[int, ...]
) -> _AuxiliaryModuli:
    candidates = sorted(
        parameters.moduli_of(parameters.spare_prime_ids), reverse=True
    )
    source = math.prod(parameters.moduli_of(source_basis))
    count, product = 2, 1
    while count < len(candidates) and product < source:
        product *= candidates[count]
        count += 1
    if product < source:
        raise ValueError(
            "the spare pool primes cannot hold the encapsulation auxiliary primes"
        )
    return _AuxiliaryModuli(
        low_p_moduli=(candidates[0],),
        return_prime=candidates[1],
        return_p_moduli=tuple(candidates[2:count]),
    )


def _add_encapsulation_keys(
    engine, plan, secret_key, inventory, *, device=None
):
    """Sample the intermediate secret, add both encapsulation keys and drop the secret."""
    method = plan.modulus_raise
    intermediate = engine.create_secret_key(
        hamming_weight=method.intermediate_weight,
        device=secret_key.device if device is None else device,
    )
    keys = engine.create_encapsulation_keys(
        secret_key,
        intermediate,
        source_basis=plan.source_basis,
        **_auxiliary_moduli(engine.parameters, plan.source_basis),
    )
    del intermediate
    inventory.update(keys)


def _matching_keys(engine, plan, keys, device) -> dict[str, list]:
    """Encapsulation keys of each direction whose layout serves ``plan`` on ``device``."""
    parameters = engine.parameters
    auxiliary = _auxiliary_moduli(parameters, plan.source_basis)
    rows = {
        "to_intermediate": len(plan.source_basis)
        + len(auxiliary["low_p_moduli"]),
        "to_source": len(parameters.chain.prime_ids)
        + 1
        + len(auxiliary["return_p_moduli"]),
    }
    return {
        direction: [
            key
            for key in keys.encapsulation_keys
            if key.direction == direction
            and key.device == device
            and key.data.size(-2) == count
            and key.data.size(-1) == engine.ring_dimension
        ]
        for direction, count in rows.items()
    }


def _select_keys(
    engine, plan, keys, device
) -> tuple[EncapsulationKey, EncapsulationKey]:
    """Select the plan's key pair; an Engine-held set lacking both keys receives a generated pair.

    Generation follows ``engine.allow_automatic_key_generation`` and uses the
    Engine's secret key, so both directions share one intermediate secret.
    """
    if not isinstance(keys, EvaluationKeySet):
        raise TypeError(
            "Encapsulated modulus raise requires an EvaluationKeySet"
        )
    if (
        keys is engine.keys
        and engine.allow_automatic_key_generation
        and not any(
            key.device == torch.device(device)
            for key in keys.encapsulation_keys
        )
    ):
        # Key data is provisioned outside an active dispatch mode, as for
        # the Engine's other generated keys.
        with _disable_current_modes():
            _add_encapsulation_keys(
                engine,
                plan,
                engine._secret_for(torch.device(device)),
                keys,
                device=device,
            )
    selected = []
    for direction, matches in _matching_keys(
        engine, plan, keys, torch.device(device)
    ).items():
        if len(matches) != 1:
            raise ValueError(
                f"expected one {direction} encapsulation key for this plan on "
                f"{device}, found {len(matches)}"
            )
        selected.append(matches[0])
    return selected[0], selected[1]


def _encapsulated_raise(
    engine, method, value: Ciphertext, *, plan, basis: tuple[int, ...], keys
) -> Ciphertext:
    if not isinstance(keys, tuple):
        keys = _select_keys(engine, plan, keys, value.device)
    low_key, return_key = keys
    return engine.encapsulated_modulus_raise(
        value,
        low_key,
        return_key,
        basis=basis,
        moddown_rounding=method.moddown_rounding,
        **_auxiliary_moduli(engine.parameters, value.prime_ids),
    )

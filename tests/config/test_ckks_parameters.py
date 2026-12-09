from __future__ import annotations

import math
import re
from itertools import product
from pathlib import Path

import pytest
import torch

import fhelium as fh
from fhelium import CkksParameters, Preset
from fhelium.config import ntt_primes
from fhelium.eager import Engine
from fhelium.native.wrapper import ckks_ops


def test_ntt_prime_search_directions() -> None:
    for bits, degree in product((25, 28, 40, 50, 61), (1 << 12, 1 << 16)):
        for direction in ("down", "up", "nearest", "balanced"):
            primes = ntt_primes(bits, degree, 6, direction=direction)
            assert len(set(primes)) == 6
            assert all((p - 1) % (2 * degree) == 0 for p in primes)
    down = ntt_primes(50, 1 << 14, 4, direction="down")
    assert all(p < 2**50 for p in down) and list(down) == sorted(
        down, reverse=True
    )
    excluded = ntt_primes(50, 1 << 14, 4, direction="down", exclude=down[:2])
    assert excluded[:2] == down[2:]
    assert ckks_ops.preset_names() == [preset.value for preset in Preset]


@pytest.mark.parametrize("preset", list(Preset))
def test_preset_name_records_slots_scale_and_levels(preset: Preset) -> None:
    parameters = CkksParameters.parse(preset)
    parts = preset.value.split("-")
    slots, scale_bits, levels = (
        int(part.removeprefix(prefix))
        for part, prefix in zip(
            parts[:3], ("slots", "scale", "levels"), strict=True
        )
    )
    # A "-boot{n}" preset reserves the levels before its last n for bootstrapping.
    application = (
        int(parts[3].removeprefix("boot")) if len(parts) == 4 else levels - 1
    )
    chain = parameters.chain

    assert parameters.ring.num_slots == slots
    assert len(chain) == len(chain.scales) == levels + 1
    assert chain[-1] == chain.prime_ids
    assert set(parameters.spare_prime_ids).isdisjoint(chain.prime_ids)
    assert Engine(parameters).dtype == torch.int32
    for level in range(application + 1):
        assert abs(math.log2(chain.scales[level]) - scale_bits) < 1.5
    for source, target in zip(chain[1:], chain):
        assert parameters.transition_ratio(source, target) > 1
    final_bits = sum(math.log2(q) for q in parameters.moduli_of(chain[0]))
    assert final_bits >= scale_bits + 9
    parameters.validate_security_budget()


def test_all_presets_resolve_to_distinct_ntt_primes() -> None:
    for preset in Preset:
        parameters = CkksParameters.parse(preset)
        assert len(set(parameters.primes)) == len(parameters.primes)
        assert all(
            (prime - 1) % (2 * parameters.ring.N) == 0
            for prime in parameters.primes
        )
        assert (
            parameters.chain.level(parameters.chain[-1])
            == len(parameters.chain) - 1
        )
        assert parameters.chain.level(parameters.chain[0]) == 0


def test_dump_round_trip_records_pool_and_chain() -> None:
    parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)
    dumped = parameters.dumps()

    assert dumped["fhelium_version"] == fh.__version__
    assert dumped["primes"] == list(parameters.primes)
    assert dumped["chain"]["bases"] == [list(b) for b in parameters.chain]
    assert CkksParameters.parse(dumped).dumps() == dumped


def test_parameters_rejects_non_ntt_primes() -> None:
    baseline = CkksParameters.parse(Preset.slots8192_scale40_levels7)
    primes = list(baseline.primes)
    primes[0] += 2

    with pytest.raises(ValueError, match="negacyclic NTT"):
        CkksParameters(ring=baseline.ring, primes=primes, chain=baseline.chain)


def test_serialized_parameters_rejects_another_package_version() -> None:
    dumped = CkksParameters.parse(Preset.slots8192_scale40_levels7).dumps()
    dumped["fhelium_version"] = "incompatible-test-version"

    with pytest.raises(ValueError, match="requires FHElium"):
        CkksParameters.parse(dumped)


def test_parameters_and_exact_modulus_sequences_are_immutable() -> None:
    parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)
    with pytest.raises(AttributeError, match="CkksParameters is immutable"):
        parameters.primes = ()
    with pytest.raises(AttributeError):
        parameters.ring.sigma = 3.2  # type: ignore[misc]
    with pytest.raises(AttributeError):
        parameters.primes.append(1)  # type: ignore[attr-defined]


def test_skill_names_the_package_version() -> None:
    skill = Path(__file__).resolve().parents[2] / "skills/fhelium/SKILL.md"
    stated = re.search(
        r"This skill covers FHElium (\d+(?:\.\d+)*)\.", skill.read_text()
    )
    release = re.match(r"\d+(?:\.\d+)*", fh.__version__)
    assert stated is not None and release is not None
    assert stated.group(1) == release.group(0)

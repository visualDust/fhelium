"""Behavior checks for eager hoisted rotation resource lifetimes."""

from __future__ import annotations

import pytest
import torch

from fhelium import CkksParameters, ModulusChain, Ring, assemble_chain
from fhelium import Preset
from fhelium.eager import Engine


def _assert_hoisted_rotation_lifecycle(device: str) -> None:
    engine = Engine(
        Preset.slots8192_scale40_levels7, rng_seed=941, rng_nonce=17
    )
    with torch.device(device):
        message = torch.linspace(
            -0.01, 0.01, engine.num_slots, dtype=torch.float64
        )
        secret_key = engine.create_secret_key()
        public_key = engine.create_public_key(secret_key)
        source = engine.encrypt(engine.encode(message), public_key)
        source = engine.mod_switch(source, engine.parameters.chain[-3])
        keys = [
            engine.create_rotation_key(step, secret_key) for step in (1, -3, 1)
        ]

    def fresh_hoisted(rotation_keys):
        """Return hoisted rotations from an Engine without cached executors."""

        return Engine(engine.parameters).rotate_many_with_keys(
            source, rotation_keys, use_hoisting=True, moddown_rounding="floor"
        )

    for _ in range(2):
        actual = engine.rotate_many_with_keys(
            source, keys, use_hoisting=True, moddown_rounding="floor"
        )
        expected = fresh_hoisted(keys)
        assert len(actual) == len(expected)
        assert all(
            torch.equal(actual_value.data, expected_value.data)
            for actual_value, expected_value in zip(
                actual,
                expected,
                strict=True,
            )
        )
        ntt_results = engine.rotate_many_with_keys(
            source, keys, output_domain="ntt", moddown_rounding="floor"
        )
        for ntt_value, coefficient_value in zip(
            ntt_results, expected, strict=True
        ):
            assert ntt_value.polynomial_domain == "ntt"
            assert ntt_value.residue_representation == "montgomery"
            assert torch.equal(
                engine.ntt_domain_to_coefficient_domain(ntt_value).data,
                coefficient_value.data,
            )
        independent_ntt = engine.rotate_many_with_keys(
            source,
            keys,
            use_hoisting=False,
            output_domain="ntt",
            moddown_rounding="floor",
        )
        independent_coefficient = [
            engine.rotate_with_key(source, key, moddown_rounding="floor")
            for key in keys
        ]
        for ntt_value, coefficient_value in zip(
            independent_ntt, independent_coefficient, strict=True
        ):
            assert torch.equal(
                engine.ntt_domain_to_coefficient_domain(ntt_value).data,
                coefficient_value.data,
            )

    keys[0].data[0, 0, 0, 0].add_(1)
    actual_after_mutation = engine.rotate_many_with_keys(
        source, keys, use_hoisting=True, moddown_rounding="floor"
    )
    expected_after_mutation = fresh_hoisted(keys)
    assert all(
        torch.equal(actual_value.data, expected_value.data)
        for actual_value, expected_value in zip(
            actual_after_mutation,
            expected_after_mutation,
            strict=True,
        )
    )


def test_cpu_hoisted_rotation_reuses_executor_across_calls() -> None:
    _assert_hoisted_rotation_lifecycle("cpu")


@pytest.mark.gpu
def test_cuda_hoisted_rotation_reuses_executor_across_calls() -> None:
    _assert_hoisted_rotation_lifecycle("cuda:0")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_hybrid_key_operations_across_consumed_levels(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    parameters = assemble_chain(
        ring=Ring(logN=12, enforce_security_budget=False),
        rescales=(40,) * 7,
        terminal=40,
        auxiliary=(4, 60),
        scale=2.0**40,
        prime_logN=16,
    )
    engine = Engine(parameters, allow_automatic_key_generation=False)
    with torch.device(device):
        source_secret = engine.create_secret_key()
        destination_secret = engine.create_secret_key()
        public = engine.create_public_key(source_secret)
        switch_key = engine.create_key_switch_key(
            source_secret, destination_secret
        )
        rotation_keys = [
            engine.create_rotation_key(step, source_secret) for step in (1, -3)
        ]
        message = torch.linspace(
            -0.01, 0.01, engine.num_slots, dtype=torch.float64
        ) * (1 + 0.3j)
        encrypted = engine.encrypt_message(message, public)
        for consumed_levels in (0, 3, 6):
            source = (
                engine.mod_switch(
                    encrypted, engine.parameters.chain[-1 - (consumed_levels)]
                )
                if consumed_levels
                else encrypted
            )
            switched = engine.switch_key(source, switch_key)
            assert (
                engine.decrypt_message(switched, destination_secret) - message
            ).abs().max() < 1e-5
            rotations = engine.rotate_many_with_keys(
                source, rotation_keys, output_domain="ntt"
            )
            for step, rotated in zip((1, -3), rotations, strict=True):
                coefficient = engine.ntt_domain_to_coefficient_domain(rotated)
                decoded = engine.decrypt_message(coefficient, source_secret)
                assert (decoded - torch.roll(message, step)).abs().max() < 1e-5


def test_hoisted_rotations_select_equal_size_bases_by_source_basis() -> None:
    base = assemble_chain(
        ring=Ring(logN=12, enforce_security_budget=False),
        rescales=(40,) * 3,
        terminal=40,
        auxiliary=(2, 60),
        scale=2.0**40,
    )
    parameters = CkksParameters(
        ring=base.ring,
        primes=base.primes,
        chain=ModulusChain(
            ((0, 1, 3), (0, 1, 2), (0, 1, 2, 3)), (2.0**40,) * 3
        ),
    )
    engine = Engine(parameters, rng_seed=941, rng_nonce=17)
    secret = engine.create_secret_key()
    public = engine.create_public_key(secret)
    keys = [engine.create_rotation_key(step, secret) for step in (1, -3)]
    message = torch.linspace(-0.01, 0.01, engine.num_slots, dtype=torch.float64)
    for basis in (
        parameters.chain[1],
        parameters.chain[0],
        parameters.chain[1],
    ):
        source = engine.encrypt_message(message, public, basis=basis)
        results = engine.rotate_many_with_keys(source, keys)
        for step, result in zip((1, -3), results, strict=True):
            assert result.prime_ids == basis
            recovered = engine.decrypt_message(result, secret)
            torch.testing.assert_close(
                recovered.real, torch.roll(message, step), rtol=0, atol=1e-6
            )

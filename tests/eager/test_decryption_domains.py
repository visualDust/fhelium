"""Behavior checks for coefficient- and NTT-domain decryption phases."""

from typing import cast

import pytest
import torch

import fhelium as fh
from fhelium.native.tables import table_slots
from fhelium.native.wrapper import ckks_ops
from fhelium.eager import Engine
from fhelium.values import Ciphertext, ModulusBasis


@pytest.mark.parametrize("modulus_basis", ["Q", "QP"])
@pytest.mark.parametrize("component_count", [2, 3])
def test_decryption_phase_matches_across_input_domains(
    modulus_basis: ModulusBasis,
    component_count: int,
) -> None:
    engine = Engine(
        fh.Preset.slots8192_scale40_levels7,
        rng_seed=20260905,
        rng_nonce=component_count,
    )
    secret = engine.create_secret_key(modulus_basis="QP", device="cpu")
    public = engine.create_public_key(
        secret,
        modulus_basis=modulus_basis,
        device="cpu",
    )
    slots = engine.num_slots
    indices = torch.arange(slots, dtype=torch.float64)
    message = torch.stack(
        (
            0.02 * torch.sin(indices * 0.013),
            0.01 * torch.cos(indices * 0.017),
        )
    )
    coefficient = engine.encrypt_message(message, public)
    ntt = cast(Ciphertext, engine.coefficient_domain_to_ntt_domain(coefficient))
    if component_count == 3:
        ntt = engine.multiply(ntt, ntt)
        coefficient = cast(
            Ciphertext,
            engine.ntt_domain_to_coefficient_domain(ntt),
        )

    coefficient_before = coefficient.data.clone()
    ntt_before = ntt.data.clone()
    secret_before = secret.data.clone()
    rns_context = engine.rns_context(torch.device("cpu"))
    ntt_context = engine.ntt_context(torch.device("cpu"))
    ids = coefficient.prime_ids
    forward = ntt_context.tensor_operands(ids, inverse=False)
    inverse = ntt_context.tensor_operands(ids, inverse=True)
    names = [
        "parameters",
        *(f"forward_{i}" for i in range(len(forward))),
        *(f"inverse_{i}" for i in range(len(inverse))),
    ]
    tables = [rns_context.rns_parameters_for_prime_ids(ids), *forward, *inverse]

    def phase(ciphertext, domain):
        return ckks_ops.decrypt_phase(
            ciphertext.data,
            secret.data,
            table_slots("ring", dict(zip(names, tables, strict=True))),
            ntt_context.ntt_backend_name,
            0,
            domain,
        )

    coefficient_phase = phase(coefficient, "coefficient")
    ntt_phase = phase(ntt, "ntt")

    assert torch.equal(ntt_phase, coefficient_phase)
    assert torch.equal(coefficient.data, coefficient_before)
    assert torch.equal(ntt.data, ntt_before)
    assert torch.equal(secret.data, secret_before)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_delayed_rescale_decrypts_actual_scale_independently_of_default(
    device: str,
) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    base = fh.CkksParameters.parse(fh.Preset.slots16384_scale30_levels22)
    parameters = fh.CkksParameters(
        ring=base.ring,
        primes=base.primes,
        chain=fh.ModulusChain(
            base.chain.bases, (2.0**16,) * len(base.chain.scales)
        ),
    )
    engine = Engine(parameters, rng_seed=91, rng_nonce=3)
    secret = engine.create_secret_key(device=device)
    public = engine.create_public_key(secret, device=device)
    relin = engine.create_relinearization_key(secret, device=device)
    message = torch.linspace(
        0.5, 0.8, engine.num_slots, dtype=torch.float64, device=device
    )
    source = engine.encrypt_message(
        message, public, scale=2.0**50, output_domain="ntt", device=device
    )
    squared = engine.relinearize(
        engine.multiply(source, source), relin, output_domain="ntt"
    )
    cubed = engine.multiply(squared, source)
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(cubed.prime_ids)
    ) == 0
    assert cubed.scale == 2.0**150
    decoded = engine.decrypt_message(cubed, secret, is_real=True)
    torch.testing.assert_close(decoded, message**3, rtol=0.0, atol=1e-5)
    rescaled = engine.rescale(cubed)
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(rescaled.prime_ids)
    ) == 1
    assert rescaled.scale == cubed.scale / parameters.rescale_divisor(
        parameters.chain[-1]
    )
    torch.testing.assert_close(
        engine.decrypt_message(rescaled, secret, is_real=True),
        message**3,
        rtol=0.0,
        atol=1e-5,
    )


def test_domain_round_trip_at_every_consumed_levels_of_a_non_nested_chain() -> (
    None
):
    # The boot13 chain restores dropped primes after basis 16, so later
    # bases are not row intervals of the first basis.
    preset = fh.CkksParameters.parse(
        fh.Preset.slots32768_scale40_levels29_boot13
    )
    engine = Engine(
        fh.CkksParameters(
            ring=fh.Ring(logN=12, enforce_security_budget=False),
            primes=preset.primes,
            chain=preset.chain,
        ),
        allow_automatic_key_generation=False,
    )
    secret = engine.create_secret_key(device="cpu")
    public = engine.create_public_key(secret)
    message = torch.linspace(-1, 1, engine.num_slots, dtype=torch.float64)
    for consumed_levels in range(len(engine.parameters.chain)):
        coefficient = engine.encrypt_message(
            message,
            public,
            basis=engine.parameters.chain[-1 - (consumed_levels)],
        )
        ntt = cast(
            Ciphertext, engine.coefficient_domain_to_ntt_domain(coefficient)
        )
        back = cast(Ciphertext, engine.ntt_domain_to_coefficient_domain(ntt))
        assert torch.equal(back.data, coefficient.data)
        for value in (ntt, back, ntt):
            decrypted = engine.decrypt_message(value, secret, is_real=True)
            assert (decrypted - message).abs().max() < 1e-4, consumed_levels

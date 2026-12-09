from dataclasses import replace

"""Public-key encryption roundtrip checks."""

import pytest
import torch

import fhelium as fh
from fhelium.eager import Engine


_DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("output_domain", ["coefficient", "ntt"])
def test_public_key_encryption_roundtrip(
    device: str, output_domain: str
) -> None:
    preset = fh.Preset.slots8192_scale40_levels7
    engine = Engine(preset, rng_seed=17, rng_nonce=11)
    secret = engine.create_secret_key(device=device)
    public = engine.create_public_key(secret, device=device)
    options = {"output_domain": output_domain, "device": device}
    indices = torch.arange(engine.num_slots, dtype=torch.float64, device=device)
    message = torch.complex(
        0.02 * torch.sin(indices * 0.013),
        0.01 * torch.cos(indices * 0.017),
    )
    for slots in (message, torch.stack((message, -message)).unsqueeze(1)):
        ciphertext = engine.encrypt_message(slots, public, **options)
        decoded = engine.decrypt_message(ciphertext, secret)
        assert ciphertext.data.device == slots.device
        assert ciphertext.data.dtype == engine.dtype
        assert ciphertext.data.shape[1:-2] == slots.shape[:-1]
        torch.testing.assert_close(
            decoded, slots.to(decoded.device), rtol=0, atol=1e-5
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("prepared_secret", [False, True])
def test_interleaved_prime_pool_key_generation_and_evaluation(
    device: str, prepared_secret: bool
) -> None:
    base = fh.assemble_chain(
        ring=fh.Ring(logN=10, enforce_security_budget=False),
        rescales=(35, 35),
        terminal=40,
        auxiliary=(2, 45),
        scale=2.0**35,
    )
    # P, Q, P, Q, Q in pool order; physical QP rows must still store Q first.
    order = (3, 1, 4, 0, 2)
    remap = {old: new for new, old in enumerate(order)}
    parameters = fh.CkksParameters(
        ring=base.ring,
        primes=tuple(base.primes[i] for i in order),
        chain=fh.ModulusChain(
            tuple(
                tuple(sorted(remap[i] for i in basis)) for basis in base.chain
            ),
            base.chain.scales,
        ),
    )
    engine = Engine(
        parameters,
        rng_seed=35,
        rng_nonce=17,
        allow_automatic_key_generation=False,
    )
    if prepared_secret:
        coefficients = torch.arange(parameters.ring.N, device=device) % 3 - 1
        secret = engine.prepare_secret_key(coefficients)
    else:
        secret = engine.create_secret_key(device=device)
    relin = engine.create_relinearization_key(secret)
    rotation = engine.create_rotation_key(3, secret)
    indices = torch.arange(engine.num_slots, dtype=torch.float64, device=device)
    message = torch.complex(
        0.02 * torch.sin(indices * 0.013),
        0.01 * torch.cos(indices * 0.017),
    )
    public_qp = engine.create_public_key(secret, modulus_basis="QP")
    value_qp = replace(engine.encrypt_message(message, public_qp))
    torch.testing.assert_close(
        engine.decrypt_message(value_qp, secret), message, rtol=0, atol=1e-5
    )
    public = engine.create_public_key(secret)
    value = engine.encrypt_message(message, public)
    torch.testing.assert_close(
        engine.decrypt_message(value, secret), message, rtol=0, atol=1e-5
    )
    ntt = engine.coefficient_domain_to_ntt_domain(value)
    product = engine.multiply(ntt, ntt)
    squared = engine.relinearize(product, relin, rescale=True)
    result = engine.rotate_with_key(squared, rotation)
    torch.testing.assert_close(
        engine.decrypt_message(result, secret),
        torch.roll(message.square(), shifts=3),
        rtol=0,
        atol=1e-5,
    )

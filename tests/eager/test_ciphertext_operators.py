"""Ciphertext operators manage CKKS steps, select keys from engine.keys and follow operand devices."""

from __future__ import annotations

import pytest
import torch

from fhelium import Preset
from fhelium.eager import Engine
from fhelium.errors import ScaleMismatchError
from fhelium.testing import compare
from fhelium.values import EvaluationKeyRequirements

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _message(engine, seed, device):
    generator = torch.Generator().manual_seed(seed)
    return (
        0.1
        * torch.rand(engine.num_slots, generator=generator, dtype=torch.float64)
    ).to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_operator_function_matches_tensor_reference(device):
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=3)
    x, y, w = (_message(engine, seed, device) for seed in (1, 2, 3))

    def model(a, b):
        product = a * b
        rotated = torch.roll(product, 5) + product.roll(-2)
        return (rotated * w + 0.25) * 0.5 - b.sum() * 3 - a

    comparison = compare(model, x, y, engine=engine)
    assert comparison.max_error < 1e-5
    ct = model(engine.encrypt_message(x), engine.encrypt_message(y))
    assert ct.device == torch.device(device)
    assert {key.device for key in engine.keys} == {torch.device(device)}


def test_pending_product_and_alignment():
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=5)
    x, y = (_message(engine, seed, "cpu") for seed in (4, 5))
    a, b = engine.encrypt_message(x), engine.encrypt_message(y)

    product = a * b
    rotated = product.roll(3)
    assert "_pending" in product.__dict__ and "_pending" in rotated.__dict__
    assert (
        (
            len(engine.parameters.chain)
            - 1
            - engine.parameters.chain.level(product.prime_ids)
        ),
        (
            len(engine.parameters.chain)
            - 1
            - engine.parameters.chain.level(rotated.prime_ids)
        ),
    ) == (1, 1)

    # Compare values after 2 and 0 rescale steps, then two values after one rescale with different scales.
    deep = (a * b) * a
    shallow = a * 0.5
    for value, reference in (
        (deep + b, x * y * x + y),
        (deep - shallow, x * y * x - 0.5 * x),
    ):
        error = (
            (engine.decrypt_message(value, is_real=True) - reference)
            .abs()
            .max()
        )
        assert error < 1e-5
    # Written values of one consumed_levels and different scales: Engine methods require
    # equal scales, operators align them.
    switched = engine.mod_switch(a, engine.parameters.chain[-2])
    halved = engine.multiply_constant(b, 0.5)
    with pytest.raises(ScaleMismatchError):
        engine.add(switched, halved)
    total = switched + halved
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(total.prime_ids)
    ) == 2
    error = (
        (engine.decrypt_message(total, is_real=True) - (x + 0.5 * y))
        .abs()
        .max()
    )
    assert error < 1e-5


def test_provisioned_keys_serve_an_engine_without_secret_key():
    client = Engine(Preset.slots8192_scale40_levels7, rng_seed=9)
    x = _message(client, 6, "cpu")
    keys = client.create_keys(
        EvaluationKeyRequirements(
            rotations={
                1: frozenset({client.parameters.chain[-1]}),
                4: frozenset({client.parameters.chain[-1]}),
            },
            relinearization=frozenset({client.parameters.chain[-1]}),
        ),
        device="cpu",
    )
    server = Engine(
        client.parameters, keys=keys, allow_automatic_key_generation=False
    )
    ct = client.encrypt_message(x)

    with pytest.raises(ValueError, match="different Engines"):
        _ = ct * server.attach(client.encrypt_message(x))
    value = server.attach(ct)
    result = (value * value).roll(4)
    error = (
        (client.decrypt_message(result, is_real=True) - torch.roll(x * x, 4))
        .abs()
        .max()
    )
    assert error < 1e-5
    assert len(server.keys) == 3
    with pytest.raises(KeyError, match="rotation steps \\[1, 4\\]"):
        value.roll(5)

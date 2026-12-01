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
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=3)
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
    engine = Engine(Preset.slots8192_scale40_depth7, rng_seed=5)
    x, y = (_message(engine, seed, "cpu") for seed in (4, 5))
    a, b = engine.encrypt_message(x), engine.encrypt_message(y)

    product = a * b
    rotated = product.roll(3)
    assert "_pending" in product.__dict__ and "_pending" in rotated.__dict__
    assert (product.depth, rotated.depth) == (1, 1)

    # Depth 2 against depth 0, then two depth-1 values of different scales.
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
    # Written values of one depth and different scales: Engine methods require
    # equal scales, operators align them.
    switched = engine.mod_switch_to_depth(a, 1)
    halved = engine.multiply_constant(b, 0.5)
    with pytest.raises(ScaleMismatchError):
        engine.add(switched, halved)
    total = switched + halved
    assert total.depth == 2
    error = (
        (engine.decrypt_message(total, is_real=True) - (x + 0.5 * y))
        .abs()
        .max()
    )
    assert error < 1e-5


def test_provisioned_keys_serve_an_engine_without_secret_key():
    client = Engine(Preset.slots8192_scale40_depth7, rng_seed=9)
    x = _message(client, 6, "cpu")
    keys = client.create_keys(
        EvaluationKeyRequirements(
            rotations={1: frozenset({0}), 4: frozenset({0})},
            relinearization=frozenset({0}),
        ),
        device="cpu",
    )
    server = Engine(
        client.config, keys=keys, allow_automatic_key_generation=False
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

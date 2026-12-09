"""Values formed in a compiled function from argument data follow the arguments of each call."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from fhelium import Preset
from fhelium import compile as fc
from fhelium.eager import Engine


@pytest.fixture(scope="module")
def setup():
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=3)
    secret = engine.create_secret_key(device="cpu")
    public = engine.create_public_key(secret, device="cpu")
    x = engine.encrypt_message(
        torch.full((engine.num_slots,), 0.25, dtype=torch.float64), public
    )
    plaintexts = [
        engine.coefficient_domain_to_ntt_domain(
            engine.standard_residues_to_montgomery_residues(
                engine.integer_coefficients_to_rns(
                    engine.encode(
                        torch.full(
                            (engine.num_slots,), value, dtype=torch.float64
                        ),
                        basis=x,
                    )
                )
            )
        )
        for value in (1.0, 2.0)
    ]
    return engine, x, plaintexts


def _product(engine, x, plain):
    return engine.multiply_plaintext(
        engine.coefficient_domain_to_ntt_domain(x), plain
    )


def _reshaped(p):
    return replace(p, data=p.data.reshape(-1).reshape(p.data.shape))


@pytest.mark.parametrize(
    "form, outside",
    [
        (_reshaped, False),
        (lambda p: replace(p, data=p.data.clone()), False),
        (_reshaped, True),
    ],
    ids=["reshape", "tensor-call", "outside"],
)
def test_values_formed_from_argument_data_follow_the_arguments(
    setup, form, outside
):
    engine, x, plaintexts = setup

    @fc.compile(graph=False, cache=False)
    def layer(value, plain):
        return _product(engine, value, plain if outside else form(plain))

    for plain in plaintexts * 2:
        expected = _product(engine, x, plain)
        result = layer(x, form(plain) if outside else plain)
        assert torch.equal(result.data, expected.data)
    assert len(layer.specializations) == 1


def test_storage_alias_without_recorded_computation_raises(setup):
    engine, x, plaintexts = setup

    def layer(value, plain):
        return _product(
            engine, value, replace(plain, data=torch.from_dlpack(plain.data))
        )

    with pytest.raises(ValueError, match=r"arguments\[1\]\.data"):
        fc.mlir.capture(layer, engine, (x, plaintexts[0]))


def test_closure_plaintext_stays_a_fixed_material(setup):
    engine, x, plaintexts = setup
    fixed = plaintexts[1]

    def layer(value):
        return _product(engine, value, fixed)

    captured = fc.mlir.capture(layer, engine, (x,))
    assert any(value is fixed for value in captured.materials.values())
    assert not captured.sources
    compiled = fc.compile(layer, graph=False, cache=False)
    assert torch.equal(compiled(x).data, _product(engine, x, fixed).data)

"""Encrypted polynomial and linear-transform evaluation against plaintext references."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import fhelium as fh
from fhelium import compile as fc
from fhelium.algorithms import linear, polynomial
from fhelium.compile import mlir as fm
from fhelium.eager import Engine
from fhelium.values import EvaluationKeySet


def _engine(consumed_levels: int) -> Engine:
    parameters = fh.assemble_chain(
        ring=fh.Ring(logN=12, enforce_security_budget=False),
        rescales=(40,) * consumed_levels,
        terminal=40,
        auxiliary=(2, 60),
        scale=2.0**40,
    )
    return Engine(parameters, allow_automatic_key_generation=False)


def _message(engine: Engine, amplitude: float) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    real, imag = torch.rand(
        2, engine.num_slots, generator=generator, dtype=torch.float64
    )
    return amplitude * ((2 * real - 1) + 1j * (2 * imag - 1))


def test_polynomial_evaluate_matches_plaintext_reference() -> None:
    engine = _engine(8)
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    keys = EvaluationKeySet([engine.create_relinearization_key(secret_key)])
    p = polynomial.chebyshev_fit(np.tanh, 15)
    values = _message(engine, 1.0).real
    ciphertext = engine.encrypt_message(
        values, public_key, basis=engine.parameters.chain[-2]
    )

    result = polynomial.evaluate(engine, ciphertext, p, keys=keys)

    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(result.prime_ids)
    ) == 1 + polynomial.plan(p).consumed_levels(p)
    decoded = engine.decrypt_message(result, secret_key, is_real=True)
    expected = p.evaluate_plaintext(values.numpy())
    assert np.abs(decoded.numpy() - expected).max() < 1e-5


def test_prepared_polynomial_encodes_nothing_and_repeats_bitwise(
    monkeypatch,
) -> None:
    engine = _engine(8)
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    keys = EvaluationKeySet([engine.create_relinearization_key(secret_key)])
    p = polynomial.chebyshev_fit(np.tanh, 15)
    ciphertext = engine.encrypt_message(
        _message(engine, 1.0).real,
        public_key,
        basis=engine.parameters.chain[-2],
    )
    prepared = polynomial.prepare(engine, ciphertext, p, keys=keys)
    stream = engine._rng_for("cpu").seed
    rounding_state = stream.clone()
    encodings = []
    encode = Engine.prepare_compressed_plaintext

    def counted(self, *args, **kwargs):
        encodings.append(args)
        return encode(self, *args, **kwargs)

    monkeypatch.setattr(Engine, "prepare_compressed_plaintext", counted)

    first = polynomial.evaluate(engine, ciphertext, prepared=prepared)
    second = polynomial.evaluate(engine, ciphertext, prepared=prepared)

    assert not encodings
    assert torch.equal(stream, rounding_state)
    assert torch.equal(first.data, second.data)


def test_recursive_polynomial_on_non_nested_chain_matches_nested() -> None:
    p = polynomial.chebyshev_fit(np.tanh, 63)
    selected = polynomial.RecursiveChebyshevPlan()
    errors = []
    for parameters in (
        fh.assemble_chain(
            ring=fh.Ring(logN=14, enforce_security_budget=False),
            rescales=(40,) * 7,
            terminal=40,
            auxiliary=(2, 60),
            scale=2.0**40,
        ),
        fh.CkksParameters.parse(fh.Preset.slots8192_scale40_levels7),
    ):
        engine = Engine(
            parameters, allow_automatic_key_generation=False, rng_seed=41
        )
        secret_key = engine.create_secret_key()
        public_key = engine.create_public_key(secret_key)
        keys = EvaluationKeySet([engine.create_relinearization_key(secret_key)])
        values = _message(engine, 1.0).real
        ciphertext = engine.encrypt_message(
            values,
            public_key,
            basis=engine.parameters.chain[-2],
            scale=1.17 * parameters.chain.scales[-2],
        )

        def activation(value):
            return polynomial.evaluate(engine, value, p, selected, keys=keys)

        eager = activation(ciphertext)
        assert (
            (
                len(engine.parameters.chain)
                - 1
                - engine.parameters.chain.level(eager.prime_ids)
            )
            == 1 + selected.consumed_levels(p)
            == 7
        )
        decoded = engine.decrypt_message(eager, secret_key, is_real=True)
        error = np.abs(
            decoded.numpy() - p.evaluate_plaintext(values.numpy())
        ).max()
        errors.append(error)
        assert error < 1e-5
        if not set(parameters.chain[-3]) <= set(parameters.chain[-2]):
            compiled = fc.compile(activation, cache=False, on_miss="compile")(
                ciphertext
            )
            assert (
                (
                    len(engine.parameters.chain)
                    - 1
                    - engine.parameters.chain.level(compiled.prime_ids)
                ),
                compiled.scale,
            ) == (
                (
                    len(engine.parameters.chain)
                    - 1
                    - engine.parameters.chain.level(eager.prime_ids)
                ),
                eager.scale,
            )
            difference = engine.decrypt_message(
                compiled, secret_key
            ) - engine.decrypt_message(eager, secret_key)
            assert difference.abs().max() < 1e-6
    # Compare the same polynomial, messages, input scale and ring dimension.
    assert errors[1] < errors[0] + 1e-6


@pytest.mark.parametrize("degree, consumed_levels", [(13, 12), (63, 20)])
def test_blocked_polynomial_preserves_requested_scale(
    degree, consumed_levels
) -> None:
    engine = Engine(
        fh.Preset.slots32768_scale40_levels29_boot13,
        allow_automatic_key_generation=False,
        rng_seed=41,
    )
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    if degree == 13:
        # At entry consumed_levels 12 these GELU coefficients require weights above 2**63.
        def gelu(x):
            return (
                0.5
                * x
                * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
            )

        p = polynomial.chebyshev_fit(gelu, degree, domain=(-8, 8))
    else:
        p = polynomial.Polynomial(
            "chebyshev", tuple(np.random.default_rng(0).normal(size=64) / 64)
        )
    selected = polynomial.BlockedChebyshevPlan()
    keys = EvaluationKeySet(
        engine.create_relinearization_key(
            secret_key, source_basis=engine.parameters.chain[d]
        )
        for d in selected.relinearization_levels(
            p, input_level=len(engine.parameters.chain) - 1 - consumed_levels
        )
    )
    target_consumed_levels = consumed_levels + selected.consumed_levels(p)
    target_scale = engine.parameters.chain.scales[-1 - (target_consumed_levels)]
    values = torch.linspace(-1, 1, engine.num_slots, dtype=torch.float64)
    ciphertext = engine.encrypt_message(
        values,
        public_key,
        basis=engine.parameters.chain[-1 - (consumed_levels)],
    )

    def activation(value):
        return polynomial.evaluate(
            engine, value, p, selected, keys=keys, output_scale=target_scale
        )

    # Keep stochastic coefficient rounding identical across execution paths.
    stream = engine._rng_for("cpu").seed
    start = stream.clone()
    eager = activation(ciphertext)
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(eager.prime_ids)
    ) == target_consumed_levels
    assert eager.scale == target_scale
    expected = p.evaluate_plaintext(values.numpy())
    decoded = engine.decrypt_message(eager, secret_key, is_real=True)
    assert np.abs(decoded.numpy() - expected).max() < 3e-4
    captured = fm.capture(activation, engine, (ciphertext,))
    fm.default_pipeline().run(captured)
    stream.copy_(start)
    compiled = fm.execute(captured, engine, (ciphertext,), check_types=True)
    assert (compiled.prime_ids, compiled.scale) == (
        eager.prime_ids,
        eager.scale,
    )
    decoded = engine.decrypt_message(compiled, secret_key, is_real=True)
    assert np.abs(decoded.numpy() - expected).max() < 3e-4
    if degree == 13:
        difference = engine.decrypt_message(
            compiled, secret_key
        ) - engine.decrypt_message(eager, secret_key)
        assert difference.abs().max() < 1e-6


def test_linear_apply_matches_plaintext_reference() -> None:
    engine = _engine(4)
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    stages = linear.radix2_dft(
        engine.num_slots, direction="coeffs_to_slots", stages=2, scale=0.5
    )
    selected = linear.plan(stages)
    steps = {
        step
        for stage in stages
        for step in selected.required_rotation_offsets(stage)
    }
    keys = EvaluationKeySet(
        engine.create_rotation_key(step, secret_key) for step in sorted(steps)
    )
    values = _message(engine, 0.5)
    ciphertext = engine.encrypt_message(
        values, public_key, basis=engine.parameters.chain[-1]
    )

    result = linear.apply(engine, ciphertext, stages, selected, keys=keys)

    expected = values.numpy()
    for stage in stages:
        expected = stage.reference(expected)
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(result.prime_ids)
    ) == len(stages)
    decoded = engine.decrypt_message(result, secret_key)
    assert np.abs(decoded.numpy() - expected).max() < 1e-5


def test_prepared_algorithms_inside_compile_match_eager() -> None:
    engine = _engine(8)
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    stages = linear.radix2_dft(
        engine.num_slots, direction="coeffs_to_slots", stages=2, scale=0.01
    )
    selected = linear.plan(stages)
    steps = {
        step
        for stage in stages
        for step in selected.required_rotation_offsets(stage)
    }
    keys = EvaluationKeySet(
        [engine.create_rotation_key(step, secret_key) for step in sorted(steps)]
        + [engine.create_relinearization_key(secret_key)]
    )
    # The transform keeps hidden slots inside the fitted interval [-1, 1].
    p = polynomial.chebyshev_fit(np.tanh, 7)
    ciphertext = engine.encrypt_message(
        _message(engine, 0.5), public_key, basis=engine.parameters.chain[-1]
    )
    prepared = linear.prepare(engine, ciphertext, stages, selected, keys=keys)
    hidden = linear.apply(engine, ciphertext, prepared=prepared)
    activation = polynomial.prepare(engine, hidden, p, keys=keys)
    constants = dict(activation._constants)

    def layer(value):
        hidden = linear.apply(engine, value, prepared=prepared)
        return polynomial.evaluate(engine, hidden, prepared=activation)

    eager = layer(ciphertext)
    compiled = fc.compile(layer, cache=False, on_miss="compile")(ciphertext)

    assert activation._constants == constants
    assert (compiled.prime_ids, compiled.scale) == (
        eager.prime_ids,
        eager.scale,
    )
    difference = engine.decrypt_message(
        compiled, secret_key
    ) - engine.decrypt_message(eager, secret_key)
    assert difference.abs().max() < 1e-6


def test_non_subset_chain_inside_compile_matches_eager() -> None:
    # The built-in preset's consumed_levels-2 basis is not a subset of the consumed_levels-1 basis,
    # so the move and the polynomial's rescales lower to level reduction.
    engine = Engine(
        fh.CkksParameters.parse(fh.Preset.slots8192_scale40_levels7)
    )
    assert not set(engine.parameters.chain[-3]) <= set(
        engine.parameters.chain[-2]
    )
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    keys = EvaluationKeySet([engine.create_relinearization_key(secret_key)])
    ciphertext = engine.encrypt_message(
        _message(engine, 0.5).real,
        public_key,
        basis=engine.parameters.chain[-2],
    )

    def move(value):
        return engine.mod_switch(value, engine.parameters.chain[-3])

    for source in (
        ciphertext,
        engine.coefficient_domain_to_ntt_domain(ciphertext),
    ):
        eager = move(source)
        compiled = fc.compile(move, cache=False, on_miss="compile")(source)
        assert (compiled.prime_ids, compiled.scale) == (
            eager.prime_ids,
            eager.scale,
        )
        assert torch.equal(compiled.data, eager.data)

    p = polynomial.chebyshev_fit(np.tanh, 7)

    def activation(value):
        return polynomial.evaluate(engine, value, p, keys=keys)

    eager = activation(ciphertext)
    compiled = fc.compile(activation, cache=False, on_miss="compile")(
        ciphertext
    )
    assert (compiled.prime_ids, compiled.scale) == (
        eager.prime_ids,
        eager.scale,
    )
    difference = engine.decrypt_message(
        compiled, secret_key
    ) - engine.decrypt_message(eager, secret_key)
    assert difference.abs().max() < 1e-6


def test_unprepared_algorithms_inside_compile_match_eager() -> None:
    engine = _engine(6)
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    slots = engine.num_slots
    # One constant (compressible) and one dense diagonal.
    transform = linear.LinearTransform(
        {0: np.full(slots, 0.5 + 0j), 1: np.linspace(-0.2, 0.2, slots) + 0j},
        slots,
    )
    keys = EvaluationKeySet(
        [
            engine.create_rotation_key(step, secret_key)
            for step in linear.plan(transform).required_rotation_offsets(
                transform
            )
        ]
        + [engine.create_relinearization_key(secret_key)]
    )
    p = polynomial.chebyshev_fit(np.tanh, 7)
    ciphertext = engine.encrypt_message(_message(engine, 0.5), public_key)

    def layer(value):
        hidden = linear.apply(engine, value, transform, keys=keys)
        return polynomial.evaluate(
            engine, hidden, p, polynomial.plan(p), keys=keys
        )

    eager = layer(ciphertext)
    compiled = fc.compile(layer, cache=False, on_miss="compile")(ciphertext)

    assert (compiled.prime_ids, compiled.scale) == (
        eager.prime_ids,
        eager.scale,
    )
    difference = engine.decrypt_message(
        compiled, secret_key
    ) - engine.decrypt_message(eager, secret_key)
    assert difference.abs().max() < 1e-6

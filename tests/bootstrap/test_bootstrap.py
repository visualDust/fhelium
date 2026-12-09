"""Bootstrap basis placement and message recovery on a small ring."""

from __future__ import annotations

import math

import numpy as np
import torch

import fhelium as fh
from fhelium import bootstrap
from fhelium.algorithms import polynomial
from fhelium.eager import Engine


def _small_engine() -> Engine:
    parameters = fh.assemble_chain(
        ring=fh.Ring(logN=12, enforce_security_budget=False),
        rescales=(40,) * 20,
        terminal=40,
        auxiliary=(4, 60),
        scale=2.0**40,
    )
    return Engine(parameters, allow_automatic_key_generation=False)


def _message(engine: Engine) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    real, imag = torch.rand(
        2, engine.num_slots, generator=generator, dtype=torch.float64
    )
    return ((2 * real - 1) + 1j * (2 * imag - 1)) / 16


def test_encapsulated_bootstrap_refreshes_message() -> None:
    engine = _small_engine()
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    plan = bootstrap.plan(engine, intermediate_weight=16)
    keys = bootstrap.create_evaluation_keys(engine, plan, secret_key)
    values = _message(engine)
    ciphertext = engine.encrypt_message(
        values, public_key, basis=plan.source_basis
    )

    refreshed = bootstrap.bootstrap(engine, ciphertext, plan, keys=keys)
    prepared = bootstrap.prepare(engine, plan, ciphertext, keys=keys)
    try:
        repeated = prepared(ciphertext)
    finally:
        prepared.close()

    assert [
        (len(plan.chain) - 1 - plan.chain.level(stage.output_basis))
        for stage in plan.stages()
    ] == [0, 4, 4, 13, 16]
    for value in (refreshed, repeated):
        assert (
            value.prime_ids == plan.output_basis == engine.parameters.chain[-17]
        )
        error = (engine.decrypt_message(value, secret_key) - values).abs().max()
        assert error < 2e-4


def test_sparse_slot_bootstrap_refreshes_periodic_message() -> None:
    engine = _small_engine()
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    keys = None
    for period in (512, 64):
        plan = bootstrap.plan(engine, intermediate_weight=16, slots=period)
        keys = bootstrap.create_evaluation_keys(
            engine, plan, secret_key, into=keys
        )
        values = _message(engine)[:period].repeat(engine.num_slots // period)
        ciphertext = engine.encrypt_message(
            values, public_key, basis=plan.source_basis
        )

        refreshed = bootstrap.bootstrap(engine, ciphertext, plan, keys=keys)

        assert (
            refreshed.prime_ids
            == plan.output_basis
            == engine.parameters.chain[-17]
        )
        error = (engine.decrypt_message(refreshed, secret_key) - values).abs()
        assert error.max() < 2e-4
    assert len(keys.encapsulation_keys) == 2


def test_default_plan_generates_missing_engine_keys() -> None:
    engine = _small_engine()
    engine.allow_automatic_key_generation = True
    plan = bootstrap.plan(engine)
    values = _message(engine)
    ciphertext = engine.encrypt_message(values, basis=plan.source_basis)

    refreshed = bootstrap.bootstrap(engine, ciphertext, plan)

    assert refreshed.prime_ids == plan.output_basis
    error = (engine.decrypt_message(refreshed) - values).abs().max()
    assert error < 2e-4


class _SeedAndDoubleAngle:
    r"""EvalMod from an interpolated cosine seed and $R$ double-angle steps.

    The seed approximates $\pi^{-1/2^R}\cos(\pi Bx/2^R-\pi/2^{R+1})$ and each
    step maps $z\mapsto 2z^2-\pi^{-1/2^{R-j}}$, giving $\sin(\pi Bx)/\pi$.
    """

    input_bound = 33
    fused_input_divisor = 33.0
    requires_relinearization = True
    iterations = 3

    def __init__(self) -> None:
        bound, steps = self.input_bound, 2**self.iterations
        self.seed = polynomial.chebyshev_fit(
            lambda x: (
                math.pi ** (-1 / steps)
                * np.cos(math.pi * bound * x / steps - math.pi / (2 * steps))
            ),
            38,
        )
        self.seed_plan = polynomial.BlockedChebyshevPlan(baby_step=8)

    @property
    def consumed_levels(self) -> int:
        return self.seed_plan.consumed_levels(self.seed) + self.iterations

    def _constants(self):
        return [
            math.pi ** (-1 / 2 ** (self.iterations - j))
            for j in range(1, self.iterations + 1)
        ]

    def reference(self, x):
        z = self.seed.evaluate_plaintext(x)
        for constant in self._constants():
            z = 2 * z * z - constant
        return z

    def evaluate(self, arithmetic, ciphertext, *, relinearization_key):
        z = self.seed_plan.evaluate(
            arithmetic,
            ciphertext,
            self.seed,
            relinearization_key=relinearization_key,
        )
        for constant in self._constants():
            z = arithmetic.multiply_relinearize_rescale(
                z, z, relinearization_key=relinearization_key
            )
            z = arithmetic.add_scalar(arithmetic.engine.add(z, z), -constant)
        return z


def test_custom_eval_mod_replaces_builtin_component() -> None:
    engine = _small_engine()
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    eval_mod = _SeedAndDoubleAngle()
    grid = np.linspace(-1, 1, 4097)
    assert (
        np.abs(
            eval_mod.reference(grid) - np.sin(math.pi * 33 * grid) / math.pi
        ).max()
        < 1e-6
    )
    plan = bootstrap.plan(engine, intermediate_weight=16, eval_mod=eval_mod)
    keys = bootstrap.create_evaluation_keys(engine, plan, secret_key)
    values = _message(engine)
    ciphertext = engine.encrypt_message(
        values, public_key, basis=plan.source_basis
    )

    refreshed = bootstrap.bootstrap(engine, ciphertext, plan, keys=keys)

    eval_mod_stage = next(s for s in plan.stages() if s.name == "eval_mod")
    assert (
        len(plan.chain) - 1 - plan.chain.level(eval_mod_stage.output_basis)
    ) - (
        len(plan.chain) - 1 - plan.chain.level(eval_mod_stage.input_basis)
    ) == eval_mod.consumed_levels
    assert refreshed.prime_ids == plan.output_basis
    error = (engine.decrypt_message(refreshed, secret_key) - values).abs().max()
    assert error < 2e-4


def test_batched_bootstrap_matches_items_and_prepared_accepts_any_batch() -> (
    None
):
    engine = _small_engine()
    secret_key = engine.create_secret_key()
    public_key = engine.create_public_key(secret_key)
    plan = bootstrap.plan(engine, intermediate_weight=16)
    keys = bootstrap.create_evaluation_keys(engine, plan, secret_key)
    values = torch.stack((_message(engine), _message(engine).conj()))
    batch = engine.encrypt_message(values, public_key, basis=plan.source_basis)
    items = [batch.select_batch(index) for index in range(2)]

    refreshed = bootstrap.bootstrap(engine, batch, plan, keys=keys)
    prepared = bootstrap.prepare(engine, plan, items[0], keys=keys)
    try:
        # One set of encoded materials refreshes each batch element as it
        # refreshes that element alone.
        repeated = prepared(batch)
        for index, item in enumerate(items):
            assert torch.equal(
                repeated.select_batch(index).data, prepared(item).data
            )
    finally:
        prepared.close()

    error = (engine.decrypt_message(refreshed, secret_key) - values).abs().max()
    assert error < 2e-4

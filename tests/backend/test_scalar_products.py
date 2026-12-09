"""Integer scalar products agree bitwise across devices, domains and compilation."""

from __future__ import annotations

import pytest
import torch

from fhelium import Ring, assemble_chain
from fhelium import Preset
from fhelium import compile as fc
from fhelium.backend.rns.scalar_products import (
    reference_integer_scalar_products,
)
from fhelium.eager import Engine

CUDA = torch.cuda.is_available()


def _python_products(x, weights, moduli):
    values, w = x.tolist(), weights.tolist()
    return torch.tensor(
        [
            [
                [
                    [
                        sum(
                            w[g][k] * values[c][k][row][i]
                            for k in range(len(w[g]))
                        )
                        % q
                        for i in range(x.size(-1))
                    ]
                    for row, q in enumerate(moduli)
                ]
                for g in range(len(w))
            ]
            for c in range(x.size(0))
        ]
    )


@pytest.mark.parametrize("bits", [30, 60])
def test_reference_matches_integer_arithmetic(bits):
    """The digit-product reference equals direct modular arithmetic for 30- and 60-bit primes."""
    moduli = [(1 << bits) - 35, (1 << bits) - 93, (1 << bits) - 107]
    generator = torch.Generator().manual_seed(bits)
    x = torch.stack(
        [torch.randint(0, q, (2, 5, 64), generator=generator) for q in moduli],
        2,
    )
    weights = torch.randint(-(1 << 62), 1 << 62, (3, 5), generator=generator)
    parameters = torch.tensor([[2 * q for q in moduli], moduli])
    dtype = torch.int32 if bits == 30 else torch.int64
    actual = reference_integer_scalar_products(
        x.to(dtype), weights, parameters.to(dtype)
    )
    assert torch.equal(
        actual.to(torch.int64), _python_products(x, weights, moduli)
    )


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize(
    ("groups", "terms", "wide"), [(3, 5, False), (20, 40, False), (3, 5, True)]
)
def test_cuda_matches_cpu_in_both_domains(groups, terms, wide):
    """CUDA mixes (int8 tensor cores, int64 products, int64 residues) equal the CPU reference in both domains."""
    parameters = (
        assemble_chain(
            ring=Ring(logN=14),
            rescales=(50,) * 3,
            terminal=50,
            auxiliary=(1, 60),
            scale=2.0**50,
        )
        if wide
        else Preset.slots8192_scale40_levels7
    )
    engine = Engine(
        parameters, rng_seed=3, allow_automatic_key_replication=True
    )
    generator = torch.Generator().manual_seed(groups)
    messages = 0.1 * torch.randn(
        terms, engine.num_slots, generator=generator, dtype=torch.float64
    )
    weights = torch.randint(
        -(1 << 40), 1 << 40, (groups, terms), generator=generator
    )
    weights[0, :] = torch.randint(-100, 100, (terms,), generator=generator)
    values = [engine.encrypt_message(m) for m in messages]
    for convert in (lambda v: v, engine.coefficient_domain_to_ntt_domain):
        terms_cpu = [convert(v) for v in values]
        expected = engine.sum_integer_scalar_products(terms_cpu, weights)
        actual = engine.sum_integer_scalar_products(
            [v.to("cuda:0") for v in terms_cpu], weights
        )
        assert actual.polynomial_domain == expected.polynomial_domain
        assert torch.equal(actual.data.cpu(), expected.data)
        row = engine.sum_integer_scalar_products(
            [v.to("cuda:0") for v in terms_cpu], weights[0], weight_bits=7
        )
        assert torch.equal(row.data.cpu(), expected.data[:, 0])


@pytest.mark.parametrize("rescale", [True, False])
def test_constant_products_decode_to_linear_combinations(rescale):
    """``sum_constant_products`` decodes to ``w @ m`` with the documented consumed_levels and scale."""
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=5)
    generator = torch.Generator().manual_seed(1)
    messages = (
        0.2
        * torch.rand(
            4, engine.num_slots, generator=generator, dtype=torch.float64
        )
        - 0.1
    )
    weights = torch.randn(3, 4, generator=generator, dtype=torch.float64)
    values = [engine.encrypt_message(m) for m in messages]
    result = engine.sum_constant_products(
        values, weights.tolist(), rescale=rescale
    )
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(result.prime_ids)
    ) == int(rescale)
    if rescale:
        assert result.scale == pytest.approx(engine.parameters.chain.scales[-2])
    decoded = torch.stack(
        [
            engine.decrypt_message(result.select_batch(g), is_real=True)
            for g in range(3)
        ]
    )
    assert (decoded - weights @ messages).abs().max() < 1e-6


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
def test_compiled_products_match_eager_for_new_weights():
    """A compiled mix takes its weights as an argument and matches Eager for other weights."""
    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=7)
    secret = engine.create_secret_key(device="cuda:0")
    public = engine.create_public_key(secret, device="cuda:0")
    generator = torch.Generator().manual_seed(2)
    values = [
        engine.encrypt_message(
            0.1
            * torch.randn(
                engine.num_slots, generator=generator, dtype=torch.float64
            ).cuda(),
            public,
            device="cuda:0",
        )
        for _ in range(6)
    ]

    def mix(a, b, c, d, e, f, weights):
        terms = [
            engine.coefficient_domain_to_ntt_domain(v)
            for v in (a, b, c, d, e, f)
        ]
        return engine.sum_integer_scalar_products(
            terms, weights, weight_scale=2.0**20
        )

    compiled = fc.compile(mix, cache=False, on_miss="compile")
    for seed in range(2):
        weights = torch.randint(
            -(1 << 20),
            1 << 20,
            (4, 6),
            generator=torch.Generator().manual_seed(seed),
        ).cuda()
        expected, actual = mix(*values, weights), compiled(*values, weights)
        assert (actual.prime_ids, actual.scale) == (
            expected.prime_ids,
            expected.scale,
        )
        assert torch.equal(actual.data, expected.data)


def test_captured_constant_products_accept_batched_ciphertexts():
    from fhelium.compile import mlir as fm

    engine = Engine(Preset.slots8192_scale40_levels7, rng_seed=5)
    zero = engine.encrypt_message(
        torch.zeros((2, engine.num_slots), dtype=torch.float64)
    )
    weights = torch.ones((1, 2), dtype=torch.float64)

    def mix(value, matrix):
        return engine.sum_constant_products(value, matrix)

    captured = fc.capture(mix, engine, (zero, weights))
    fc.default_pipeline().run(captured)
    row = torch.linspace(-0.1, 0.1, engine.num_slots, dtype=torch.float64)
    messages = torch.stack((row, -0.5 * row))
    value = engine.encrypt_message(messages)
    expected = mix(value, weights)
    actual = fm.execute(captured, engine, (value,), check_types=True)
    assert (actual.prime_ids, actual.scale) == (
        expected.prime_ids,
        expected.scale,
    )
    assert torch.equal(actual.data, expected.data)
    decoded = engine.decrypt_message(actual, is_real=True)
    assert (decoded - weights @ messages).abs().max() < 1e-6

"""Byte serialization, parameter digests, seeded encryption and keys, decryption flooding, and polynomial sampling."""

from __future__ import annotations

import io
import math
from fractions import Fraction

import pytest
import torch

import fhelium as fh
from fhelium import Preset
from fhelium.backend.rns.scaling import conversion_prime_ids
from fhelium.eager import Engine, flooding_profile
from fhelium.errors import ParameterDigestMismatchError
from fhelium.native.tables import galois_tables
from fhelium.native.wrapper import ckks_ops
from fhelium.serialization import dump_tensors, load_tensors
from fhelium.utils.rotation import rotation_galois_element
from fhelium.values import Ciphertext, PublicKey

PRESET = Preset.slots8192_scale40_levels7


def _message(engine: Engine) -> torch.Tensor:
    index = torch.arange(engine.num_slots, dtype=torch.float64)
    return 0.25 * torch.sin(index * 0.017)


def test_bytes_match_value_files(tmp_path) -> None:
    engine = Engine(PRESET, rng_seed=1)
    value = engine.encrypt_message(_message(engine))
    data = fh.dumps(value)
    path = tmp_path / "value.safetensors"
    fh.save_value(value, path)
    assert path.read_bytes() == data
    stream = io.BytesIO()
    fh.save_value(value, stream)
    assert stream.getvalue() == data
    for loaded in (fh.loads(data), fh.load_value(io.BytesIO(data))):
        assert torch.equal(loaded.data, value.data)
        assert loaded.scale == value.scale and (
            len(engine.parameters.chain)
            - 1
            - engine.parameters.chain.level(loaded.prime_ids)
        ) == (
            len(engine.parameters.chain)
            - 1
            - engine.parameters.chain.level(value.prime_ids)
        )
    tensors, metadata = load_tensors(
        dump_tensors({"share": value.data[0]}, {"round": 2})
    )
    assert torch.equal(tensors["share"], value.data[0])
    assert metadata == {"round": 2}


def test_parameter_digest_is_checked_on_load() -> None:
    engine = Engine(PRESET, rng_seed=2)
    other = Engine(Preset.slots16384_scale40_levels16)
    value = engine.encrypt_message(_message(engine))
    data = fh.dumps(value)
    assert engine.parameter_digest == engine.parameters.parameter_digest()
    assert engine.parameter_digest != other.parameter_digest
    assert torch.equal(fh.loads(data, parameters=engine).data, value.data)
    with pytest.raises(ParameterDigestMismatchError):
        fh.loads(data, parameters=other)
    fh.loads(data, parameters=other, check_parameters=False)
    key = fh.loads(fh.dumps(engine.public_key), parameters=other)
    assert isinstance(key, PublicKey)


def test_secret_key_encryption_and_seeded_keys() -> None:
    engine = Engine(PRESET, rng_seed=3)
    message = _message(engine)
    secret = engine.secret_key
    value = engine.encrypt(engine.encode(message), secret_key=secret)
    assert value.uniform_seed is not None
    torch.testing.assert_close(
        engine.decrypt_message(value, is_real=True),
        message,
        atol=1e-6,
        rtol=0,
    )
    data = fh.dumps(value)
    assert len(data) < 0.6 * len(fh.dumps(value, compact=False))
    loaded = fh.loads(data, expected_type=Ciphertext)
    assert torch.equal(loaded.data, value.data)
    total = engine.add(loaded, loaded)
    assert total.uniform_seed is None

    seed = torch.tensor([11, 12, 13, 14, 15], dtype=torch.int64)
    first = engine.create_public_key(secret, uniform_seed=seed)
    second = engine.create_public_key(
        engine.create_secret_key(), uniform_seed=seed
    )
    shared = engine.expand_seed(seed, prime_ids=first.prime_ids)[0]
    assert torch.equal(first.data[1], shared)
    assert torch.equal(second.data[1], shared)
    assert torch.equal(fh.loads(fh.dumps(first)).data, first.data)

    rotation = engine.create_rotation_key(3, secret, uniform_seed=seed)
    expanded = engine.expand_seed(
        seed, prime_ids=rotation.prime_ids, count=rotation.data.size(0)
    )
    assert torch.equal(rotation.data[:, 1], expanded)
    torch.testing.assert_close(
        engine.decrypt_message(
            engine.rotate_with_key(engine.encrypt_message(message), rotation),
            is_real=True,
        ),
        torch.roll(message, 3),
        atol=1e-5,
        rtol=0,
    )


def test_flooded_decryption_matches_its_profile() -> None:
    engine = Engine(PRESET, rng_seed=4)
    message = _message(engine)
    value = engine.encrypt_message(message)
    profile = engine.measure_flooding_profile(
        [value], [message], statistical_security=20
    )
    assert profile.source == "measured"
    assert profile.sigma == profile.noise_bound * 2.0**20
    error = engine.decrypt_message(value, flooding=profile) - message
    rms = error.abs().square().mean().sqrt().item()
    predicted = 2.0 ** profile.slot_error_bits(
        value.scale, engine.ring_dimension
    )
    assert 0.8 < rms / predicted < 1.25
    assert flooding_profile(10, statistical_security=40).sigma == 2.0**50


def test_polynomial_sampling_and_automorphisms() -> None:
    engine = Engine(PRESET, rng_seed=5)
    rows = engine.parameters.chain[-1]
    moduli = [engine.parameters.primes[i] for i in rows]
    sigma = 2.0**90
    wide = engine.sample_polynomial(
        "gaussian", basis=rows, domain="coefficient", sigma=sigma
    )
    modulus = math.prod(moduli)
    samples = []
    for k in range(2048):
        residues = [int(r) for r in wide[:, k]]
        value = (
            sum(
                r * (modulus // q) * pow(modulus // q, -1, q)
                for r, q in zip(residues, moduli, strict=True)
            )
            % modulus
        )
        samples.append(value - modulus if value > modulus // 2 else value)
    std = math.sqrt(sum(x * x for x in samples) / len(samples))
    assert 0.93 < std / sigma < 1.07
    ternary = engine.sample_polynomial(
        "ternary", basis="Q", domain="coefficient"
    )
    q0 = engine.parameters.primes[0]
    assert set(ternary[0].tolist()) <= {0, 1, q0 - 1}
    assert engine.ntt_context("cpu").rns_context is engine.rns_context("cpu")

    step = 5
    galois = engine.rotation_galois_element(step)
    assert galois == rotation_galois_element(engine.ring_dimension, step)
    message = _message(engine)
    value = engine.encrypt_message(message, output_domain="ntt")
    indices = galois_tables(engine.ring_dimension, galois, "cpu")[0]
    automorphed = value.with_data(
        ckks_ops.apply_ntt_galois_automorphism(value.data, indices)
    )
    torch.testing.assert_close(
        engine.decrypt_message(
            automorphed,
            engine.secret_key_automorphism(engine.secret_key, galois),
            is_real=True,
        ),
        torch.roll(message, step),
        atol=1e-6,
        rtol=0,
    )


def _centered(residues: torch.Tensor, moduli: list[int]) -> list[int]:
    product = math.prod(moduli)
    total = [0] * residues.size(-1)
    for row, q in enumerate(moduli):
        cofactor = product // q
        weight = pow(cofactor, -1, q) * cofactor
        for index, value in enumerate(residues[row].tolist()):
            total[index] += value * weight
    return [(v + product // 2) % product - product // 2 for v in total]


def test_scaled_basis_conversion_matches_integer_rounding() -> None:
    engine = Engine(PRESET, rng_seed=3)
    parameters = engine.parameters
    source = parameters.chain[0]
    target = parameters.chain[-1]
    bits = math.prod(parameters.primes[i] for i in source).bit_length() - 3
    x = engine.sample_polynomial(
        "uniform_integer", basis=source, domain="coefficient", bits=bits
    )
    integers = _centered(x, [parameters.primes[i] for i in source])
    assert -(2**bits) <= min(integers) < -(2 ** (bits - 1))
    assert 2 ** (bits - 1) < max(integers) < 2**bits
    divisor = math.prod(
        parameters.primes[i]
        for i in conversion_prime_ids(parameters.primes, target, bits + 1)
    )
    moduli = [parameters.primes[i] for i in target]
    for ratio in (
        Fraction(parameters.chain.scales[-1])
        / Fraction(parameters.chain.scales[0]),
        Fraction(3, 7),
    ):
        y = engine.scaled_basis_conversion(
            x,
            ratio,
            source_prime_ids=source,
            target_prime_ids=target,
            magnitude_bits=bits + 1,
        )
        for got, value in zip(_centered(y, moduli), integers, strict=True):
            scaled = ratio * value
            nearest = math.floor(scaled + Fraction(1, 2))
            if got != nearest:
                tie = abs(scaled - math.floor(scaled) - Fraction(1, 2))
                assert abs(got - scaled) <= 1 and tie <= Fraction(
                    2**bits, divisor
                )

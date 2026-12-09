"""End-to-end correctness criteria for the public CKKS operation surface.

These tests compare decrypted results with cleartext references. Shape-only and state-only assertions are useful, but they cannot detect a native RNS/NTT kernel that returns a structurally valid wrong answer.

The suite is the correctness baseline for refactoring the local execution ABI.
It covers the CPU and CUDA device defaults here; backend-family equivalence
remains covered by ``test_ntt_backend.py`` and distributed communication
remains covered by the multi-rank SPMD example/tests.
"""

from __future__ import annotations

import gc
import math
import weakref
from collections.abc import Iterator

import pytest
import torch

from fhelium import Ring, assemble_chain
from fhelium import (
    Ciphertext,
    CkksParameters,
    Plaintext,
    Preset,
)
from fhelium.eager import Engine
from fhelium.errors import ChainEndError, ScaleMismatchError, StateError


_CODEC_ATOL = 1e-5
_ARITHMETIC_ATOL = 2e-5
_KEYSWITCH_ATOL = 2e-5
_MULTIPLICATION_ATOL = 3e-5


@pytest.fixture(
    scope="module",
    params=(
        pytest.param("cpu", id="cpu"),
        pytest.param("cuda:0", marks=pytest.mark.gpu, id="cuda"),
    ),
)
def device(request: pytest.FixtureRequest) -> Iterator[str]:
    selected = str(request.param)
    if selected.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    yield selected
    gc.collect()
    if selected.startswith("cuda"):
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def _device_engine(device: str) -> Engine:
    return Engine(Preset.slots8192_scale40_levels7)


@pytest.fixture
def engine(_device_engine: Engine, device: str) -> Iterator[Engine]:
    """Yield the module Engine with factories placed on the selected device."""

    with torch.device(device):
        yield _device_engine


def _synchronize() -> None:
    if torch.get_default_device().type == "cuda":
        torch.cuda.synchronize()


def _message(engine: Engine, *, complex_values: bool = True) -> torch.Tensor:
    """Return a deterministic full-slot message with small components."""

    index = torch.arange(engine.num_slots, dtype=torch.float64)
    real = 0.012 * torch.sin(index * 0.013) + 0.006 * torch.cos(index * 0.007)
    if not complex_values:
        return real
    imag = 0.009 * torch.cos(index * 0.011) - 0.004 * torch.sin(index * 0.005)
    return torch.complex(real, imag)


def _other_message(engine: Engine) -> torch.Tensor:
    index = torch.arange(engine.num_slots, dtype=torch.float64)
    real = 0.010 * torch.cos(index * 0.017) - 0.003 * torch.sin(index * 0.009)
    imag = 0.007 * torch.sin(index * 0.015) + 0.002 * torch.cos(index * 0.003)
    return torch.complex(real, imag)


def _assert_array_close(
    actual,
    expected: torch.Tensor,
    *,
    atol: float,
    operation: str,
) -> None:
    actual_tensor = torch.as_tensor(actual).resolve_conj().resolve_neg()
    expected_tensor = torch.as_tensor(expected).resolve_conj().resolve_neg()
    expected_tensor = expected_tensor.to(actual_tensor.device)
    if actual_tensor.shape != expected_tensor.shape:
        raise AssertionError(
            f"{operation} returned shape {actual_tensor.shape}; "
            f"expected {expected_tensor.shape}"
        )
    max_error = float(torch.max(torch.abs(actual_tensor - expected_tensor)))
    assert max_error < atol, (
        f"{operation} max absolute error {max_error:.3e} exceeds {atol:.3e}"
    )


def _assert_decrypts_to(
    engine: Engine,
    ciphertext: Ciphertext,
    expected: torch.Tensor,
    *,
    atol: float,
    operation: str,
    secret_key=None,
) -> None:
    _synchronize()
    decoded = engine.decrypt_message(ciphertext, secret_key=secret_key)
    _synchronize()
    _assert_array_close(decoded, expected, atol=atol, operation=operation)


def _assert_decryption_error_distribution(
    engine: Engine,
    ciphertext: Ciphertext,
    expected: torch.Tensor,
    *,
    p99_noise_factor: float,
    operation: str,
) -> None:
    """Check RMS and 99th-percentile CKKS error against ``N / scale``.

    Gaussian sampling determines the distribution of slot errors. RMS and
    the 99th percentile measure its magnitude relative to ``N / scale``.
    """

    _synchronize()
    actual = torch.as_tensor(engine.decrypt_message(ciphertext))
    expected = expected.to(actual.device)
    error = torch.abs(actual - expected)
    assert torch.all(torch.isfinite(error)), (
        f"{operation} returned nonfinite data"
    )

    noise_unit = (
        engine.parameters.ring.N
        / engine.parameters.chain.scales[
            (
                -1
                - (
                    len(engine.parameters.chain)
                    - 1
                    - engine.parameters.chain.level(ciphertext.prime_ids)
                )
            )
        ]
    )
    p99_error = float(torch.quantile(error, 0.99))
    rms_error = float(torch.sqrt(torch.mean(error.square())))
    assert rms_error < 6.0 * noise_unit, (
        f"{operation} RMS absolute error {rms_error:.3e} exceeds "
        f"{6.0 * noise_unit:.3e}"
    )
    assert p99_error < p99_noise_factor * noise_unit, (
        f"{operation} 99th-percentile absolute error {p99_error:.3e} exceeds "
        f"{p99_noise_factor * noise_unit:.3e}"
    )


def test_cpu_complete_ckks_engine_surface() -> None:
    """Exercise every Example 1 dependency and the remaining key switches."""

    engine = Engine(Preset.slots8192_scale40_levels7)
    message = _message(engine)
    other = _other_message(engine)
    source = engine.encrypt_message(message)
    rhs = engine.encrypt_message(other)

    _assert_decrypts_to(
        engine,
        engine.add(source, rhs),
        message + other,
        atol=_ARITHMETIC_ATOL,
        operation="CPU add",
    )

    triplet = engine.multiply(
        engine.coefficient_domain_to_ntt_domain(source),
        engine.coefficient_domain_to_ntt_domain(rhs),
    )
    product = engine.rescale(engine.relinearize(triplet))
    _assert_decrypts_to(
        engine,
        product,
        message * other,
        atol=_MULTIPLICATION_ATOL,
        operation="CPU multiply/relinearize/rescale",
    )

    rotated = engine.rotate_with_key(source, engine.rotation_key(1))
    _assert_decrypts_to(
        engine,
        rotated,
        torch.roll(message, shifts=1),
        atol=_KEYSWITCH_ATOL,
        operation="CPU rotate",
    )

    prepared = engine.prepare_plaintext_for_addition(
        engine.encode(other, basis=source.prime_ids)
    )
    _assert_decrypts_to(
        engine,
        engine.add_plaintext(source, prepared),
        message + other,
        atol=_ARITHMETIC_ATOL,
        operation="CPU plaintext addition",
    )

    source_secret = engine.create_secret_key()
    destination_secret = engine.create_secret_key()
    source_public = engine.create_public_key(source_secret)
    switch_key = engine.create_key_switch_key(source_secret, destination_secret)
    switched = engine.switch_key(
        engine.encrypt_message(message, source_public), switch_key
    )
    _assert_decrypts_to(
        engine,
        switched,
        message,
        atol=_KEYSWITCH_ATOL,
        operation="CPU source-to-destination key switch",
        secret_key=destination_secret,
    )

    conjugation_key = engine.create_conjugation_key(engine.secret_key)
    _assert_decrypts_to(
        engine,
        engine.conjugate(source, conjugation_key),
        torch.conj(message),
        atol=_KEYSWITCH_ATOL,
        operation="CPU conjugation",
    )


def _assert_same_rns_value_modulo_primes(
    cpu_data: torch.Tensor,
    cuda_data: torch.Tensor,
    *,
    prime_ids: tuple[int, ...],
    moduli: tuple[int, ...],
) -> None:
    row_moduli = torch.tensor(
        [moduli[prime_id] for prime_id in prime_ids],
        dtype=cpu_data.dtype,
    )
    shape = [1] * cpu_data.ndim
    shape[-2] = len(prime_ids)
    difference = torch.remainder(
        cpu_data - cuda_data.cpu(), row_moduli.view(shape)
    )
    assert torch.count_nonzero(difference).item() == 0


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("preset", "cuda_ntt_backend"),
    [
        (Preset.slots8192_scale30_levels9, "radix2_indexed"),
        (Preset.slots16384_scale30_levels22, "radix2_indexed"),
        (Preset.slots32768_scale30_levels46, None),
        (Preset.slots65536_scale30_levels100, "radix2_indexed"),
        (Preset.slots8192_scale40_levels7, "radix2_indexed"),
        (Preset.slots16384_scale40_levels16, None),
        (Preset.slots32768_scale40_levels34, "radix2_indexed"),
        ("suffix-int64", None),
    ],
    ids=[
        "indexed-scale30-p1",
        "indexed-scale30-p2",
        "default-compact-scale30-p4",
        "indexed-scale30-p6",
        "indexed-scale40-p1",
        "default-compact-scale40-p2",
        "indexed-scale40-p4",
        "default-compact-suffix-int64-p2",
    ],
)
def test_seeded_cpu_cuda_operation_matrix_is_correct_at_multiple_consumed_levels(
    preset: Preset | str,
    cuda_ntt_backend: str | None,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    parameters = (
        assemble_chain(
            ring=Ring(logN=15),
            rescales=(40,) * 16,
            terminal=40,
            auxiliary=(2, 60),
            scale=2.0**40,
        )
        if preset == "suffix-int64"
        else CkksParameters.parse(preset)
    )
    name = preset if isinstance(preset, str) else preset.value

    cpu = Engine(parameters, rng_seed=0x12345678, rng_nonce=7)
    cuda = Engine(
        parameters,
        ntt_backend=cuda_ntt_backend,
        allow_automatic_key_generation=False,
    )

    def assert_value(cpu_value, cuda_value) -> None:
        assert cpu_value.prime_ids == cuda_value.prime_ids
        _assert_same_rns_value_modulo_primes(
            cpu_value.data,
            cuda_value.data,
            prime_ids=cpu_value.prime_ids,
            moduli=tuple(parameters.primes),
        )

    message = _message(cpu)
    # Consecutive Q primes are grouped while each digit product stays below P,
    # the layout for which the rotation noise bound below holds.
    p_product = math.prod(parameters.moduli_of(parameters.spare_prime_ids))
    bounded_digits: list[tuple[int, ...]] = []
    digit: list[int] = []
    for prime_id, modulus in enumerate(
        parameters.moduli_of(parameters.chain[-1])
    ):
        if (
            digit
            and math.prod(
                parameters.moduli_of(parameters.chain[-1])[i] for i in digit
            )
            * modulus
            > p_product
        ):
            bounded_digits.append(tuple(digit))
            digit = []
        digit.append(prime_id)
    bounded_digits.append(tuple(digit))
    with torch.device("cpu"):
        cpu_rotation_key = cpu.create_rotation_key(
            1, cpu.secret_key, digit_prime_ids=tuple(bounded_digits)
        )
        cuda.set_secret_key(cpu.secret_key.to("cuda:0"))
        cuda.keys.add(cpu.relinearization_key.to("cuda:0"))
    cuda_rotation_key = cpu_rotation_key.to("cuda:0")

    # These product checks need Q capacity for an unrescaled squared scale.
    # The terminal singleton basis is exercised by final-consumed_levels decryption.
    consumed_levels = sorted(
        {
            0,
            ((len(parameters.chain) - 1) - 1) // 2,
            (len(parameters.chain) - 1) - 1,
        }
    )
    for consumed_levels in consumed_levels:
        cpu_ciphertext = cpu.encrypt_message(
            message,
            basis=cpu.parameters.chain[-1 - (consumed_levels)],
            device="cpu",
        )
        cuda_ciphertext = cpu_ciphertext.to("cuda:0")
        _assert_decryption_error_distribution(
            cuda,
            cuda_ciphertext,
            message,
            p99_noise_factor=12.0,
            operation=f"{name} encrypt at consumed_levels {consumed_levels}",
        )

        cpu_ntt = cpu.coefficient_domain_to_ntt_domain(cpu_ciphertext)
        cuda_ntt = cuda.coefficient_domain_to_ntt_domain(cuda_ciphertext)
        assert_value(cpu_ntt, cuda_ntt)

        cpu_triplet = cpu.multiply(cpu_ntt, cpu_ntt)
        cuda_triplet = cuda.multiply(cuda_ntt, cuda_ntt)
        assert_value(cpu_triplet, cuda_triplet)

        cpu_relinearized = cpu.relinearize(cpu_triplet)
        cuda_relinearized = cuda.relinearize(cuda_triplet)
        assert_value(cpu_relinearized, cuda_relinearized)
        _assert_decryption_error_distribution(
            cuda,
            cuda_relinearized,
            message * message,
            p99_noise_factor=0.5,
            operation=f"{name} relinearize at consumed_levels {consumed_levels}",
        )

        cpu_rotated = cpu.rotate_with_key(cpu_ciphertext, cpu_rotation_key)
        cuda_rotated = cuda.rotate_with_key(cuda_ciphertext, cuda_rotation_key)
        assert_value(cpu_rotated, cuda_rotated)
        _assert_decryption_error_distribution(
            cuda,
            cuda_rotated,
            torch.roll(message, shifts=1),
            p99_noise_factor=12.0,
            operation=f"{name} rotate at consumed_levels {consumed_levels}",
        )

        if consumed_levels + 1 < (len(parameters.chain) - 1):
            cpu_rescaled = cpu.rescale(cpu_relinearized)
            cuda_rescaled = cuda.rescale(cuda_relinearized)
            assert_value(cpu_rescaled, cuda_rescaled)
            _assert_decryption_error_distribution(
                cuda,
                cuda_rescaled,
                message * message,
                p99_noise_factor=1.25,
                operation=f"{name} rescale at consumed_levels {consumed_levels}",
            )

    del cpu, cuda
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.gpu
def test_cuda_rns_parameters_are_isolated_between_engines(
    engine: Engine,
) -> None:
    """Contexts with different rings and RNS bases remain independent."""

    other_engine = Engine(Preset.slots16384_scale40_levels16)
    try:
        other_engine.encrypt_message(_message(other_engine))
        message = _message(engine)
        ciphertext = engine.encrypt_message(message)
        _assert_decrypts_to(
            engine,
            ciphertext,
            message,
            atol=_ARITHMETIC_ATOL,
            operation="first engine after second-context initialization",
        )
    finally:
        del other_engine
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("consumed_levels", [0, 3, 6])
def test_codec_encrypt_decrypt_and_convenience_paths_are_correct(
    engine: Engine,
    consumed_levels: int,
) -> None:
    """Cover encode/decode, lazy plaintext, encrypt/decrypt and encrypt_message."""

    message = _message(engine)

    eager = engine.encode(
        message, basis=engine.parameters.chain[-1 - (consumed_levels)]
    )
    assert (
        eager.is_integer_coefficients
        and (
            len(engine.parameters.chain)
            - 1
            - engine.parameters.chain.level(eager.prime_ids)
        )
        == consumed_levels
    )
    _assert_array_close(
        engine.decode(eager),
        message,
        atol=_CODEC_ATOL,
        operation=f"encode/decode at consumed_levels {consumed_levels}",
    )

    lazy = engine.plaintext(
        message, basis=engine.parameters.chain[-1 - (consumed_levels)]
    )
    assert lazy.is_slots
    encrypted = engine.encrypt(lazy, engine.public_key)
    # Consuming operations materialize the required encoded state without
    # changing the caller-owned slots Plaintext.
    assert lazy.is_slots
    _assert_decrypts_to(
        engine,
        encrypted,
        message,
        atol=_CODEC_ATOL,
        operation=f"plaintext/encrypt/decrypt_message at consumed_levels {consumed_levels}",
    )

    decrypted_plaintext = engine.decrypt(encrypted, engine.secret_key)
    assert isinstance(decrypted_plaintext, Plaintext)
    assert decrypted_plaintext.is_approximate_coefficients
    assert decrypted_plaintext.data is not None
    assert decrypted_plaintext.data.dtype == torch.float64
    _assert_array_close(
        engine.decode(decrypted_plaintext),
        message,
        atol=_CODEC_ATOL,
        operation=f"decrypt/decode at consumed_levels {consumed_levels}",
    )

    convenience = engine.encrypt_message(
        message,
        engine.public_key,
        basis=engine.parameters.chain[-1 - (consumed_levels)],
    )
    _assert_decrypts_to(
        engine,
        convenience,
        message,
        atol=_CODEC_ATOL,
        operation=f"encrypt_message/decrypt_message at consumed_levels {consumed_levels}",
    )


@pytest.mark.gpu
def test_coefficients_wider_than_scale_prime_use_exact_rns_lift() -> None:
    """An integer coefficient may exceed every active modulus."""

    with torch.device("cuda:0"):
        engine = Engine(Preset.slots8192_scale40_levels7)
        message = torch.full((32,), 2.0e8, dtype=torch.float64)

        convenience = engine.decrypt_message(
            engine.encrypt_message(message, scale=2.0**40),
            is_real=True,
        )[: message.numel()]
        plaintext = engine.encode(message, scale=2.0**40)
        composed = engine.decode(
            engine.decrypt(engine.encrypt(plaintext)),
            is_real=True,
        )[: message.numel()]
        operation_ready = engine.prepare_plaintext_for_addition(
            engine.encode(message, scale=2.0**40)
        )
        operation_ready_data = operation_ready.data
        plaintext_data = plaintext.data
        assert operation_ready_data is not None
        assert plaintext_data is not None
        standard_rns = operation_ready_data.clone()
        engine.rns_context("cuda:0").from_montgomery_(standard_rns)
        active_moduli = torch.tensor(
            engine.parameters.moduli_of(engine.parameters.chain[-1]),
            dtype=torch.int64,
            device=plaintext_data.device,
        ).view(-1, 1)
        # The coefficients lie below 2^63 and convert to int64 without rounding.
        coefficients = plaintext_data.to(torch.int64)
        standard_rns = standard_rns.to(torch.int64)
        # Standard residues may lie in the lazy range [0, 2q). The two
        # independent stochastic-rounding calls can differ by one integer.
        assert bool(
            ((standard_rns >= 0) & (standard_rns < 2 * active_moduli)).all()
        )
        difference = torch.remainder(
            standard_rns - coefficients.unsqueeze(-2) + 1, active_moduli
        )
        assert int(difference.max()) <= 2

        _assert_array_close(
            convenience,
            message,
            atol=5e-6,
            operation="RNS convenience roundtrip",
        )
        _assert_array_close(
            composed,
            message,
            atol=5e-6,
            operation="RNS composed roundtrip",
        )


def test_ntt_and_coefficient_state_round_trips_are_correct(
    engine: Engine,
) -> None:
    """Cover functional and in-place coefficient/NTT state transitions."""

    message = _message(engine)
    source = engine.encrypt_message(message)

    ntt = engine.coefficient_domain_to_ntt_domain(source)
    assert ntt is not source
    assert (
        source.is_coefficient_domain
        and source.residue_representation == "standard"
    )
    assert ntt.is_ntt_domain and ntt.residue_representation == "montgomery"
    round_trip = engine.ntt_domain_to_coefficient_domain(ntt)
    assert round_trip.limb_count == source.limb_count
    assert round_trip.prime_ids == source.prime_ids
    assert round_trip.modulus_basis == source.modulus_basis
    assert round_trip.prime_ids == source.prime_ids
    assert round_trip.scale == source.scale
    _assert_decrypts_to(
        engine,
        round_trip,
        message,
        atol=_ARITHMETIC_ATOL,
        operation="coefficient_domain_to_ntt_domain/ntt_domain_to_coefficient_domain",
    )

    inplace = source.clone()
    assert engine.coefficient_domain_to_ntt_domain_(inplace) is inplace
    assert (
        inplace.is_ntt_domain and inplace.residue_representation == "montgomery"
    )
    assert engine.ntt_domain_to_coefficient_domain_(inplace) is inplace
    assert (
        inplace.is_coefficient_domain
        and inplace.residue_representation == "standard"
    )
    _assert_decrypts_to(
        engine,
        inplace,
        message,
        atol=_ARITHMETIC_ATOL,
        operation="coefficient_domain_to_ntt_domain_/ntt_domain_to_coefficient_domain_",
    )


def test_ciphertext_linear_arithmetic_and_encrypted_zero_are_correct(
    engine: Engine,
) -> None:
    """Cover functional/in-place linear arithmetic and encrypted zero."""

    left_message = _message(engine)
    right_message = _other_message(engine)
    left = engine.encrypt_message(left_message)
    right = engine.encrypt_message(right_message)

    _assert_decrypts_to(
        engine,
        engine.add(left, right),
        left_message + right_message,
        atol=_ARITHMETIC_ATOL,
        operation="add",
    )
    _assert_decrypts_to(
        engine,
        engine.subtract(left, right),
        left_message - right_message,
        atol=_ARITHMETIC_ATOL,
        operation="subtract",
    )

    batched_left = engine.encrypt_message(torch.stack((left_message,) * 3))
    batched_right = engine.encrypt_message(torch.stack((right_message,) * 3))
    strided_right = batched_right.with_data(
        batched_right.data.permute(1, 0, 2, 3).contiguous().permute(1, 0, 2, 3)
    )
    assert not strided_right.data.is_contiguous()
    _assert_decrypts_to(
        engine,
        engine.add(batched_left, strided_right),
        torch.stack((left_message + right_message,) * 3),
        atol=_ARITHMETIC_ATOL,
        operation="add with a component-collapsible strided view",
    )

    added_inplace = left.clone()
    assert engine.add_(added_inplace, right) is added_inplace
    _assert_decrypts_to(
        engine,
        added_inplace,
        left_message + right_message,
        atol=_ARITHMETIC_ATOL,
        operation="add_",
    )

    subtracted_inplace = left.clone()
    assert engine.subtract_(subtracted_inplace, right) is subtracted_inplace
    _assert_decrypts_to(
        engine,
        subtracted_inplace,
        left_message - right_message,
        atol=_ARITHMETIC_ATOL,
        operation="subtract_",
    )
    _assert_decrypts_to(
        engine,
        engine.sum_ciphertexts([left, right, left]),
        2 * left_message + right_message,
        atol=_ARITHMETIC_ATOL,
        operation="sum_ciphertexts",
    )
    negated = engine.negate(left)
    _assert_decrypts_to(
        engine,
        negated,
        -left_message,
        atol=_ARITHMETIC_ATOL,
        operation="negate",
    )

    inplace = left.clone()
    assert engine.negate_(inplace) is inplace
    for candidate in (negated, inplace):
        for row, prime_id in enumerate(candidate.prime_ids):
            modulus = engine.parameters.primes[prime_id]
            assert torch.all(candidate.data[..., row, :] >= 0)
            assert torch.all(candidate.data[..., row, :] < modulus)
    _assert_decrypts_to(
        engine,
        inplace,
        -left_message,
        atol=_ARITHMETIC_ATOL,
        operation="negate_",
    )

    encrypted_zero = engine.encrypt_zero_like(left, engine.public_key)
    _assert_decrypts_to(
        engine,
        encrypted_zero,
        torch.zeros_like(left_message),
        atol=_CODEC_ATOL,
        operation="encrypt_zero_like",
    )


def test_plaintext_arithmetic_and_plaintext_zero_are_correct(
    engine: Engine,
) -> None:
    """Cover add_plaintext/multiply_plaintext, their in-place forms, and constructed plaintext zero."""

    message = _message(engine)
    addend_message = torch.full((engine.num_slots,), 0.125, dtype=torch.float64)
    factor_message = torch.full((engine.num_slots,), 1.5, dtype=torch.float64)
    source = engine.encrypt_message(message)
    addend = engine.prepare_plaintext_for_addition(
        engine.encode(addend_message, basis=source.prime_ids)
    )
    factor = engine.prepare_plaintext_for_multiplication(
        engine.encode(factor_message, basis=source.prime_ids)
    )

    added = engine.add_plaintext(source, addend)
    _assert_decrypts_to(
        engine,
        added,
        message + addend_message,
        atol=_ARITHMETIC_ATOL,
        operation="add_plaintext",
    )

    added_inplace = source.clone()
    component_storage = (
        added_inplace.c0.data_ptr(),
        added_inplace.c1.data_ptr(),
    )
    assert engine.add_plaintext_(added_inplace, addend) is added_inplace
    assert (
        added_inplace.c0.data_ptr(),
        added_inplace.c1.data_ptr(),
    ) == component_storage
    _assert_decrypts_to(
        engine,
        added_inplace,
        message + addend_message,
        atol=_ARITHMETIC_ATOL,
        operation="add_plaintext_",
    )

    source_ntt = engine.coefficient_domain_to_ntt_domain(source)
    multiplied = engine.multiply_plaintext(source_ntt, factor)
    assert multiplied.prime_ids == source.prime_ids
    assert multiplied.polynomial_domain == "ntt"
    assert multiplied.residue_representation == "montgomery"
    multiplied = engine.rescale(
        engine.ntt_domain_to_coefficient_domain(multiplied)
    )
    _assert_decrypts_to(
        engine,
        multiplied,
        message * factor_message,
        atol=_MULTIPLICATION_ATOL,
        operation="multiply_plaintext followed by explicit rescale",
    )

    multiplied_inplace = source_ntt.clone()
    assert (
        engine.multiply_plaintext_(multiplied_inplace, factor)
        is multiplied_inplace
    )
    assert multiplied_inplace.prime_ids == source.prime_ids
    engine.ntt_domain_to_coefficient_domain_(multiplied_inplace)
    engine.rescale_(multiplied_inplace)
    _assert_decrypts_to(
        engine,
        multiplied_inplace,
        message * factor_message,
        atol=_MULTIPLICATION_ATOL,
        operation="multiply_plaintext_ followed by explicit rescale_to_next_consumed_levels_",
    )

    encoded_zero = engine.zero_plaintext_like(addend)
    assert encoded_zero.representation == addend.representation
    assert encoded_zero.polynomial_domain == addend.polynomial_domain
    assert encoded_zero.modulus_basis == addend.modulus_basis
    _assert_decrypts_to(
        engine,
        engine.add_plaintext(source, encoded_zero),
        message,
        atol=_ARITHMETIC_ATOL,
        operation="zero_plaintext_like(RNS coefficient state)",
    )
    lazy_zero = engine.zero_plaintext_like(
        engine.plaintext(addend_message, basis=source.prime_ids)
    )
    assert lazy_zero.is_slots
    _assert_array_close(
        engine.decode(lazy_zero),
        torch.zeros_like(addend_message),
        atol=_CODEC_ATOL,
        operation="zero_plaintext_like(lazy)",
    )


def test_multiply_and_relinearize_pipeline_is_correct(
    engine: Engine,
) -> None:
    """Check the direct-CKKS multiply, relinearize, rescale pipeline.

    Fresh operands enter multiplication at the ordinary CKKS scale.  Their
    product carries the pending square scale and is rescaled only after
    relinearization.
    """

    left_message = _message(engine)
    right_message = _other_message(engine)
    expected = left_message * right_message

    left = engine.coefficient_domain_to_ntt_domain(
        engine.encrypt_message(left_message)
    )
    right = engine.coefficient_domain_to_ntt_domain(
        engine.encrypt_message(right_message)
    )
    triplet = engine.multiply(left, right)
    assert triplet.component_count == 3
    assert (
        triplet.is_ntt_domain and triplet.residue_representation == "montgomery"
    )

    relinearized = engine.relinearize(triplet, engine.relinearization_key)
    assert relinearized.component_count == 2
    assert (
        relinearized.is_coefficient_domain
        and relinearized.residue_representation == "standard"
    )
    rescaled = engine.rescale(relinearized)
    _assert_decrypts_to(
        engine,
        rescaled,
        expected,
        atol=_MULTIPLICATION_ATOL,
        operation="multiply/relinearize/rescale",
    )


def test_plaintext_addition_at_product_scale_before_rescale(
    engine: Engine,
) -> None:
    """A plaintext encoded at the product scale is added before the rescale."""

    left_message = _message(engine)
    right_message = _other_message(engine)
    addend = _other_message(engine).conj()
    relinearized = engine.relinearize(
        engine.multiply(
            engine.coefficient_domain_to_ntt_domain(
                engine.encrypt_message(left_message)
            ),
            engine.coefficient_domain_to_ntt_domain(
                engine.encrypt_message(right_message)
            ),
        )
    )
    # The product scale is near 2^80, so the encoded coefficients exceed 2^63.
    assert relinearized.scale > 2.0**79
    plaintext = engine.prepare_plaintext_for_addition(
        engine.encode(
            addend, basis=relinearized.prime_ids, scale=relinearized.scale
        )
    )
    _assert_decrypts_to(
        engine,
        engine.rescale(engine.add_plaintext(relinearized, plaintext)),
        left_message * right_message + addend,
        atol=_MULTIPLICATION_ATOL,
        operation="product-scale plaintext addition",
    )


def test_multiply_matches_reference_component_convolution(
    engine: Engine,
) -> None:
    left = engine.coefficient_domain_to_ntt_domain(
        engine.encrypt_message(_message(engine))
    )
    right = engine.coefficient_domain_to_ntt_domain(
        engine.encrypt_message(_other_message(engine))
    )
    left_before = left.data.clone()
    right_before = right.data.clone()
    rns_context = engine.rns_context(left.data.device)
    d0 = rns_context.montgomery_mul(left.c0, right.c0, prime_ids=left.prime_ids)
    cross01 = rns_context.montgomery_mul(
        left.c0, right.c1, prime_ids=left.prime_ids
    )
    cross10 = rns_context.montgomery_mul(
        left.c1, right.c0, prime_ids=left.prime_ids
    )
    d1 = rns_context.add_lazy(cross01, cross10, prime_ids=left.prime_ids)
    d2 = rns_context.montgomery_mul(left.c1, right.c1, prime_ids=left.prime_ids)

    actual = engine.multiply(left, right)

    assert torch.equal(actual.data, torch.stack((d0, d1, d2)))
    assert torch.equal(left.data, left_before)
    assert torch.equal(right.data, right_before)
    assert actual.data.data_ptr() not in {
        left.data.data_ptr(),
        right.data.data_ptr(),
    }
    assert actual.component_count == 3
    assert actual.prime_ids == left.prime_ids
    assert actual.scale == left.scale * right.scale
    assert actual.prime_ids == left.prime_ids
    assert actual.polynomial_domain == "ntt"
    assert actual.residue_representation == "montgomery"


def test_multiply_rejects_coefficient_domain_inputs(engine: Engine) -> None:
    coefficient = engine.encrypt_message(_message(engine))
    ntt = engine.coefficient_domain_to_ntt_domain(coefficient)

    for left, right in ((coefficient, ntt), (ntt, coefficient)):
        with pytest.raises(ValueError, match="NTT/Montgomery"):
            engine.multiply(left, right)


def test_additive_operations_reject_mismatched_operand_state(
    engine: Engine,
) -> None:
    value = engine.encrypt_message(
        _message(engine), basis=engine.parameters.chain[-2]
    )
    rescaled = engine.reinterpret_at_scale(value, 2 * value.scale)
    deeper = engine.mod_switch(value, engine.parameters.chain[-3])
    plaintext = engine.prepare_plaintext_for_addition(
        engine.encode(
            _message(engine),
            basis=engine.parameters.chain[-2],
            scale=2 * value.scale,
        )
    )

    for operation in (engine.add, engine.subtract):
        with pytest.raises(ScaleMismatchError):
            operation(value, rescaled)
        with pytest.raises(StateError, match="prime_ids"):
            operation(value, deeper)
    with pytest.raises(ScaleMismatchError):
        engine.add_plaintext(value, plaintext)
    with pytest.raises(ScaleMismatchError):
        engine.sum_ciphertexts([value, value, rescaled])


@pytest.mark.gpu
def test_final_legal_consumed_levels_remains_decryptable() -> None:
    """A short chain must support decryption at its last legal consumed_levels."""

    with torch.device("cuda:0"):
        base_parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)
        engine = Engine(
            assemble_chain(
                ring=Ring(
                    logN=base_parameters.ring.logN,
                    enforce_security_budget=False,
                ),
                rescales=(40,) * 2,
                terminal=40,
                auxiliary=(1, 60),
                scale=2.0**40,
            ),
        )
        try:
            message = torch.linspace(
                -0.01,
                0.01,
                engine.num_slots,
                dtype=torch.float64,
            )
            first = engine.coefficient_domain_to_ntt_domain(
                engine.encrypt_message(
                    message, basis=engine.parameters.chain[-1]
                )
            )
            second = engine.coefficient_domain_to_ntt_domain(
                engine.encrypt_message(
                    message, basis=engine.parameters.chain[-1]
                )
            )
            product = engine.rescale(
                engine.relinearize(engine.multiply(first, second))
            )
            product = engine.coefficient_domain_to_ntt_domain(product)
            third = engine.coefficient_domain_to_ntt_domain(
                engine.encrypt_message(
                    message, basis=engine.parameters.chain[-2]
                )
            )
            final_product = engine.rescale(
                engine.relinearize(engine.multiply(product, third))
            )

            assert (
                len(engine.parameters.chain)
                - 1
                - engine.parameters.chain.level(final_product.prime_ids)
            ) == (len(engine.parameters.chain) - 1)
            _assert_decrypts_to(
                engine,
                final_product,
                message**3,
                atol=_MULTIPLICATION_ATOL,
                operation="decryption at final legal consumed_levels",
            )
            with pytest.raises(ChainEndError):
                engine.rescale(final_product)
        finally:
            del engine
            gc.collect()
            torch.cuda.empty_cache()


def test_explicit_key_switch_changes_key_without_changing_message(
    engine: Engine,
) -> None:
    """Exercise decomposition, ModUp, key-digit accumulation, and ModDown."""

    message = _message(engine)
    source_secret_key = engine.create_secret_key()
    destination_secret_key = engine.create_secret_key()
    source_public_key = engine.create_public_key(source_secret_key)
    switching_key = engine.create_key_switch_key(
        source_secret_key,
        destination_secret_key,
    )
    key_data_ref = weakref.ref(switching_key.data)

    for consumed_levels in (0, 3):
        source = engine.encrypt_message(
            message,
            source_public_key,
            basis=engine.parameters.chain[-1 - (consumed_levels)],
        )
        switched = engine.switch_key(source, switching_key)
        _assert_decrypts_to(
            engine,
            switched,
            message,
            atol=_KEYSWITCH_ATOL,
            operation=f"switch_key at consumed_levels {consumed_levels}",
            secret_key=destination_secret_key,
        )

    # Applying a provided key must not leave hidden engine-owned views that
    # retain its GPU storage after the caller releases the key.
    del switching_key
    gc.collect()
    assert key_data_ref() is None


@pytest.mark.gpu
def test_explicit_key_installation_drives_correct_operations() -> None:
    """Installed public, relinearization, and rotation keys are operational."""

    with torch.device("cuda:0"):
        engine = Engine(
            Preset.slots8192_scale40_levels7,
            allow_automatic_key_generation=False,
        )
        try:
            with pytest.raises(RuntimeError, match="generation is disabled"):
                _ = engine.secret_key

            secret_key = engine.create_secret_key()
            public_key = engine.create_public_key(secret_key)
            relinearization_key = engine.create_relinearization_key(secret_key)
            rotation_key = engine.create_rotation_key(1, secret_key)

            engine.set_secret_key(secret_key)
            engine.set_public_key(public_key)
            engine.keys.update((relinearization_key, rotation_key))

            assert engine.secret_key is secret_key
            assert engine.public_key is public_key
            assert engine.relinearization_key is relinearization_key
            assert engine.keys.rotation(1) is rotation_key
            assert engine.rotation_key(1) is rotation_key

            message = _message(engine, complex_values=False)
            source = engine.encrypt_message(message)
            _assert_decrypts_to(
                engine,
                source,
                message,
                atol=_CODEC_ATOL,
                operation="installed public/secret keys",
            )

            prepared = engine.coefficient_domain_to_ntt_domain(source)
            squared = engine.rescale(
                engine.relinearize(engine.multiply(prepared, prepared))
            )
            _assert_decrypts_to(
                engine,
                squared,
                message.square(),
                atol=_MULTIPLICATION_ATOL,
                operation="installed relinearization key",
            )

            rotated = engine.rotate_by_step(source, 1)
            assert isinstance(rotated, Ciphertext)
            _assert_decrypts_to(
                engine,
                rotated,
                torch.roll(message, shifts=1),
                atol=_KEYSWITCH_ATOL,
                operation="installed rotation key",
            )
        finally:
            del engine
            gc.collect()
            torch.cuda.empty_cache()


def test_rotation_variants_and_hoisting_are_correct(
    engine: Engine,
) -> None:
    """Cover step-owned, key-owned, grouped, and in-place rotation APIs."""

    message = _message(engine)
    source = engine.encrypt_message(message)
    rotation_steps = [1, -1]
    for rotation_step in rotation_steps:
        engine.rotation_key(rotation_step)

    single = engine.rotate_with_key(source, engine.rotation_key(1))
    _assert_decrypts_to(
        engine,
        single,
        torch.roll(message, shifts=1),
        atol=_KEYSWITCH_ATOL,
        operation="rotate_with_key",
    )

    wrapped = engine.rotate_by_step(source, -1)
    assert isinstance(wrapped, Ciphertext)
    _assert_decrypts_to(
        engine,
        wrapped,
        torch.roll(message, shifts=-1),
        atol=_KEYSWITCH_ATOL,
        operation="rotate_by_step(-1)",
    )

    rotation_step_result = engine.rotate_by_step(source, 1)
    assert isinstance(rotation_step_result, Ciphertext)
    _assert_decrypts_to(
        engine,
        rotation_step_result,
        torch.roll(message, shifts=1),
        atol=_KEYSWITCH_ATOL,
        operation="rotate_by_step(+1)",
    )

    requested = [0, 1, -1, 1]
    expected = [
        torch.roll(message, shifts=rotation_step) for rotation_step in requested
    ]
    for use_hoisting in (False, True):
        grouped = engine.rotate_many_by_steps(
            source,
            requested,
            use_hoisting=use_hoisting,
        )
        for index, (ciphertext, reference) in enumerate(
            zip(grouped, expected, strict=True)
        ):
            _assert_decrypts_to(
                engine,
                ciphertext,
                reference,
                atol=_KEYSWITCH_ATOL,
                operation=(
                    "rotate_many_by_steps"
                    f"[{index}] (use_hoisting={use_hoisting})"
                ),
            )

    direct_keys = [engine.rotation_key(step) for step in (1, -1, 1)]
    keyed_result = engine.rotate_many_with_keys(source, direct_keys)
    for index, (ciphertext, reference) in enumerate(
        zip(keyed_result, (expected[1], expected[2], expected[3]), strict=True)
    ):
        _assert_decrypts_to(
            engine,
            ciphertext,
            reference,
            atol=_KEYSWITCH_ATOL,
            operation=f"rotate_many_with_keys[{index}]",
        )
    assert keyed_result[0] is not keyed_result[2]
    assert keyed_result[0].data.data_ptr() != keyed_result[2].data.data_ptr()

    restricted = Engine(engine.parameters, allow_automatic_key_generation=False)
    restricted.keys.add(engine.rotation_key(3))
    mixed = restricted.rotate_many_by_steps(source, [3, 6, 3, 0])
    for index, (ciphertext, rotation_step) in enumerate(
        zip(mixed, (3, 6, 3, 0), strict=True)
    ):
        _assert_decrypts_to(
            engine,
            ciphertext,
            torch.roll(message, shifts=rotation_step),
            atol=_KEYSWITCH_ATOL,
            operation=f"mixed direct/composed rotation[{index}]",
        )

    inplace = source.clone()
    assert engine.rotate_by_step_(inplace, 1) is inplace
    _assert_decrypts_to(
        engine,
        inplace,
        torch.roll(message, shifts=1),
        atol=_KEYSWITCH_ATOL,
        operation="rotate_by_step_",
    )


def test_conjugation_is_correct(engine: Engine) -> None:
    message = _message(engine)
    source = engine.encrypt_message(message)
    key = engine.create_conjugation_key(engine.secret_key)

    conjugated = engine.conjugate(source, key)
    _assert_decrypts_to(
        engine,
        conjugated,
        torch.conj(message),
        atol=_KEYSWITCH_ATOL,
        operation="conjugate",
    )


def test_real_and_imaginary_parts_are_correct(engine: Engine) -> None:
    message = _message(engine)
    source = engine.encrypt_message(message)
    real = engine.real(source, engine.create_conjugation_key(engine.secret_key))
    assert real.prime_ids == source.prime_ids
    _assert_decrypts_to(
        engine,
        real,
        message.real.to(torch.complex128),
        atol=_KEYSWITCH_ATOL,
        operation="real",
    )

    real, imaginary = engine.real_imag(
        source, engine.create_conjugation_key(engine.secret_key)
    )
    for value, expected, operation in (
        (real, message.real, "real_imag real part"),
        (imaginary, message.imag, "real_imag imaginary part"),
    ):
        assert value.prime_ids == source.prime_ids
        _assert_decrypts_to(
            engine,
            value,
            expected.to(torch.complex128),
            atol=_KEYSWITCH_ATOL,
            operation=operation,
        )


@pytest.mark.gpu
def test_cuda_rotation_keys_on_a_chain_with_60_bit_primes() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    q_moduli = (
        1099510054913,
        1099515691009,
        1099508121601,
        1152921504606748673,
    )
    parameters = CkksParameters.suffix_chain(
        ring=Ring(logN=14),
        groups=tuple((q,) for q in q_moduli),
        auxiliary=(1152921504606683137,),
        scale=float(1 << 40),
    )
    with torch.device("cuda:0"):
        engine = Engine(parameters, rng_seed=1)
        secret_key = engine.create_secret_key()
        message = torch.linspace(
            -0.5, 0.5, engine.num_slots, dtype=torch.float64
        )
        ciphertext = engine.encrypt_message(
            message, engine.create_public_key(secret_key)
        )
        for step in (1, 2, 3, -2):
            rotated = engine.rotate_with_key(
                ciphertext,
                engine.create_rotation_key(
                    step, secret_key, p_prime_ids=(len(q_moduli),)
                ),
            )
            decoded = engine.decrypt_message(
                rotated, secret_key, is_real=True
            ).cpu()
            torch.testing.assert_close(
                decoded,
                torch.roll(message.cpu(), step),
                rtol=0,
                atol=_KEYSWITCH_ATOL,
            )

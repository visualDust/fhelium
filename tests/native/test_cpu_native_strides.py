"""CPU native kernels preserve logical strides of auxiliary tensors."""

from __future__ import annotations

import pytest
import torch

from fhelium import Ring, assemble_chain
from fhelium import CkksParameters, Preset
from fhelium.backend.rns.tables import moddown_inverse_tables
from fhelium.eager import Engine
from fhelium.native.wrapper import ckks_ops, ntt_ops, rns_ops


def _gap_last_axis(tensor: torch.Tensor) -> torch.Tensor:
    """Return an equal view whose final logical axis has stride two."""

    shape = (*tensor.shape[:-1], tensor.size(-1) * 2)
    storage = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
    view = storage[..., ::2]
    view.copy_(tensor)
    assert torch.equal(view, tensor)
    assert view.stride(-1) == 2
    return view


def _transpose_layout(tensor: torch.Tensor) -> torch.Tensor:
    """Return an equal rank-two non-overlapping-dense transposed layout."""

    assert tensor.ndim == 2
    view = tensor.mT.contiguous().mT
    assert torch.equal(view, tensor)
    assert not view.is_contiguous()
    return view


def _cpu_engine(*, p_count: int = 2) -> Engine:
    parameters = _small_parameters(p_count=p_count, max_consumed_levels=0)
    return Engine(parameters, allow_automatic_key_generation=False)


def _small_parameters(
    *, p_count: int, max_consumed_levels: int, narrow: bool = False
) -> CkksParameters:
    return assemble_chain(
        ring=Ring(logN=12, enforce_security_budget=False),
        rescales=(25 if narrow else 30,) * (max_consumed_levels + 1),
        terminal=25 if narrow else 30,
        auxiliary=(p_count, 28 if narrow else 60),
        scale=2.0 ** (25 if narrow else 30),
        prime_logN=17,
    )


def test_cpu_rns_and_ckks_vector_and_parameter_strides() -> None:
    engine = _cpu_engine()
    parameters = (
        engine.rns_context("cpu")
        .basis_parameters(engine.parameters.chain[-1], include_p=True)
        .native_parameters[:8, :3]
    )
    strided_parameters = _transpose_layout(parameters)
    moduli = engine.parameters.primes[:3]
    generator = torch.Generator().manual_seed(20260814)
    residues = torch.stack(
        [
            torch.randint(
                0,
                modulus,
                (2, 64),
                dtype=engine.rns_context("cpu").dtype,
                generator=generator,
            )
            for modulus in moduli
        ],
        dim=1,
    )
    row_scalars = torch.tensor(
        [17, 19, 23], dtype=engine.rns_context("cpu").dtype
    )

    expected = rns_ops.montgomery_mul_row_scalars_standard(
        residues, row_scalars, parameters
    )
    actual = rns_ops.montgomery_mul_row_scalars_standard(
        residues,
        _gap_last_axis(row_scalars),
        strided_parameters,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    rhs = torch.flip(residues, dims=(-1,))
    expected = rns_ops.add_lazy_with_twice_modulus(residues, rhs, parameters[0])
    actual = rns_ops.add_lazy_with_twice_modulus(
        residues, rhs, _gap_last_axis(parameters[0])
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    lhs_components = torch.stack((residues, torch.roll(residues, 1, -1)))
    rhs_components = torch.stack((rhs, torch.roll(rhs, 3, -1)))
    d0 = rns_ops.montgomery_mul(
        lhs_components[0], rhs_components[0], parameters
    )
    cross01 = rns_ops.montgomery_mul(
        lhs_components[0], rhs_components[1], parameters
    )
    cross10 = rns_ops.montgomery_mul(
        lhs_components[1], rhs_components[0], parameters
    )
    d1 = rns_ops.add_lazy(cross01, cross10, parameters)
    d2 = rns_ops.montgomery_mul(
        lhs_components[1], rhs_components[1], parameters
    )
    expected_product = torch.stack((d0, d1, d2))
    actual_product = ckks_ops.multiply_two_component_ntt_montgomery(
        _gap_last_axis(lhs_components),
        _gap_last_axis(rhs_components),
        strided_parameters,
    )
    torch.testing.assert_close(actual_product, expected_product, rtol=0, atol=0)

    source_indices = torch.arange(63, -1, -1, dtype=torch.int32)
    source_sign = torch.where(
        torch.arange(64) % 3 == 0,
        torch.tensor(-1, dtype=torch.int8),
        torch.tensor(1, dtype=torch.int8),
    )
    expected = ckks_ops.apply_coefficient_galois_automorphism(
        residues,
        source_indices,
        source_sign,
        parameters[0],
    )
    actual = ckks_ops.apply_coefficient_galois_automorphism(
        residues,
        _gap_last_axis(source_indices),
        _gap_last_axis(source_sign),
        _gap_last_axis(parameters[0]),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    expected = ckks_ops.apply_ntt_galois_automorphism(residues, source_indices)
    actual = ckks_ops.apply_ntt_galois_automorphism(
        residues, _gap_last_axis(source_indices)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cpu_mixed_radix_auxiliary_strides() -> None:
    engine = _cpu_engine()
    parameters = (
        engine.rns_context("cpu")
        .basis_parameters(engine.parameters.chain[-1], include_p=True)
        .native_parameters[:8, :3]
    )
    generator = torch.Generator().manual_seed(20260815)
    source = torch.stack(
        [
            torch.randint(
                0,
                modulus,
                (2, 32),
                dtype=engine.rns_context("cpu").dtype,
                generator=generator,
            )
            for modulus in engine.parameters.primes[:3]
        ],
        dim=1,
    )
    normalizers = torch.tensor([41, 43], dtype=engine.rns_context("cpu").dtype)
    propagation = torch.tensor(
        [[0, 47, 53], [0, 0, 59]], dtype=engine.rns_context("cpu").dtype
    )
    reduction_vectors = tuple(parameters[row] for row in (1, 2, 3, 4))

    expected = rns_ops.mixed_radix_decompose(
        source,
        normalizers,
        propagation,
        *reduction_vectors,
    )
    actual = rns_ops.mixed_radix_decompose(
        source,
        _gap_last_axis(normalizers),
        _transpose_layout(propagation),
        *(_gap_last_axis(vector) for vector in reduction_vectors),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    extension_coefficients = torch.tensor(
        [[61, 67, 71], [73, 79, 83]], dtype=engine.rns_context("cpu").dtype
    )
    expected_extended = rns_ops.mixed_radix_basis_extend_to_montgomery(
        expected,
        extension_coefficients,
        parameters,
        3,
    )
    actual_extended = rns_ops.mixed_radix_basis_extend_to_montgomery(
        expected,
        _transpose_layout(extension_coefficients),
        _transpose_layout(parameters),
        3,
    )
    torch.testing.assert_close(
        actual_extended, expected_extended, rtol=0, atol=0
    )


def test_cpu_indexed_ntt_auxiliary_strides() -> None:
    engine = _cpu_engine(p_count=1)
    tables = engine.ntt_context("cpu").ntt_tables
    rns_params = engine.rns_context("cpu").rns_parameter_tensor
    generator = torch.Generator().manual_seed(20260816)
    residues = torch.stack(
        [
            torch.randint(
                0,
                modulus,
                (engine.parameters.ring.N,),
                dtype=engine.rns_context("cpu").dtype,
                generator=generator,
            )
            for modulus in engine.parameters.primes
        ]
    )

    expected = ntt_ops.forward_ntt_to_montgomery_indexed(
        residues,
        tables.forward_even_indices,
        tables.forward_odd_indices,
        tables.forward_twiddles,
        rns_params,
    )
    actual = ntt_ops.forward_ntt_to_montgomery_indexed(
        residues,
        _gap_last_axis(tables.forward_even_indices),
        _gap_last_axis(tables.forward_odd_indices),
        _gap_last_axis(tables.forward_twiddles),
        _transpose_layout(rns_params),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
def test_transpose_strides_preserve_cpu_cuda_native_semantics() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    engine = _cpu_engine(p_count=1)
    tables = engine.ntt_context("cpu").ntt_tables
    rns_params = engine.rns_context("cpu").rns_parameter_tensor
    generator = torch.Generator().manual_seed(20260818)
    residues = torch.stack(
        [
            torch.randint(
                0,
                modulus,
                (engine.parameters.ring.N,),
                dtype=engine.rns_context("cpu").dtype,
                generator=generator,
            )
            for modulus in engine.parameters.primes
        ]
    )
    even = _transpose_layout(tables.forward_even_indices)
    odd = _transpose_layout(tables.forward_odd_indices)
    parameters = _transpose_layout(rns_params)
    cuda_even = even.cuda()
    cuda_odd = odd.cuda()
    cuda_parameters = parameters.cuda()
    assert cuda_even.stride() == even.stride()
    assert cuda_odd.stride() == odd.stride()
    assert cuda_parameters.stride() == parameters.stride()

    cpu_result = ntt_ops.forward_ntt_to_montgomery_indexed(
        residues,
        even,
        odd,
        tables.forward_twiddles,
        parameters,
    )
    cuda_result = ntt_ops.forward_ntt_to_montgomery_indexed(
        residues.cuda(),
        cuda_even,
        cuda_odd,
        tables.forward_twiddles.cuda(),
        cuda_parameters,
    ).cpu()
    moduli = torch.tensor(engine.parameters.primes)[:, None]
    torch.testing.assert_close(
        torch.remainder(cuda_result, moduli),
        torch.remainder(cpu_result, moduli),
        rtol=0,
        atol=0,
    )


@pytest.mark.gpu
def test_cpu_created_values_remain_valid_after_cuda_transfer() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    cpu_engine = Engine(
        Preset.slots8192_scale40_levels7, rng_seed=911, rng_nonce=4
    )
    secret_key = cpu_engine.create_secret_key(device="cpu")
    public_key = cpu_engine.create_public_key(secret_key, device="cpu")
    message = torch.linspace(-0.01, 0.01, 64, dtype=torch.float64).to(
        torch.complex128
    )
    ciphertext = cpu_engine.encrypt_message(message, public_key)
    cpu_plaintext = cpu_engine.decrypt(ciphertext, secret_key)

    cuda_engine = Engine(
        Preset.slots8192_scale40_levels7,
        allow_automatic_key_generation=False,
    )
    cuda_ciphertext = ciphertext.to("cuda:0")
    cuda_secret_key = secret_key.to("cuda:0")
    cuda_plaintext = cuda_engine.decrypt(cuda_ciphertext, cuda_secret_key).to(
        "cpu"
    )
    torch.testing.assert_close(
        cuda_plaintext.data, cpu_plaintext.data, rtol=0, atol=0
    )

    cpu_ntt = cpu_engine.coefficient_domain_to_ntt_domain(ciphertext)
    cuda_coefficients = cuda_engine.ntt_domain_to_coefficient_domain(
        cpu_ntt.to("cuda:0")
    )
    moduli = torch.tensor(
        cpu_engine.parameters.moduli_of(cpu_engine.parameters.chain[-1]),
        dtype=ciphertext.data.dtype,
    )[:, None]
    for component in range(ciphertext.data.size(0)):
        torch.testing.assert_close(
            torch.remainder(
                cuda_coefficients.data[component].cpu()
                - ciphertext.data[component],
                moduli,
            ),
            torch.zeros_like(ciphertext.data[component]),
            rtol=0,
            atol=0,
        )


def _moddown_reference(
    q_residues: torch.Tensor,
    p_residues: torch.Tensor,
    inverse_montgomery: torch.Tensor,
    moduli: tuple[int, ...],
    *,
    montgomery_radix: int,
) -> torch.Tensor:
    """Evaluate sequential P ModDown with Python integers."""

    q_count = q_residues.size(-2)
    p_count = p_residues.size(-2)
    coefficients = q_residues.size(-1)
    result = torch.empty_like(q_residues)
    for batch in range(q_residues.size(0)):
        for coefficient in range(coefficients):
            p_chain = [
                int(p_residues[batch, row, coefficient])
                for row in range(p_count)
            ]
            for row in range(p_count - 2, -1, -1):
                modulus = moduli[q_count + row]
                value = p_chain[row]
                radix_inverse = pow(montgomery_radix, -1, modulus)
                for lower in range(p_count - 1, row, -1):
                    inverse = (
                        int(
                            inverse_montgomery[
                                p_count - lower - 1, q_count + row
                            ]
                        )
                        * radix_inverse
                        % modulus
                    )
                    value = (value - p_chain[lower]) * inverse % modulus
                p_chain[row] = value

            for row in range(q_count):
                modulus = moduli[row]
                radix_inverse = pow(montgomery_radix, -1, modulus)
                value = int(q_residues[batch, row, coefficient])
                for p_row in range(p_count - 1, -1, -1):
                    inverse = (
                        int(inverse_montgomery[p_count - p_row - 1, row])
                        * radix_inverse
                        % modulus
                    )
                    value = (value - p_chain[p_row]) * inverse % modulus
                result[batch, row, coefficient] = value
    return result


def test_cpu_keyswitch_moddown_supports_more_than_eight_p_rows_and_strides() -> (
    None
):
    engine = _cpu_engine(p_count=9)
    q_moduli = engine.parameters.moduli_of(engine.parameters.chain[-1])
    p_moduli = engine.parameters.moduli_of(engine.parameters.spare_prime_ids)
    generator = torch.Generator().manual_seed(20260817)
    q_residues = torch.stack(
        [
            torch.randint(
                0,
                modulus,
                (7,),
                dtype=engine.rns_context("cpu").dtype,
                generator=generator,
            )
            for modulus in q_moduli
        ]
    ).unsqueeze(0)
    p_residues = torch.stack(
        [
            torch.randint(
                0,
                modulus,
                (7,),
                dtype=engine.rns_context("cpu").dtype,
                generator=generator,
            )
            for modulus in p_moduli
        ]
    ).unsqueeze(0)
    inverse = moddown_inverse_tables(engine.rns_context("cpu"))[-1]
    parameters = (
        engine.rns_context("cpu")
        .basis_parameters(engine.parameters.chain[-1], include_p=True)
        .native_parameters
    )

    expected = _moddown_reference(
        q_residues,
        p_residues,
        inverse,
        tuple(engine.parameters.primes),
        montgomery_radix=engine.rns_context("cpu").montgomery_parameters.R,
    )
    actual = ckks_ops.keyswitch_moddown_qp_to_q(
        q_residues,
        p_residues,
        _transpose_layout(inverse),
        _transpose_layout(parameters),
        rounding="floor",
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "configuration",
    [
        _small_parameters(p_count=1, max_consumed_levels=2),
        Preset.slots16384_scale30_levels22,
        _small_parameters(p_count=2, max_consumed_levels=2, narrow=True),
        _small_parameters(p_count=4, max_consumed_levels=2),
        _small_parameters(p_count=6, max_consumed_levels=2),
    ],
    ids=[
        "custom-p1",
        "production-p2",
        "int32-p2",
        "custom-p4",
        "custom-p6",
    ],
)
def test_cuda_multistep_moddown_matches_integer_reference(
    configuration: Preset | CkksParameters,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    engine = Engine(configuration, allow_automatic_key_generation=False)
    key_switch_consumed_levels_count = len(
        moddown_inverse_tables(engine.rns_context("cpu"))
    )
    consumption_counts = sorted(
        {
            0,
            key_switch_consumed_levels_count // 2,
            key_switch_consumed_levels_count - 1,
        }
    )
    p_count = len(engine.parameters.spare_prime_ids)
    for consumed_levels in consumption_counts:
        generator = torch.Generator().manual_seed(20260819 + consumed_levels)
        basis = engine.rns_context("cpu").basis_parameters(
            engine.parameters.chain[-1 - (consumed_levels)], include_p=True
        )
        q_moduli = basis.moduli[:-p_count]
        p_moduli = basis.moduli[-p_count:]
        q_residues = torch.stack(
            [
                torch.randint(
                    0,
                    modulus,
                    (2, 11),
                    dtype=engine.rns_context("cpu").dtype,
                    generator=generator,
                )
                for modulus in q_moduli
            ],
            dim=1,
        )
        p_residues = torch.stack(
            [
                torch.randint(
                    0,
                    modulus,
                    (2, 11),
                    dtype=engine.rns_context("cpu").dtype,
                    generator=generator,
                )
                for modulus in p_moduli
            ],
            dim=1,
        )
        inverse = moddown_inverse_tables(engine.rns_context("cpu"))[
            -1 - consumed_levels
        ]
        parameters = basis.native_parameters
        expected = _moddown_reference(
            q_residues,
            p_residues,
            inverse,
            tuple(basis.moduli),
            montgomery_radix=engine.rns_context("cpu").montgomery_parameters.R,
        )
        q_cuda = q_residues.cuda()
        p_cuda = p_residues.cuda()
        inverse_cuda = inverse.cuda()
        parameters_cuda = parameters.cuda()
        q_snapshot = q_cuda.clone()
        p_snapshot = p_cuda.clone()
        inverse_snapshot = inverse_cuda.clone()
        parameter_snapshot = parameters_cuda.clone()

        actual_cuda = ckks_ops.keyswitch_moddown_qp_to_q(
            q_cuda,
            p_cuda,
            inverse_cuda,
            parameters_cuda,
            rounding="floor",
        )
        actual = actual_cuda.cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual_cuda.untyped_storage().data_ptr() not in {
            q_cuda.untyped_storage().data_ptr(),
            p_cuda.untyped_storage().data_ptr(),
        }
        torch.testing.assert_close(q_cuda, q_snapshot, rtol=0, atol=0)
        torch.testing.assert_close(p_cuda, p_snapshot, rtol=0, atol=0)
        torch.testing.assert_close(
            inverse_cuda, inverse_snapshot, rtol=0, atol=0
        )
        torch.testing.assert_close(
            parameters_cuda, parameter_snapshot, rtol=0, atol=0
        )


@pytest.mark.gpu
def test_cuda_moddown_accepts_unequal_dropped_prime_widths() -> None:
    """Match CPU when a reverse mixed-radix digit exceeds a later prime."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    q_moduli = (11272193, 2752513)
    p_moduli = (10223617, 82444289)
    moduli = (*q_moduli, *p_moduli)
    radix = 1 << 32
    half_word_mask = (1 << 16) - 1
    parameters = torch.tensor(
        [
            [2 * modulus for modulus in moduli],
            [modulus & half_word_mask for modulus in moduli],
            [modulus >> 16 for modulus in moduli],
            [
                (-pow(modulus, -1, radix) % radix) & half_word_mask
                for modulus in moduli
            ],
            [(-pow(modulus, -1, radix) % radix) >> 16 for modulus in moduli],
            [pow(radix, 2, modulus) for modulus in moduli],
            [pow(radix, 2, modulus) for modulus in moduli],
            [pow(4096, -1, modulus) * radix % modulus for modulus in moduli],
        ],
        dtype=torch.int32,
    )
    inverse = torch.empty((2, 3), dtype=torch.int32)
    for drop_step, dropped in enumerate(reversed(p_moduli)):
        values = [
            pow(dropped, -1, modulus) * radix % modulus
            for modulus in moduli[: -drop_step - 1]
        ]
        inverse[drop_step, : len(values)] = torch.tensor(
            values, dtype=torch.int32
        )
    generator = torch.Generator().manual_seed(20260906)
    q_residues = torch.stack(
        [
            torch.randint(
                0, modulus, (2, 37), dtype=torch.int32, generator=generator
            )
            for modulus in q_moduli
        ],
        dim=1,
    )
    p_residues = torch.stack(
        [
            torch.randint(
                0, modulus, (2, 37), dtype=torch.int32, generator=generator
            )
            for modulus in p_moduli
        ],
        dim=1,
    )
    expected = _moddown_reference(
        q_residues,
        p_residues,
        inverse,
        moduli,
        montgomery_radix=radix,
    )
    actual = ckks_ops.keyswitch_moddown_qp_to_q(
        q_residues.cuda(),
        p_residues.cuda(),
        inverse.cuda(),
        parameters.cuda(),
        rounding="floor",
    ).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("narrow", [False, True], ids=["int64", "int32"])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
)
def test_moddown_rounding_matches_integer_quotient(narrow, device):
    """Both quotient rules preserve inputs and agree with integer arithmetic."""
    from math import prod

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    engine = Engine(
        _small_parameters(p_count=2, max_consumed_levels=0, narrow=narrow),
        allow_automatic_key_generation=False,
    )
    q_moduli = tuple(engine.parameters.moduli_of(engine.parameters.chain[-1]))
    p_moduli = tuple(
        engine.parameters.moduli_of(engine.parameters.spare_prime_ids)
    )
    p_product = prod(p_moduli)
    q_product = prod(q_moduli)
    half = (p_product - 1) // 2
    # Multiples of Q also exercise the zero-Q correction used by NTT ModDown.
    integers = [
        0,
        1,
        -1,
        half,
        half + 1,
        -half - 1,
        p_product - 1,
        p_product + half + 1,
        q_product,
        3 * q_product,
    ]
    dtype = engine.rns_context("cpu").dtype
    q = torch.tensor(
        [[x % m for x in integers] for m in q_moduli],
        dtype=dtype,
        device=device,
    ).unsqueeze(0)
    p = torch.tensor(
        [[x % m for x in integers] for m in p_moduli],
        dtype=dtype,
        device=device,
    ).unsqueeze(0)
    q, p = _gap_last_axis(q), _gap_last_axis(p)
    inverse = moddown_inverse_tables(engine.rns_context("cpu"))[-1].to(device)
    parameters = (
        engine.rns_context("cpu")
        .basis_parameters(engine.parameters.chain[-1], include_p=True)
        .native_parameters.to(device)
    )
    offsets = torch.tensor(
        [half % m for m in (*q_moduli, *p_moduli)], dtype=dtype, device=device
    )
    before = q.clone(), p.clone()
    for rounding in ("floor", "nearest"):
        shift = half if rounding == "nearest" else 0
        expected = torch.tensor(
            [
                [((x + shift) // p_product) % m for x in integers]
                for m in q_moduli
            ],
            dtype=dtype,
            device=device,
        ).unsqueeze(0)
        actual = ckks_ops.keyswitch_moddown_qp_to_q(
            q,
            p,
            inverse,
            parameters,
            offsets if rounding == "nearest" else None,
            rounding=rounding,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if rounding == "nearest":
            # The native default and legal lazy representatives have the same quotient.
            q_lazy = (
                q + torch.tensor(q_moduli, dtype=dtype, device=device)[:, None]
            )
            p_lazy = (
                p + torch.tensor(p_moduli, dtype=dtype, device=device)[:, None]
            )
            default = ckks_ops.keyswitch_moddown_qp_to_q(
                q_lazy,
                p_lazy,
                inverse,
                parameters,
                offsets,
            )
            torch.testing.assert_close(default, expected, rtol=0, atol=0)
    torch.testing.assert_close(q, before[0], rtol=0, atol=0)
    torch.testing.assert_close(p, before[1], rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_native_rns_ops_accept_batch_slices_of_component_major_values(
    device: str,
) -> None:
    """A batch slice of [component, batch, limb, N] storage needs no copy."""

    engine = _cpu_engine()
    parameters = (
        engine.rns_context(device)
        .basis_parameters(engine.parameters.chain[-1], include_p=True)
        .native_parameters[:, :3]
    )
    moduli = torch.tensor(engine.parameters.primes[:3], dtype=torch.int64)
    generator = torch.Generator().manual_seed(20261130)

    def residues(*shape: int) -> torch.Tensor:
        raw = torch.randint(0, 2**62, (*shape, 3, 64), generator=generator)
        values = raw % moduli.view(3, 1)
        return values.to(engine.rns_context(device).dtype).to(device)

    storage = residues(2, 4)
    lhs = storage[:, 1:3]
    rhs = residues(2, 2)
    assert not lhs.is_contiguous()
    with pytest.raises(RuntimeError):
        lhs.view(-1, 3, 64)
    expected = rns_ops.add_standard(lhs.contiguous(), rhs, parameters)

    torch.testing.assert_close(
        rns_ops.add_standard(lhs, rhs, parameters), expected, rtol=0, atol=0
    )
    torch.testing.assert_close(
        rns_ops.montgomery_mul(lhs, rhs, parameters),
        rns_ops.montgomery_mul(lhs.contiguous(), rhs, parameters),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        rns_ops.sum_standard_batch(lhs, 1, parameters),
        rns_ops.sum_standard_batch(lhs.contiguous(), 1, parameters),
        rtol=0,
        atol=0,
    )
    untouched = storage[:, ::3].clone()
    rns_ops.add_standard_(lhs, rhs, parameters)
    torch.testing.assert_close(lhs, expected, rtol=0, atol=0)
    torch.testing.assert_close(storage[:, ::3], untouched, rtol=0, atol=0)

import math
from typing import Literal

import pytest
import torch

from fhelium import (
    CkksParameters,
    Preset,
)
from fhelium.eager import Engine
from fhelium.errors import (
    InvalidScaleError,
    ChainEndError,
    ScaleMismatchError,
)


def test_parameters_lists_one_encoding_scale_per_basis() -> None:
    parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)

    assert len(parameters.chain.scales) == len(parameters.chain)
    assert all(
        abs(math.log2(scale) - 40) < 1.5
        for scale in parameters.chain.scales[:-1]
    )


@pytest.fixture(scope="module")
def engine() -> Engine:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    return Engine(Preset.slots8192_scale40_levels7)


def _deterministic_engine(seed: int) -> Engine:
    """Create an engine whose cryptographic test vectors are reproducible."""

    parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)
    return Engine(
        parameters,
        rng_seed=seed,
        rng_nonce=0,
    )


@pytest.mark.gpu
def test_rescale_queries_follow_the_chain(engine: Engine) -> None:
    chain = engine.parameters.chain
    scale = 2.0**78
    dropped_prime = engine.rescale_divisor(chain[-1])

    assert engine.levels_remaining(chain[-1]) == len(chain) - 1
    assert engine.levels_remaining(chain[0]) == 0
    assert dropped_prime == engine.parameters.rescale_divisor(chain[-1])
    assert engine.rescale_divisor(
        chain[-3]
    ) == engine.parameters.rescale_divisor(chain[-3], chain[-4])
    assert (
        engine.rescale_output_scale(scale, chain[-1]) == scale / dropped_prime
    )

    with pytest.raises(ChainEndError):
        engine.rescale_divisor(chain[0])
    with pytest.raises(InvalidScaleError):
        engine.rescale_output_scale(math.nan, chain[-1])
    with pytest.raises(InvalidScaleError):
        engine.rescale_output_scale(
            float.fromhex("0x0.0000000000001p-1022"), chain[-1]
        )


def test_rescale_reaches_the_terminal_basis() -> None:
    runtime = Engine(
        Preset.slots8192_scale40_levels7,
        rng_seed=19,
        rng_nonce=0,
    )
    value = runtime.encrypt_message(
        torch.zeros(8, dtype=torch.float64),
        basis=runtime.parameters.chain[1],
    )

    result = runtime.rescale(value)
    assert (
        len(runtime.parameters.chain)
        - 1
        - runtime.parameters.chain.level(result.prime_ids)
    ) == (len(runtime.parameters.chain) - 1)
    assert result.prime_ids == runtime.parameters.chain[0]


@pytest.mark.gpu
@pytest.mark.parametrize("rounding", ["nearest", "floor"])
def test_arbitrary_scales_multiply_and_rescale_by_the_actual_prime(
    engine: Engine,
    rounding: Literal["nearest", "floor"],
) -> None:
    message = torch.linspace(-0.01, 0.01, 32, dtype=torch.float64)
    factor_message = torch.full((32,), 1.25, dtype=torch.float64)
    source = engine.encrypt_message(
        message, basis=engine.parameters.chain[-2], scale=2.0**39
    )
    factor = engine.prepare_plaintext_for_multiplication(
        engine.encode(factor_message, basis=source.prime_ids, scale=2.0**39)
    )

    product = engine.multiply_plaintext(
        engine.coefficient_domain_to_ntt_domain(source), factor
    )
    assert product.scale == 2.0**78
    expected_scale = engine.rescale_output_scale(
        product.scale,
        product.prime_ids,
    )

    unchecked = engine.rescale(product, rounding=rounding)
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(unchecked.prime_ids)
    ) == (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(product.prime_ids)
    ) + 1
    assert unchecked.scale == expected_scale

    product_coefficient = engine.ntt_domain_to_coefficient_domain(product)
    rescaled = engine.rescale(product_coefficient, rounding=rounding)
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(rescaled.prime_ids)
    ) == (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(product.prime_ids)
    ) + 1
    assert rescaled.scale == expected_scale
    torch.testing.assert_close(
        engine.decrypt_message(rescaled, is_real=True, device="cpu")[:32],
        message * factor_message,
        atol=1e-5 if rounding == "nearest" else 3e-5,
        rtol=0.0,
    )

    inplace = product_coefficient.clone()
    assert engine.rescale_(inplace, rounding=rounding) is inplace
    assert inplace.scale == expected_scale
    assert torch.equal(inplace.data, rescaled.data)

    if rounding == "nearest":
        with pytest.raises(ValueError, match="rounding must be"):
            engine.rescale(
                product_coefficient,
                rounding="truncate",  # type: ignore[arg-type]
            )


@pytest.mark.gpu
def test_three_component_ciphertext_can_be_rescaled_before_relinearization() -> (
    None
):
    """Check this noisier operation order against one reproducible vector.

    Rescaling three components before relinearization drops the scale before
    key-switch noise is added. The fixed CSPRNG vector reproduces the resulting
    decryption error for this operation order.
    """

    engine = _deterministic_engine(seed=0)
    left_message = torch.linspace(-0.005, 0.005, 32, dtype=torch.float64)
    right_message = torch.full((32,), 0.5, dtype=torch.float64)
    left = engine.coefficient_domain_to_ntt_domain(
        engine.encrypt_message(
            left_message, basis=engine.parameters.chain[-2], scale=2.0**40
        )
    )
    right = engine.coefficient_domain_to_ntt_domain(
        engine.encrypt_message(
            right_message, basis=engine.parameters.chain[-2], scale=2.0**40
        )
    )

    triplet = engine.multiply(left, right)
    assert triplet.scale == 2.0**80
    rescaled_triplet = engine.rescale(
        engine.ntt_domain_to_coefficient_domain(triplet)
    )
    assert rescaled_triplet.component_count == 3
    assert rescaled_triplet.scale == engine.rescale_output_scale(
        triplet.scale,
        triplet.prime_ids,
    )

    result = engine.relinearize(
        engine.coefficient_domain_to_ntt_domain(rescaled_triplet)
    )
    torch.testing.assert_close(
        engine.decrypt_message(result, is_real=True, device="cpu")[:32],
        left_message * right_message,
        atol=2e-6,
        rtol=0.0,
    )


@pytest.mark.gpu
def test_qp_ciphertext_rescale_preserves_p_rows_and_message() -> None:
    """Check QP row retention against one reproducible numerical vector.

    A fixed CSPRNG vector reproduces the encryption noise while the operation
    drops the selected Q rows and retains P rows.
    """

    engine = _deterministic_engine(seed=0)
    message = torch.linspace(-0.005, 0.005, 32, dtype=torch.float64)
    qp_public_key = engine.create_public_key(
        engine.secret_key, modulus_basis="QP"
    )
    source = engine.encrypt_message(message, qp_public_key)
    identity = engine.prepare_plaintext_for_multiplication(
        engine.encode(
            torch.ones(32, dtype=torch.float64),
            basis=engine.parameters.chain[-1],
            scale=engine.parameters.chain.scales[-1],
        ),
        modulus_basis='QP',
    )
    pending = engine.ntt_domain_to_coefficient_domain(
        engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(source), identity
        )
    )

    rescaled = engine.rescale(pending)
    assert rescaled.modulus_basis == "QP"
    spare = engine.parameters.spare_prime_ids
    source = pending.prime_ids[: len(pending.prime_ids) - len(spare)]
    assert rescaled.prime_ids == (*engine.parameters.chain.next(source), *spare)
    assert rescaled.scale == engine.rescale_output_scale(
        pending.scale,
        source,
    )
    torch.testing.assert_close(
        engine.decrypt_message(rescaled, is_real=True, device="cpu")[:32],
        message,
        atol=1e-6,
        rtol=0.0,
    )

    inplace = pending.clone()
    assert engine.rescale_(inplace) is inplace
    assert inplace.prime_ids == rescaled.prime_ids
    assert torch.equal(inplace.data, rescaled.data)


@pytest.mark.gpu
def test_mod_switch_selects_subset_rows_or_rescales_to_target_scale(
    engine: Engine,
) -> None:
    parameters = engine.parameters
    message = torch.linspace(-0.01, 0.01, 32, dtype=torch.float64)
    source = engine.encrypt_message(message, scale=parameters.chain.scales[-1])

    def rows(consumed_levels: int) -> list[int]:
        return list(parameters.chain[-1 - (consumed_levels)])

    switched = engine.mod_switch(source, engine.parameters.chain[-4])
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(source.prime_ids)
    ) == 0
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(switched.prime_ids)
    ) == 3
    assert switched.scale == source.scale
    assert switched.prime_ids == parameters.chain[-4]
    assert torch.equal(switched.data, source.data[..., rows(3), :])
    torch.testing.assert_close(
        engine.decrypt_message(switched, is_real=True, device="cpu")[:32],
        message,
        atol=1e-5,
        rtol=0.0,
    )

    inplace = source.clone()
    storage = inplace.data.untyped_storage().data_ptr()
    assert engine.mod_switch_(inplace, parameters.chain[-2]) is inplace
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(inplace.prime_ids)
    ) == 1
    assert inplace.scale == source.scale
    assert inplace.data.untyped_storage().data_ptr() == storage
    assert torch.equal(inplace.data, source.data[..., rows(1), :])

    ntt_source = engine.coefficient_domain_to_ntt_domain(source)
    ntt_switched = engine.mod_switch(ntt_source, parameters.chain[-2])
    assert (
        ntt_switched.is_ntt_domain
        and ntt_switched.residue_representation == "montgomery"
    )
    assert ntt_switched.scale == ntt_source.scale
    assert torch.equal(ntt_switched.data, ntt_source.data[..., rows(1), :])

    consumed_levels = next(
        d
        for d in range(1, (len(engine.parameters.chain) - 1))
        if not set(parameters.chain[-1 - (d + 1)])
        <= set(parameters.chain[-1 - (d)])
    )
    lower = engine.encrypt_message(
        message,
        basis=engine.parameters.chain[-1 - (consumed_levels)],
        scale=parameters.chain.scales[-1 - (consumed_levels)],
    )
    for value in (lower, engine.coefficient_domain_to_ntt_domain(lower)):
        reduced = engine.mod_switch(
            value, parameters.chain[-1 - (consumed_levels + 1)]
        )
        assert (
            len(engine.parameters.chain)
            - 1
            - engine.parameters.chain.level(reduced.prime_ids)
        ) == consumed_levels + 1
        assert reduced.prime_ids == parameters.chain[-1 - (consumed_levels + 1)]
        assert (
            reduced.scale == parameters.chain.scales[-1 - (consumed_levels + 1)]
        )
        assert reduced.polynomial_domain == value.polynomial_domain
        torch.testing.assert_close(
            engine.decrypt_message(reduced, is_real=True, device="cpu")[:32],
            message,
            atol=1e-5,
            rtol=0.0,
        )

    final = engine.mod_switch(source, engine.parameters.chain[0])
    assert (
        len(engine.parameters.chain)
        - 1
        - engine.parameters.chain.level(final.prime_ids)
    ) == (len(engine.parameters.chain) - 1)
    assert final.prime_ids == parameters.chain[0]


@pytest.mark.gpu
def test_add_requires_equal_scales_and_reinterpretation_aligns_them(
    engine: Engine,
) -> None:
    message = torch.linspace(-0.01, 0.01, 32, dtype=torch.float64)
    left = engine.encrypt_message(message, scale=2.0**35)
    right = engine.encrypt_message(message, scale=2.0**35)
    target_scale = math.nextafter(right.scale, math.inf)

    shifted = engine.reinterpret_at_scale(right, target_scale)
    assert right.scale == 2.0**35
    assert shifted.scale == target_scale
    assert torch.equal(shifted.data, right.data)
    with pytest.raises(ScaleMismatchError):
        engine.add(left, shifted)
    aligned = engine.reinterpret_at_scale(shifted, left.scale)
    assert torch.equal(
        engine.add(left, aligned).data, engine.add(left, right).data
    )

    addend = engine.prepare_plaintext_for_addition(
        engine.encode(
            torch.ones(32, dtype=torch.float64),
            basis=left.prime_ids,
            scale=target_scale,
        )
    )
    with pytest.raises(ScaleMismatchError):
        engine.add_plaintext(left, addend)

    guarded = engine.reinterpret_at_scale(
        right,
        right.scale * (1.0 + 1e-6),
        max_relative_change=2e-6,
    )
    assert guarded.scale == right.scale * (1.0 + 1e-6)
    with pytest.raises(ScaleMismatchError):
        engine.reinterpret_at_scale(
            right,
            right.scale * 1.01,
            max_relative_change=1e-3,
        )

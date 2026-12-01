"""Batch broadcasting of two-operand ciphertext and plaintext arithmetic."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
import torch

import fhelium as fh
from fhelium.eager import Engine

UNIQUE_COUNT = 32


@pytest.fixture(
    scope="module",
    params=(
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.gpu, id="cuda"),
    ),
)
def engine(request: pytest.FixtureRequest) -> Iterator[Engine]:
    device = str(request.param)
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    previous_device = torch.get_default_device()
    torch.set_default_device(device)
    yield Engine(fh.Preset.slots8192_scale40_depth7, rng_seed=7)
    torch.set_default_device(previous_device)


def _residues(engine: Engine, like, shape) -> torch.Tensor:
    prime_ids = like.prime_ids
    moduli = torch.tensor([engine.config.moduli[i] for i in prime_ids])
    values = torch.randint(0, 2**62, (*shape[:-2], len(prime_ids), shape[-1]))
    return (values % moduli[:, None]).to(like.data.dtype)


def _ciphertext(engine: Engine, batch, *, ntt: bool) -> fh.Ciphertext:
    seed = engine.encrypt_message(torch.zeros(8, dtype=torch.float64))
    if ntt:
        seed = engine.coefficient_domain_to_ntt_domain(seed)
    shape = (2, *batch, len(seed.prime_ids), seed.ring_dimension)
    return seed.with_data(_residues(engine, seed, shape))


def _plaintext(
    engine: Engine, batch, *, multiply: bool, layout: str | None
) -> fh.Plaintext | fh.CompressedPlaintext:
    message = engine.encode(torch.zeros(8, dtype=torch.float64))
    seed = (
        engine.prepare_plaintext_for_multiplication(message)
        if multiply
        else engine.prepare_plaintext_for_addition(message)
    )
    assert seed.data is not None
    rows, ring = seed.data.shape[-2:]
    repeat = ring // UNIQUE_COUNT
    compact = _residues(engine, seed, (*batch, rows, UNIQUE_COUNT))
    if layout is None:
        data = _residues(engine, seed, (*batch, rows, ring))
    elif layout == "cyclic":
        data = compact.repeat(*([1] * (compact.ndim - 1)), repeat)
    elif layout == "contiguous":
        data = compact.repeat_interleave(repeat, dim=-1)
    else:
        implicit = _residues(engine, seed, (*batch, rows, 1))
        data = implicit.expand(*batch, rows, ring).clone()
        data[..., ::repeat] = compact
    dense = fh.Plaintext(
        message=None,
        depth=seed.depth,
        scale=seed.scale,
        data=data,
        representation="rns",
        polynomial_domain=seed.polynomial_domain,
        modulus_basis=seed.modulus_basis,
        residue_representation=seed.residue_representation,
        prime_ids=seed.prime_ids,
    )
    if layout is None:
        return dense
    return fh.CompressedPlaintext.from_plaintext(
        dense, unique_count=UNIQUE_COUNT, compression_layout=layout
    )


def _materialized(value, batch):
    """The value with its batch storage copied to ``batch``."""

    if isinstance(value, fh.Ciphertext):
        data = value.data
        while data.dim() - 3 < len(batch):
            data = data.unsqueeze(1)
        return value.with_data(
            data.expand(data.size(0), *batch, *data.shape[-2:]).contiguous()
        )
    if isinstance(value, fh.CompressedPlaintext):
        implicit = value.implicit_data
        return value.with_storage(
            value.data.expand(*batch, *value.data.shape[-2:]).contiguous(),
            None
            if implicit is None
            else implicit.expand(*batch, implicit.size(-1)).contiguous(),
        )
    assert value.data is not None
    data = value.data.expand(*batch, *value.data.shape[-2:]).contiguous()
    return fh.Plaintext(
        message=None,
        depth=value.depth,
        scale=value.scale,
        data=data,
        representation="rns",
        polynomial_domain=value.polynomial_domain,
        modulus_basis=value.modulus_basis,
        residue_representation=value.residue_representation,
        prime_ids=value.prime_ids,
    )


_Operands = Callable[[Engine, tuple, tuple], tuple[object, object]]


def _ciphertexts(ntt: bool) -> _Operands:
    return lambda engine, lhs, rhs: (
        _ciphertext(engine, lhs, ntt=ntt),
        _ciphertext(engine, rhs, ntt=ntt),
    )


def _with_plaintext(multiply: bool, layout: str | None) -> _Operands:
    return lambda engine, lhs, rhs: (
        _ciphertext(engine, lhs, ntt=multiply),
        _plaintext(engine, rhs, multiply=multiply, layout=layout),
    )


OPERATIONS = {
    "add": ("add", _ciphertexts(False)),
    "subtract": ("subtract", _ciphertexts(False)),
    "multiply": ("multiply", _ciphertexts(True)),
    "add_plaintext": ("add_plaintext", _with_plaintext(False, None)),
    "multiply_plaintext": ("multiply_plaintext", _with_plaintext(True, None)),
    **{
        f"add_{layout}": ("add_plaintext", _with_plaintext(False, layout))
        for layout in ("cyclic", "contiguous", "strided_sparse")
    },
    **{
        f"multiply_{layout}": (
            "multiply_plaintext",
            _with_plaintext(True, layout),
        )
        for layout in ("cyclic", "contiguous")
    },
}

BATCHES = {
    "trailing_one": ((3, 4), (3, 1)),
    "missing_leading": ((2, 3), (3,)),
    "both_sides": ((3, 1), (1, 4)),
    "inner_axis": ((3, 2, 2), (3, 1, 2)),
    "wider_rhs": ((4,), (3, 4)),
}


@pytest.mark.parametrize("batches", BATCHES.values(), ids=BATCHES.keys())
@pytest.mark.parametrize("operation", OPERATIONS.values(), ids=OPERATIONS)
def test_broadcast_matches_materialized_operands(
    engine: Engine, operation, batches
) -> None:
    name, operands = operation
    lhs, rhs = operands(engine, *batches)
    batch = torch.broadcast_shapes(*batches)
    method = getattr(engine, name)

    result = method(lhs, rhs)
    expected = method(_materialized(lhs, batch), _materialized(rhs, batch))

    assert result.batch_shape == batch
    assert torch.equal(result.data, expected.data)


@pytest.mark.parametrize(
    "operation",
    [OPERATIONS[name] for name in ("add", "add_cyclic", "multiply_plaintext")],
    ids=("add", "add_cyclic", "multiply_plaintext"),
)
def test_inplace_broadcast_writes_lhs_of_result_shape(
    engine: Engine, operation
) -> None:
    name, operands = operation
    lhs, rhs = operands(engine, (3, 4), (3, 1))
    expected = getattr(engine, name)(lhs, rhs)

    returned = getattr(engine, name)(lhs, rhs, inplace=True)

    assert returned is lhs
    assert torch.equal(lhs.data, expected.data)
    narrow, wide = operands(engine, (3, 1), (3, 4))
    with pytest.raises(ValueError):
        getattr(engine, name)(narrow, wide, inplace=True)


@pytest.mark.parametrize("batches", [((3, 4), (2, 4)), ((4, 2), (4,))])
@pytest.mark.parametrize(
    "operation",
    [OPERATIONS[name] for name in ("add", "multiply", "add_contiguous")],
    ids=("add", "multiply", "add_contiguous"),
)
def test_incompatible_batch_shapes_raise(
    engine: Engine, operation, batches
) -> None:
    name, operands = operation
    lhs, rhs = operands(engine, *batches)

    with pytest.raises(RuntimeError, match="broadcast"):
        getattr(engine, name)(lhs, rhs)

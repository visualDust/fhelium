r"""Functions called by modules that :func:`fhelium_heir.translate` generates.

The arithmetic helpers issue Engine operations for one HEIR CKKS operation and convert polynomial domains where an Engine operation requires one: ciphertext products and plaintext products read NTT-domain operands, and a bootstrap reads a coefficient-domain ciphertext. The packing helpers implement HEIR's slot layouts as index tables: a packed slot $s$ of ciphertext $k$ holds input element ``index[k, s]`` or zero where the index is negative, and a result element $i$ reads decoded slot ``index[i]`` of the concatenated decoded ciphertexts. A HEIR program with $R$ requested slots computes on vectors of period $R$ over all $N/2$ slots, which keeps HEIR's cyclic rotations over $R$ slots.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

import fhelium.bootstrap as _bootstrap


def _ntt(engine, value):
    if value.polynomial_domain == "ntt":
        return value
    return engine.coefficient_domain_to_ntt_domain(value)


def _coefficient(engine, value):
    if value.polynomial_domain == "coefficient":
        return value
    return engine.ntt_domain_to_coefficient_domain(value)


def _same_domain(engine, lhs, rhs):
    if lhs.polynomial_domain == rhs.polynomial_domain:
        return lhs, rhs
    return _ntt(engine, lhs), _ntt(engine, rhs)


def add(engine, lhs, rhs):
    """``ckks.add``: $c_l+c_r$ at equal level and actual scale."""
    lhs, rhs = _same_domain(engine, lhs, rhs)
    return engine.add(lhs, rhs)


def subtract(engine, lhs, rhs):
    """``ckks.sub``: $c_l-c_r$ at equal level and actual scale."""
    lhs, rhs = _same_domain(engine, lhs, rhs)
    return engine.subtract(lhs, rhs)


def multiply(engine, lhs, rhs):
    """``ckks.mul``: the three-component product with scale $\\Delta_l\\Delta_r$."""
    return engine.multiply(_ntt(engine, lhs), _ntt(engine, rhs))


def multiply_plaintext(engine, ciphertext, message, level, scale):
    """``ckks.mul_plain``: encode ``message`` on chain basis ``level`` at ``scale`` and multiply."""
    plaintext = engine.prepare_plaintext_for_multiplication(
        engine.encode(
            message,
            basis=engine.parameters.chain[level],
            scale=scale,
            device=ciphertext.device,
        )
    )
    return engine.multiply_plaintext(_ntt(engine, ciphertext), plaintext)


def add_plaintext(engine, ciphertext, message, level, scale):
    """``ckks.add_plain``: encode ``message`` at the ciphertext's actual scale and add it."""
    plaintext = engine.prepare_plaintext_for_addition(
        engine.encode(
            message,
            basis=engine.parameters.chain[level],
            scale=scale,
            device=ciphertext.device,
        ),
        polynomial_domain=ciphertext.polynomial_domain,
    )
    return engine.add_plaintext(ciphertext, plaintext)


def subtract_plaintext(engine, ciphertext, message, level, scale):
    """``ckks.sub_plain``: $c-p=-((-c)+p)$."""
    negated = engine.negate(ciphertext)
    return engine.negate(add_plaintext(engine, negated, message, level, scale))


def bootstrap(engine, ciphertext, prepared):
    """``ckks.bootstrap``: refresh with a :class:`fhelium.bootstrap.PreparedBootstrap`."""
    return _bootstrap.bootstrap(
        engine, _coefficient(engine, ciphertext), prepared=prepared
    )


def divsi(a: int, b: int) -> int:
    """``arith.divsi``: the quotient rounded toward zero."""
    quotient = abs(a) // abs(b)
    return quotient if (a < 0) == (b < 0) else -quotient


def remsi(a: int, b: int) -> int:
    """``arith.remsi``: the remainder with the sign of ``a``."""
    return a - b * divsi(a, b)


def ceildivsi(a: int, b: int) -> int:
    """``arith.ceildivsi``: the quotient rounded toward positive infinity."""
    return -((-a) // b)


def inserted(values: list, index: int, value) -> list:
    """``tensor.insert`` on a list of ciphertexts."""
    result = list(values)
    result[index] = value
    return result


def _positions(shape, offsets, sizes, strides):
    positions = [0]
    stride = 1
    for extent, offset, size, step in reversed(
        list(zip(shape, offsets, sizes, strides, strict=True))
    ):
        positions = [
            (offset + k * step) * stride + p
            for k in range(size)
            for p in positions
        ]
        stride *= extent
    return positions


def extract_slice(values: list, shape, offsets, sizes, strides) -> list:
    """``tensor.extract_slice`` on a row-major list of ciphertexts."""
    return [values[p] for p in _positions(shape, offsets, sizes, strides)]


def insert_slice(
    source: list, dest: list, shape, offsets, sizes, strides
) -> list:
    """``tensor.insert_slice`` on row-major lists of ciphertexts."""
    result = list(dest)
    for value, p in zip(
        source, _positions(shape, offsets, sizes, strides), strict=True
    ):
        result[p] = value
    return result


def slots(
    values: Sequence[float], count: int, dtype=torch.float64
) -> torch.Tensor:
    """A message of ``count`` slots repeating ``values``."""
    period = torch.tensor(values, dtype=dtype).to(torch.float64)
    return period.repeat(count // period.numel())


def index(values: Sequence[int], count: int) -> torch.Tensor:
    """An index row of ``count`` entries repeating ``values``."""
    period = torch.tensor(values, dtype=torch.int64)
    return period.repeat(count // period.numel())


def progression(start: int, step: int, count: int) -> torch.Tensor:
    """The index row $\\mathrm{start}+k\\,\\mathrm{step}$ for $0\\le k<\\mathrm{count}$."""
    return start + step * torch.arange(count, dtype=torch.int64)


def pack(values, table: torch.Tensor) -> torch.Tensor:
    """Gather the slots of each packed ciphertext from the flattened input."""
    flat = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    table = table.to(flat.device)
    gathered = flat[table.clamp(min=0)]
    return torch.where(
        table >= 0,
        gathered,
        torch.zeros((), dtype=flat.dtype, device=flat.device),
    )


def unpack(
    engine, ciphertexts, table: torch.Tensor, period: int, secret_key=None
):
    """Decrypt each ciphertext, keep the first ``period`` real slots and gather the result elements."""
    decoded = torch.cat(
        [
            engine.decrypt_message(value, secret_key).real[:period]
            for value in ciphertexts
        ]
    )
    table = table.to(decoded.device)
    gathered = decoded[table.clamp(min=0)]
    return torch.where(
        table >= 0,
        gathered,
        torch.zeros((), dtype=decoded.dtype, device=decoded.device),
    )


__all__ = [
    "add",
    "add_plaintext",
    "bootstrap",
    "ceildivsi",
    "divsi",
    "extract_slice",
    "index",
    "insert_slice",
    "inserted",
    "multiply",
    "multiply_plaintext",
    "pack",
    "progression",
    "remsi",
    "slots",
    "subtract",
    "subtract_plaintext",
    "unpack",
]

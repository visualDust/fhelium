"""Residue arithmetic shared by the protocol shares and their combination.

Share tensors use the layouts of FHElium keys and ciphertexts. Key material is ``[digit, QP row, N]`` NTT/Montgomery data in the rows of the key layout; secret shares are depth-zero QP NTT/Montgomery ``[row, N]`` data; ciphertext shares are coefficient-domain standard residues ``[*batch, row, N]`` in the rows of the ciphertext.
"""

from __future__ import annotations

from collections.abc import Sequence
import torch

from fhelium.eager import Engine
from fhelium.values import Ciphertext, SecretKey


def sum_lazy(
    engine: Engine, tensors: Sequence[torch.Tensor], prime_ids: tuple[int, ...]
) -> torch.Tensor:
    """Sum lazy residues ``[*, row, N]`` modulo $2q_i$ in the rows ``prime_ids``."""

    rns = engine.rns_context(tensors[0].device)
    result = tensors[0]
    for tensor in tensors[1:]:
        result = rns.add_lazy(result, tensor, prime_ids=prime_ids)
    return result


def sum_standard(
    engine: Engine, tensors: Sequence[torch.Tensor], prime_ids: tuple[int, ...]
) -> torch.Tensor:
    """Sum standard residues ``[*, row, N]`` in $[0,q_i)$ in the rows ``prime_ids``."""

    rns = engine.rns_context(tensors[0].device)
    result = tensors[0]
    for tensor in tensors[1:]:
        result = rns.add_standard(result, tensor, prime_ids=prime_ids)
    return result


def secret_rows(secret: SecretKey, prime_ids: tuple[int, ...]) -> torch.Tensor:
    """Return the NTT/Montgomery rows of a depth-zero secret for ``prime_ids``."""

    position = {prime_id: row for row, prime_id in enumerate(secret.prime_ids)}
    index = torch.tensor(
        [position[i] for i in prime_ids], dtype=torch.long, device=secret.device
    )
    return secret.data.index_select(0, index)


def negate_secret(engine: Engine, secret: SecretKey) -> SecretKey:
    """Return $-s$ in the same depth-zero QP NTT/Montgomery state."""

    rns = engine.rns_context(secret.device)
    data = rns.sub_lazy(
        torch.zeros_like(secret.data), secret.data, include_p=True
    )
    return SecretKey(data=data, prime_ids=secret.prime_ids)


def subtract_secrets(
    engine: Engine, lhs: SecretKey, rhs: SecretKey
) -> SecretKey:
    """Return $s_\\mathrm{lhs}-s_\\mathrm{rhs}$ in depth-zero QP NTT/Montgomery state."""

    rns = engine.rns_context(lhs.device)
    data = rns.sub_lazy(lhs.data, rhs.data, include_p=True)
    return SecretKey(data=data, prime_ids=lhs.prime_ids)


def zero_secret(secret: SecretKey) -> SecretKey:
    return SecretKey(
        data=torch.zeros_like(secret.data), prime_ids=secret.prime_ids
    )


def scale_secret(engine: Engine, secret: SecretKey, factor: int) -> SecretKey:
    """Return $f\\cdot s \\bmod q_i$ for an integer $f$ in every QP row."""

    rns = engine.rns_context(secret.device)
    data = rns.montgomery_mul_row_scalars_standard(
        secret.data, montgomery_scalars(engine, secret, factor), include_p=True
    )
    return SecretKey(data=data, prime_ids=secret.prime_ids)


def montgomery_scalars(
    engine: Engine, secret: SecretKey, factor: int
) -> torch.Tensor:
    r"""Return $fR \bmod q_i$ for the rows of a depth-zero QP secret."""

    rns = engine.rns_context(secret.device)
    radix = rns.montgomery_parameters.R
    moduli = engine.config.moduli
    return torch.tensor(
        [factor * radix % moduli[i] for i in secret.prime_ids],
        dtype=secret.data.dtype,
        device=secret.device,
    )


def parameter_rows(
    engine: Engine, key_rows: torch.Tensor, prime_ids: tuple[int, ...]
) -> torch.Tensor:
    """Place ``[digit, key row, N]`` data at its QP parameter rows, as key generation reads a supplied uniform component."""

    if prime_ids == tuple(range(engine.config.total_num_primes)):
        return key_rows
    full = key_rows.new_zeros(
        (key_rows.size(0), engine.config.total_num_primes, key_rows.size(-1))
    )
    full.index_copy_(
        1,
        torch.tensor(prime_ids, dtype=torch.long, device=key_rows.device),
        key_rows,
    )
    return full


def ntt_to_coefficient(
    engine: Engine,
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    depth: int,
    prime_ids: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse-transform two NTT/Montgomery ``[*batch, row, N]`` polynomials to standard coefficients."""

    value = Ciphertext(
        data=torch.stack((first, second)),
        depth=depth,
        scale=1.0,
        prime_ids=prime_ids,
        polynomial_domain="ntt",
        modulus_basis="Q",
        residue_representation="montgomery",
    )
    result = engine.ntt_domain_to_coefficient_domain(value)
    return result.c0, result.c1


def coefficient_ciphertext(
    engine: Engine, ciphertext: Ciphertext
) -> Ciphertext:
    if ciphertext.polynomial_domain == "coefficient":
        return ciphertext
    return engine.ntt_domain_to_coefficient_domain(ciphertext)


def secret_product(
    engine: Engine, ciphertext: Ciphertext, secret: SecretKey
) -> torch.Tensor:
    r"""Return the coefficient-domain standard residues of $c_1 s$ in the ciphertext rows."""

    ntt = (
        ciphertext
        if ciphertext.polynomial_domain == "ntt"
        else engine.coefficient_domain_to_ntt_domain(ciphertext)
    )
    c1 = ntt.c1
    rows = (
        secret_rows(secret, ciphertext.prime_ids).expand(c1.shape).contiguous()
    )
    product = engine.rns_context(c1.device).montgomery_mul(
        c1.contiguous(), rows, prime_ids=ciphertext.prime_ids
    )
    return ntt_to_coefficient(
        engine,
        product,
        product,
        depth=ciphertext.depth,
        prime_ids=ciphertext.prime_ids,
    )[0]

r"""Sample RNS polynomials from Engine random streams and size noise-flooding distributions.

Noise flooding adds a fresh discrete Gaussian $e_{\mathrm{flood}}$ of standard deviation $\sigma$ to a decryption phase whose error $e$ satisfies $\|e\|_\infty\le B$. For one coefficient, the statistical distance between $e+e_{\mathrm{flood}}$ and $e_{\mathrm{flood}}$ is at most $B/(\sigma\sqrt{2\pi})$; with $\sigma=2^\lambda B$ it is below $2^{-\lambda}$, and the distances of all revealed coefficients add. The added noise lowers the precision of the decrypted coefficients by $\lambda$ bits relative to $B$.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from fhelium.backend.random.stream import RandomStream, advance_
from fhelium.backend.rns.context import RnsContext
from fhelium.native.wrapper import random_ops, rns_ops

_SMOOTHING_SIGMA = math.sqrt(math.log(2 + 2.0**129) / math.pi) / math.sqrt(
    2 * math.pi
)
r"""Smoothing parameter $\eta_\epsilon(\mathbb{Z})$ for $\epsilon=2^{-128}$, as a standard deviation."""

_DIGIT_BASE = 4
"""Base $b$ between the scaled components of a wide discrete Gaussian sample."""


@dataclass(frozen=True)
class FloodingProfile:
    r"""Noise-flooding distribution for decryption with a known phase-error bound.

    ``noise_bound`` is the bound $B$ on the decryption error $\|\langle c,s\rangle-\Delta m\|_\infty$ of the ciphertexts to be decrypted, ``statistical_security`` is $\lambda$, and ``source`` records whether $B$ was given by the caller or measured with :meth:`Engine.measure_flooding_profile <fhelium.eager.Engine.measure_flooding_profile>`. The flooding noise has standard deviation $\sigma=2^\lambda B$.
    """

    noise_bound: float
    statistical_security: int
    source: Literal["given", "measured"] = "given"

    @property
    def sigma(self) -> float:
        r"""Standard deviation $\sigma=2^\lambda B$ of the flooding noise."""
        return math.ldexp(self.noise_bound, self.statistical_security)

    @property
    def noise_bits(self) -> float:
        r"""$\log_2 B$."""
        return math.log2(self.noise_bound)

    @property
    def precision_loss_bits(self) -> int:
        r"""Bits $\lambda=\log_2(\sigma/B)$ by which flooding raises the coefficient error above $B$."""
        return self.statistical_security

    def slot_error_bits(self, scale: float, ring_dimension: int) -> float:
        r"""Return $\log_2(\sigma\sqrt{N}/\Delta)$, the root-mean-square slot error that flooding adds at actual scale $\Delta$.

        Each decoded slot $\sum_k e_k\zeta^k/\Delta$ of independent coefficients $e_k$ with standard deviation $\sigma$ has mean square $N\sigma^2/\Delta^2$.
        """
        return math.log2(self.sigma * math.sqrt(ring_dimension) / scale)


def flooding_profile(
    noise_bits: float | None = None,
    *,
    noise_bound: float | None = None,
    statistical_security: int = 40,
) -> FloodingProfile:
    r"""Return the flooding profile for a caller-given phase-error bound $B$.

    Give $B$ either as ``noise_bits`` $=\log_2 B$ or directly as ``noise_bound``. ``statistical_security`` is $\lambda$ in $\sigma=2^\lambda B$.
    """
    if (noise_bits is None) == (noise_bound is None):
        raise ValueError("Give exactly one of noise_bits and noise_bound")
    bound = 2.0**noise_bits if noise_bits is not None else float(noise_bound)  # type: ignore[arg-type]
    if not bound > 0 or statistical_security < 0:
        raise ValueError(
            "The noise bound must be positive and statistical_security nonnegative"
        )
    return FloodingProfile(bound, int(statistical_security), "given")


def _gaussian_components(sigma: float) -> tuple[int, float]:
    r"""Return the component count $K$ and component deviation $\sigma_c$ with $\sigma^2=\sigma_c^2\sum_{k<K}b^{2k}$ and $\sigma_c\ge b\,\eta_\epsilon$ when $K>1$."""
    floor = _DIGIT_BASE * _SMOOTHING_SIGMA
    count = 1
    while True:
        weight = sum(_DIGIT_BASE ** (2 * k) for k in range(count + 1))
        if sigma / math.sqrt(weight) < floor:
            break
        count += 1
    weight = sum(_DIGIT_BASE ** (2 * k) for k in range(count))
    return count, sigma / math.sqrt(weight)


def sample_discrete_gaussian_residues(
    stream: RandomStream,
    rns: RnsContext,
    shape: Sequence[int],
    prime_ids: tuple[int, ...],
    sigma: float,
) -> torch.Tensor:
    r"""Sample a centered discrete Gaussian of standard deviation ``sigma`` as standard residues ``[*batch, limb, N]``.

    The sample is $e=\sum_{k<K}b^k y_k$ for $b=4$ and independent $y_k$ from the discrete Gaussian of deviation $\sigma_c$ (the stream's table sampler), with $\sigma^2=\sigma_c^2\sum_k b^{2k}$, accumulated modulo every prime by Horner's rule, so $\sigma$ is not limited by 64-bit integers or binary64. For $K>1$, $\sigma_c\ge b\,\eta_\epsilon(\mathbb{Z})$ with $\epsilon=2^{-128}$; by the convolution theorem for discrete Gaussians (Peikert, CRYPTO 2010, Theorem 3.1) each accumulation step then stays within statistical distance $O(\epsilon)$ of the discrete Gaussian of the accumulated deviation. Every component consumes one nonce.
    """
    count, component = _gaussian_components(float(sigma))
    params = rns.rns_parameters_for_prime_ids(prime_ids)
    table = random_ops.gaussian_cdt_table(component).to(stream.device)
    base = rns.integer_scalar_parameters(_DIGIT_BASE, prime_ids)
    out = torch.zeros(
        (*shape[:-1], len(prime_ids), shape[-1]),
        dtype=rns.dtype,
        device=stream.device,
    )
    for k in range(count):
        if k:
            out = rns_ops.montgomery_mul_row_scalars_standard(out, base, params)
        random_ops.add_discrete_gaussian_(out, stream.seed, table, params)
        advance_(stream.seed)
    return out


def sample_uniform_integer_residues(
    stream: RandomStream,
    rns: RnsContext,
    shape: Sequence[int],
    prime_ids: tuple[int, ...],
    bits: int,
) -> torch.Tensor:
    r"""Sample integers uniform on $[-2^b,2^b)$ for $b=$ ``bits`` as standard residues ``[*batch, limb, N]``.

    One ChaCha20 keystream call at the stream nonce supplies $K=\lceil(b+1)/32\rceil$ words $w_k$ per coefficient. The integer is $(t-2^{u-1})2^{32(K-1)}+\sum_{k=1}^{K-1}w_k2^{32(K-1-k)}$, where $t$ is the low $u=b+1-32(K-1)$ bits of $w_0$, accumulated modulo every prime by Horner's rule without forming the integer. The call consumes one nonce.
    """
    width = int(bits) + 1
    count = -(-width // 32)
    top = width - 32 * (count - 1)
    elements = math.prod(shape)
    words = random_ops.chacha20_keystream(
        stream.seed, 0, -(-count * elements // 16)
    )
    advance_(stream.seed)
    words = (
        words.reshape(-1)[: count * elements]
        .view(torch.int32)
        .to(torch.int64)
        .bitwise_and_(0xFFFFFFFF)
        .reshape(count, *shape)
    )
    params = rns.rns_parameters_for_prime_ids(prime_ids)
    twice_modulus = params[0]
    shift = rns.integer_scalar_parameters(1 << 32, prime_ids)

    def lift(chunk: torch.Tensor) -> torch.Tensor:
        residues = rns_ops.lift_integer_coefficients(chunk, twice_modulus)
        rns_ops.reduce_to_standard_(residues, params)
        return residues

    out = lift(words[0].bitwise_and((1 << top) - 1) - (1 << (top - 1)))
    for k in range(1, count):
        out = rns_ops.montgomery_mul_row_scalars_standard(out, shift, params)
        out = rns_ops.add_standard(out, lift(words[k]), params)
    return out


__all__ = [
    "FloodingProfile",
    "flooding_profile",
    "sample_discrete_gaussian_residues",
    "sample_uniform_integer_residues",
]

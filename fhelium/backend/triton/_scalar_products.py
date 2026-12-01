r"""Integer scalar products of RNS terms on int8 tensor cores.

For terms $x_k$ with int32 residues below $2^{30}$ and an integer matrix
$W\in\mathbb{Z}^{G\times K}$, the kernel computes for every prime row $q$

$$y_g=\sum_k \bar W_{gk}\,x_k \bmod q,\qquad \bar W_{gk}=W_{gk}\bmod q\in[-q/2,q/2).$$

Each residue splits into four bytes $x=\sum_{i<4}256^i x_i$ and each centered
weight into $D$ balanced digits $\bar W=\sum_{a<D}256^a w_a$ with
$w_a\in[-128,127]$. With shifted bytes $\tilde x_i=x_i-128$,

$$\sum_k\bar W_{gk}x_k=\sum_{n=0}^{D+2}256^n\!\!\sum_{a+i=n}\sum_k w_{a,gk}\tilde x_{i,k}
+128\cdot\mathtt{0x01010101}\sum_k\bar W_{gk}.$$

Every inner sum is an int8 product with int32 accumulation; a diagonal $n$
holds at most four products, so $4\cdot2^{14}K<2^{31}$ bounds one launch to
$K\le 2^{14}$ terms and longer sums accumulate over launches. The digit
planes and the row-sum corrections of each prime row are prepared from the
int64 weights by Tensor operations before the launch; the kernel reduces
$\sum_n 256^n(\cdot)$ modulo $q$ in its epilogue.

Mixes with fewer than ``SMALL_LIMIT`` groups or terms would mostly multiply
tile padding, so they accumulate $(W_{gk}\bmod q)\,x_k<2^{60}$ in int64 on
CUDA cores and reduce after every four terms.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from ._launch import PreparedKernel

TERM_CHUNK = 1 << 14
# Mixes with fewer groups or terms than this use CUDA-core int64 products.
SMALL_LIMIT = 16
_SMALL_BLOCK = 1024
_BM, _BN, _BK, _WARPS, _STAGES = 64, 128, 32, 8, 3


@triton.jit
def _scalar_products_kernel(
    w_ptr,
    c_ptr,
    x_ptr,
    y_ptr,
    q_ptr,
    G,
    K,
    L,
    N,
    ROWS,
    q_stride,
    D: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Group tiles of one column tile are adjacent and share its term reads.
    tiles_m = tl.cdiv(G, BM)
    pid_m = tl.program_id(0) % tiles_m
    pid_n = tl.program_id(0) // tiles_m
    comp = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    # BN divides N, so the tile lies in one prime row.
    row = ((pid_n * BN) // N) % ROWS
    q = tl.load(q_ptr + row * q_stride).to(tl.int64) >> 1
    acc0 = tl.zeros((BM, BN), dtype=tl.int32)
    acc1 = tl.zeros((BM, BN), dtype=tl.int32)
    acc2 = tl.zeros((BM, BN), dtype=tl.int32)
    acc3 = tl.zeros((BM, BN), dtype=tl.int32)
    acc4 = tl.zeros((BM, BN), dtype=tl.int32)
    acc5 = tl.zeros((BM, BN), dtype=tl.int32)
    acc6 = tl.zeros((BM, BN), dtype=tl.int32)
    plane = G * K
    w_base = w_ptr + row.to(tl.int64) * (D * plane)
    # x is [C, K, L] and y is [C, G, L], both contiguous.
    x_base = x_ptr + comp.to(tl.int64) * K * L
    for k0 in range(0, K, BK):
        kk = k0 + rk
        wmask = (rm[:, None] < G) & (kk[None, :] < K)
        woff = rm[:, None] * K + kk[None, :]
        w0 = tl.load(w_base + woff, mask=wmask, other=0)
        if D > 1:
            w1 = tl.load(w_base + plane + woff, mask=wmask, other=0)
        if D > 2:
            w2 = tl.load(w_base + 2 * plane + woff, mask=wmask, other=0)
        if D > 3:
            w3 = tl.load(w_base + 3 * plane + woff, mask=wmask, other=0)
        xmask = (kk[:, None] < K) & (rn[None, :] < L)
        x = tl.load(
            x_base + kk[:, None].to(tl.int64) * L + rn[None, :],
            mask=xmask,
            other=0,
        )
        x0 = ((x & 255) - 128).to(tl.int8)
        x1 = (((x >> 8) & 255) - 128).to(tl.int8)
        x2 = (((x >> 16) & 255) - 128).to(tl.int8)
        x3 = (((x >> 24) & 255) - 128).to(tl.int8)
        acc0 = tl.dot(w0, x0, acc0, out_dtype=tl.int32)
        acc1 = tl.dot(w0, x1, acc1, out_dtype=tl.int32)
        acc2 = tl.dot(w0, x2, acc2, out_dtype=tl.int32)
        acc3 = tl.dot(w0, x3, acc3, out_dtype=tl.int32)
        if D > 1:
            acc1 = tl.dot(w1, x0, acc1, out_dtype=tl.int32)
            acc2 = tl.dot(w1, x1, acc2, out_dtype=tl.int32)
            acc3 = tl.dot(w1, x2, acc3, out_dtype=tl.int32)
            acc4 = tl.dot(w1, x3, acc4, out_dtype=tl.int32)
        if D > 2:
            acc2 = tl.dot(w2, x0, acc2, out_dtype=tl.int32)
            acc3 = tl.dot(w2, x1, acc3, out_dtype=tl.int32)
            acc4 = tl.dot(w2, x2, acc4, out_dtype=tl.int32)
            acc5 = tl.dot(w2, x3, acc5, out_dtype=tl.int32)
        if D > 3:
            acc3 = tl.dot(w3, x0, acc3, out_dtype=tl.int32)
            acc4 = tl.dot(w3, x1, acc4, out_dtype=tl.int32)
            acc5 = tl.dot(w3, x2, acc5, out_dtype=tl.int32)
            acc6 = tl.dot(w3, x3, acc6, out_dtype=tl.int32)
    # sum_n 256^n acc_n = low + 2^24 high with |low|, |high| < 2^55.
    low = (
        acc0.to(tl.int64) + acc1.to(tl.int64) * 256 + acc2.to(tl.int64) * 65536
    )
    high = (
        acc3.to(tl.int64) + acc4.to(tl.int64) * 256 + acc5.to(tl.int64) * 65536
    )
    if D > 3:
        high += acc6.to(tl.int64) * 16777216
    high = high % q
    correction = tl.load(c_ptr + row * G + rm, mask=rm < G, other=0)
    total = (high * (16777216 % q) + low + correction[:, None]) % q
    total = tl.where(total < 0, total + q, total)
    ymask = (rm[:, None] < G) & (rn[None, :] < L)
    yoff = (
        comp.to(tl.int64) * G * L + rm[:, None].to(tl.int64) * L + rn[None, :]
    )
    if ACCUMULATE:
        total = total + tl.load(y_ptr + yoff, mask=ymask, other=0).to(tl.int64)
        total = tl.where(total >= q, total - q, total)
    tl.store(y_ptr + yoff, total.to(tl.int32), mask=ymask)


@triton.jit
def _small_scalar_products_kernel(
    w_ptr,
    x_ptr,
    y_ptr,
    q_ptr,
    G,
    K,
    L,
    N,
    ROWS,
    q_stride,
    BLOCK: tl.constexpr,
):
    # Products (W mod q) x < 2^60 accumulate four at a time before reduction.
    pid = tl.program_id(0)
    comp = tl.program_id(1).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < L
    row = ((pid * BLOCK) // N) % ROWS
    q = tl.load(q_ptr + row * q_stride).to(tl.int64) >> 1
    w_row = w_ptr + row.to(tl.int64) * G * K
    for g in range(G):
        total = tl.zeros((BLOCK,), dtype=tl.int64)
        for k in range(K):
            w = tl.load(w_row + g * K + k)
            x = tl.load(
                x_ptr + (comp * K + k) * L + offsets,
                mask=mask,
                other=0,
            ).to(tl.int64)
            total += w * x
            if k % 4 == 3:
                total = total % q
        total = total % q
        tl.store(
            y_ptr + (comp * G + g) * L + offsets,
            total.to(tl.int32),
            mask=mask,
        )


def _kernel_source(name: str) -> Any:
    return globals()[name]


def digit_count(weight_bits: int) -> int:
    """Fewest balanced base-256 digits that represent every $|W|<2^b$, at most four."""

    count = 1
    while count < 4 and 127 * (256**count - 1) // 255 < (1 << weight_bits) - 1:
        count += 1
    return count


def weight_digits(
    weights: torch.Tensor, parameters: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return int8 digit planes ``[rows, D, G, K]`` and corrections ``[rows, G]``.

    Row $q$ uses the centered weights $\bar W=W\bmod q\in[-q/2,q/2)$; the
    correction is $128\cdot\mathtt{0x01010101}\sum_k\bar W_{gk}\bmod q$.
    """

    q = (parameters[0].to(torch.int64) >> 1).reshape(-1, 1, 1)
    w = torch.remainder(weights.unsqueeze(0), q)
    w = torch.where(w > q // 2, w - q, w)
    shift = torch.remainder(torch.full_like(q, 2155905152), q)
    correction = torch.remainder(
        torch.remainder(w.sum(-1, keepdim=True), q) * shift, q
    ).squeeze(-1)
    digits = []
    for _ in range(count):
        d = ((w + 128) & 255) - 128
        digits.append(d.to(torch.int8))
        w = (w - d) >> 8
    return torch.stack(digits, 1), correction


def sum_integer_scalar_products(
    x: torch.Tensor,
    weights: torch.Tensor,
    parameters: torch.Tensor,
    weight_bits: int,
    builder,
) -> torch.Tensor:
    """Return ``[C, G, *inner]`` for terms ``x`` of shape ``[C, K, *inner]``."""

    comps, terms = x.shape[:2]
    inner = x.shape[2:]
    groups = weights.size(0)
    rows, n = inner[-2], inner[-1]
    length = x[0, 0].numel()
    count = digit_count(weight_bits)
    out = torch.empty((comps, groups, *inner), dtype=x.dtype, device=x.device)
    if min(groups, terms) < SMALL_LIMIT:
        q = (parameters[0].to(torch.int64) >> 1).reshape(-1, 1, 1)
        reduced = torch.remainder(weights.unsqueeze(0), q).contiguous()
        grid = (triton.cdiv(length, _SMALL_BLOCK), comps)
        kernel = builder.memo(
            (_small_scalar_products_kernel, grid),
            lambda: PreparedKernel(
                _small_scalar_products_kernel,
                grid,
                num_warps=4,
                num_stages=1,
                source=(_kernel_source, "_small_scalar_products_kernel"),
            ),
        )
        with torch.cuda.device(x.device):
            kernel(
                reduced,
                x,
                out,
                parameters,
                groups,
                terms,
                length,
                n,
                rows,
                parameters.stride(1),
                _SMALL_BLOCK,
                stream=torch.cuda.current_stream(x.device).cuda_stream,
            )
        return out
    grid = (triton.cdiv(groups, _BM) * triton.cdiv(length, _BN), comps)
    kernel = builder.memo(
        (_scalar_products_kernel, grid),
        lambda: PreparedKernel(
            _scalar_products_kernel,
            grid,
            num_warps=_WARPS,
            num_stages=_STAGES,
            source=(_kernel_source, "_scalar_products_kernel"),
        ),
    )
    with torch.cuda.device(x.device):
        for start in range(0, terms, TERM_CHUNK):
            stop = min(terms, start + TERM_CHUNK)
            planes, correction = weight_digits(
                weights[:, start:stop].contiguous(), parameters, count
            )
            kernel(
                planes,
                correction,
                x[:, start:stop].contiguous(),
                out,
                parameters,
                groups,
                stop - start,
                length,
                n,
                rows,
                parameters.stride(1),
                count,
                start > 0,
                _BM,
                _BN,
                _BK,
                stream=torch.cuda.current_stream(x.device).cuda_stream,
            )
    return out


__all__ = ["TERM_CHUNK", "digit_count", "sum_integer_scalar_products"]

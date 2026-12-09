r"""Integer scalar products of RNS ciphertext terms.

``fhelium_rns.sum_integer_scalar_products`` maps $K$ terms $x_k$ and an
integer matrix $W\in\mathbb{Z}^{G\times K}$ to

$$y_g=\sum_{k=0}^{K-1}(W_{gk}\bmod q_i)\,x_k\bmod q_i$$

for every component, coefficient and active prime $q_i$. The map is linear
over $\mathbb{Z}_{q_i}$ with unscaled integer coefficients, so it applies to
coefficient and NTT residues in standard or Montgomery representation alike.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec

import torch

from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.lowering import ExecBuilder
from fhelium.backend.resources import BoundResource
from fhelium.native.wrapper import rns_ops


def reference_integer_scalar_products(
    x: torch.Tensor, weights: torch.Tensor, parameters: torch.Tensor
) -> torch.Tensor:
    r"""Reference $y_g=\sum_k \bar W_{gk}x_k \bmod q$ for ``x`` of shape ``[C, K, *batch, rows, N]``.

    Centered weights $\bar W\in[-q/2,q/2)$ split into balanced base-$2^{16}$
    digits and residues into bytes. Every digit product is a binary64 matrix
    product whose entries are integers below $2^{23}K\le2^{53}$, so binary64
    represents them without rounding; the digit sums recombine with modular Horner steps in int64.
    """

    comps, terms = x.shape[:2]
    batch, rows, n = x.shape[2:-2], x.shape[-2], x.shape[-1]
    groups = weights.size(0)
    wide = x.dtype == torch.int64
    q = (parameters[0].to(torch.int64) >> 1).reshape(rows, 1, 1)
    w = torch.remainder(weights.to(torch.int64).unsqueeze(0), q)
    w = torch.where(w > q // 2, w - q, w)
    xr = x.to(torch.int64).movedim(-2, 0).movedim(2, 1).reshape(rows, terms, -1)
    byte_count = 8 if wide else 4
    digits = []
    for _ in range(4 if wide else 2):
        d = ((w + 32768) & 65535) - 32768
        digits.append(d.to(torch.float64))
        w = (w - d) >> 16
    sums: dict[int, torch.Tensor] = {}
    for i in range(byte_count):
        xb = ((xr >> (8 * i)) & 255).to(torch.float64)
        for a, d in enumerate(digits):
            product = torch.bmm(d, xb).to(torch.int64)
            n_index = 2 * a + i
            previous = sums.get(n_index)
            sums[n_index] = torch.remainder(
                product if previous is None else previous + product, q
            )
    # A shift by 2**step keeps the product of a residue below 2**63.
    step = 2 if wide else 8
    total = torch.zeros_like(sums[0])
    for n_index in sorted(sums, reverse=True):
        for _ in range(8 // step):
            total = torch.remainder(total << step, q)
        total = torch.remainder(total + sums[n_index], q)
    result = total.reshape(rows, groups, comps, *batch, n)
    return result.movedim(2, 0).movedim(1, -2).to(x.dtype)


def rowwise_integer_scalar_products(
    terms: list[torch.Tensor], weights: torch.Tensor, parameters: torch.Tensor
) -> torch.Tensor:
    r"""$y_g=\sum_k \bar W_{gk}x_k$ through native Montgomery row-scalar products.

    The row scalars $\bar W_{gk}R \bmod q$ follow from one Montgomery product
    of $W\bmod q$ with $R^2 \bmod q$; each term then costs one row-scalar
    product and one modular addition.
    """

    rows = terms[0].size(-2)
    groups, count = weights.shape
    q = (parameters[0].to(torch.int64) >> 1).reshape(rows, 1)
    reduced = torch.remainder(weights.reshape(1, -1), q).to(terms[0].dtype)
    scalars = rns_ops.montgomery_mul_row_scalars_standard(
        reduced.contiguous(), parameters[5].contiguous(), parameters
    ).reshape(rows, groups, count)
    outputs = []
    for g in range(groups):
        total = None
        for k in range(count):
            term = rns_ops.montgomery_mul_row_scalars_standard(
                terms[k], scalars[:, g, k].contiguous(), parameters
            )
            if total is None:
                total = term
            else:
                rns_ops.add_standard_(total, term, parameters)
        outputs.append(total)
    return torch.stack(outputs, 1)


@dataclass(frozen=True)
class IntegerScalarProductsImplementation:
    r"""Evaluate $y_g=\sum_k W_{gk}x_k \bmod q_i$ as an integer matrix product.

    Operands are the $K$ terms (or one value whose data axis 1 enumerates
    them), the int64 weights of shape ``[G, K]`` or ``[K]``, and the RNS
    parameters of the active rows. CUDA int32 residues use the Triton kernels
    of :mod:`fhelium.backend.triton._scalar_products`: int8 tensor-core
    products with ``weight_bits`` (default 31) selecting the weight digit
    count, or int64 products for mixes with fewer than 16 groups or terms.
    Other GPU cases (int64 residues, HIP) use native Montgomery row-scalar
    products term by term, and CPU uses the binary64 digit-product reference.
    A 2-D weight matrix inserts the group axis at data axis 1.
    """

    name: str = "integer-scalar-products"
    operations: tuple[str, ...] = ("fhelium_rns.sum_integer_scalar_products",)
    supports_in_place: bool = False

    def resource_requirements(self, invocation: OperationInvocation):
        return ()

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del resources
        *terms, weights, parameters = values
        matrix = weights.to(torch.int64).reshape(-1, weights.size(-1))
        sequence = len(terms) == matrix.size(1)
        if terms[0].device.type == "cuda" and (
            torch.version.hip is not None or terms[0].dtype == torch.int64
        ):
            parts = (
                [t.contiguous() for t in terms]
                if sequence
                else list(terms[0].movedim(1, 0).contiguous())
            )
            result = rowwise_integer_scalar_products(parts, matrix, parameters)
            return (result if weights.dim() == 2 else result[:, 0],)
        x = (torch.stack(terms, 1) if sequence else terms[0]).contiguous()
        if (
            x.device.type == "cuda"
            and torch.version.hip is None
            and x.dtype == torch.int32
            and find_spec("triton") is not None
        ):
            from fhelium.backend.triton._scalar_products import (
                sum_integer_scalar_products,
            )

            result = sum_integer_scalar_products(
                x,
                matrix.contiguous(),
                parameters,
                int(invocation.attributes.get("weight_bits", 31)),
                builder,
            )
        else:
            result = reference_integer_scalar_products(x, matrix, parameters)
        return (result if weights.dim() == 2 else result[:, 0],)


__all__ = [
    "IntegerScalarProductsImplementation",
    "reference_integer_scalar_products",
]

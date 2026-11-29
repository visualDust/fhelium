"""MLIR context, modulus-chain attribute and typed value state for CKKS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from fhelium._mlir import ir
from fhelium._mlir.dialects import fhelium_ckks as ckks_dialect
from fhelium.config import CkksConfig

DOMAINS = ("coefficient", "ntt")
RESIDUES = ("standard", "montgomery")
ENCODINGS = ("integer_coefficients", "rns")
BASES = ("Q", "QP")
LAYOUTS = ("cyclic", "contiguous", "strided_sparse")

_passes_registered = False


class ValueState(NamedTuple):
    """State recorded in a ``fhelium_ckks`` ciphertext or plaintext type.

    ``kind`` is ``"ciphertext"``, ``"plaintext"``, ``"compressed_plaintext"``
    or ``None`` for other types. Depth ``-1`` and scale ``0`` denote an
    unassigned depth and scale. ``compression_layout`` and ``unique_count``
    describe compressed plaintexts.
    """

    kind: str | None
    depth: int
    scale: float
    polynomial_domain: str
    residue_representation: str
    representation: str | None
    component_count: int
    modulus_basis: str
    batch_shape: tuple[int, ...]
    compression_layout: str | None
    unique_count: int


_KINDS = (None, "ciphertext", "plaintext", "compressed_plaintext")


def value_state(type_: ir.Type) -> ValueState:
    """Read the value state of an MLIR type in one native call."""

    (
        kind,
        depth,
        scale,
        domain,
        residues,
        encoding,
        components,
        basis,
        batch,
        layout,
        unique,
    ) = ckks_dialect.value_state(type_)
    return ValueState(
        _KINDS[kind],
        depth,
        scale,
        DOMAINS[domain],
        RESIDUES[residues],
        ENCODINGS[encoding] if kind == 2 else "rns" if kind == 3 else None,
        components,
        BASES[basis],
        tuple(batch),
        LAYOUTS[layout] if kind == 3 else None,
        unique,
    )


def create_context() -> ir.Context:
    """Create an MLIR context with the FHElium dialects loaded and passes registered."""

    global _passes_registered
    context = ir.Context()
    ckks_dialect.register_dialects(context)
    if not _passes_registered:
        ckks_dialect.register_passes()
        _passes_registered = True
    return context


def chain_attribute(context: ir.Context, config: CkksConfig) -> ir.Attribute:
    r"""Return ``#fhelium_ckks.chain`` for ``config``.

    The attribute records the Q and P primes, the Q basis of every depth,
    default scales, the binary64 rescale ratios $\rho_d=D_d/R_d$ that Eager
    divides actual scales by, the ring dimension and the Galois generator.
    """

    offsets = [0]
    ids: list[int] = []
    for basis in config.q_bases:
        ids.extend(basis)
        offsets.append(len(ids))
    divisors = [
        float(config.rescale_divisor(depth))
        for depth in range(config.max_depth)
    ]
    return ckks_dialect.chain(
        context,
        list(config.q_moduli),
        list(config.p_moduli),
        offsets,
        ids,
        [float(scale) for scale in config.scales],
        [*divisors, 1.0],
        config.N,
        config.galois_generator,
    )


def ciphertext_type(
    chain: ir.Attribute,
    *,
    depth: int,
    scale: float,
    polynomial_domain: str = "coefficient",
    residue_representation: str = "standard",
    component_count: int = 2,
    modulus_basis: str = "Q",
    batch_shape: Sequence[int] = (),
) -> ir.Type:
    return ckks_dialect.ciphertext_type(
        chain,
        depth,
        float(scale),
        DOMAINS.index(polynomial_domain),
        RESIDUES.index(residue_representation),
        component_count,
        BASES.index(modulus_basis),
        list(batch_shape),
    )


def plaintext_type(
    chain: ir.Attribute,
    *,
    depth: int,
    scale: float,
    representation: str,
    polynomial_domain: str = "coefficient",
    residue_representation: str = "standard",
    modulus_basis: str = "Q",
    batch_shape: Sequence[int] = (),
) -> ir.Type:
    return ckks_dialect.plaintext_type(
        chain,
        depth,
        float(scale),
        ENCODINGS.index(representation),
        DOMAINS.index(polynomial_domain),
        RESIDUES.index(residue_representation),
        BASES.index(modulus_basis),
        list(batch_shape),
    )


def compressed_plaintext_type(
    chain: ir.Attribute,
    *,
    depth: int,
    scale: float,
    polynomial_domain: str,
    residue_representation: str,
    compression_layout: str,
    unique_count: int,
    modulus_basis: str = "Q",
    batch_shape: Sequence[int] = (),
) -> ir.Type:
    return ckks_dialect.compressed_plaintext_type(
        chain,
        depth,
        float(scale),
        DOMAINS.index(polynomial_domain),
        RESIDUES.index(residue_representation),
        LAYOUTS.index(compression_layout),
        unique_count,
        BASES.index(modulus_basis),
        list(batch_shape),
    )


def key_type(
    context: ir.Context,
    role: str,
    prime_ids: Sequence[int] = (),
    digit_prime_ids: Sequence[Sequence[int]] = (),
) -> ir.Type:
    """Return ``!fhelium_ckks.key`` with the key's row and digit layout."""

    offsets = [0]
    ids: list[int] = []
    for digit in digit_prime_ids:
        ids.extend(digit)
        offsets.append(len(ids))
    return ckks_dialect.key_type(
        context,
        role,
        list(prime_ids),
        offsets if digit_prime_ids else [],
        ids,
    )


_ELEMENT_TYPES = {
    torch.float64: ir.F64Type.get,
    torch.float32: ir.F32Type.get,
    torch.float16: ir.F16Type.get,
    torch.bfloat16: ir.BF16Type.get,
    torch.int64: lambda: ir.IntegerType.get_signless(64),
    torch.int32: lambda: ir.IntegerType.get_signless(32),
    torch.int16: lambda: ir.IntegerType.get_signless(16),
    torch.int8: lambda: ir.IntegerType.get_signless(8),
    torch.uint8: lambda: ir.IntegerType.get_unsigned(8),
    torch.bool: lambda: ir.IntegerType.get_signless(1),
    torch.complex128: lambda: ir.ComplexType.get(ir.F64Type.get()),
    torch.complex64: lambda: ir.ComplexType.get(ir.F32Type.get()),
}


def tensor_type(tensor: torch.Tensor) -> ir.Type:
    """Return the ranked builtin Tensor type of a public Tensor."""

    return ir.RankedTensorType.get(
        list(tensor.shape), _ELEMENT_TYPES[tensor.dtype]()
    )

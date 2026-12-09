"""MLIR context, CKKS module parameter attributes and typed value state."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, cast

import torch

from fhelium._mlir import ir
from fhelium._mlir.dialects import fhelium_ckks as ckks_dialect
from fhelium.config import CkksParameters

DOMAINS = ("coefficient", "ntt")
RESIDUES = ("standard", "montgomery")
ENCODINGS = ("integer_coefficients", "rns")
BASES = ("Q", "QP")
LAYOUTS = ("cyclic", "contiguous", "strided_sparse")

_passes_registered = False


class ValueState(NamedTuple):
    """State recorded in a ``fhelium_ckks`` ciphertext or plaintext type.

    ``kind`` is ``"ciphertext"``, ``"plaintext"``, ``"compressed_plaintext"``
    or ``None`` for other types. ``prime_ids`` is the Q basis of the value;
    a QP value additionally holds the auxiliary rows of the module's prime
    pool, which the type does not list. An empty basis and scale ``0`` denote
    an unassigned basis and scale. ``compression_layout`` and ``unique_count``
    describe compressed plaintexts.
    """

    kind: str | None
    prime_ids: tuple[int, ...]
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
        prime_ids,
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
        tuple(prime_ids),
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


def primes_attribute(
    context: ir.Context, parameters: CkksParameters
) -> ir.Attribute:
    """Return ``#fhelium_ckks.primes`` with the prime pool and ring dimension of ``parameters``."""

    return ckks_dialect.primes(
        context, list(parameters.primes), parameters.ring.N
    )


def chain_attribute(
    context: ir.Context, parameters: CkksParameters
) -> ir.Attribute:
    r"""Return ``#fhelium_ckks.chain`` for the modulus chain of ``parameters``.

    The attribute records the prime ids of every chain basis, default scales,
    the binary64 rescale ratios $\rho_i=D_i/R_i$ from basis $i$ to $i-1$ that
    Eager divides actual scales by, and the listed auxiliary primes of the
    default key layouts when the chain gives them.
    """

    chain = parameters.chain
    offsets = [0]
    ids: list[int] = []
    for basis in chain:
        ids.extend(basis)
        offsets.append(len(ids))
    divisors = [
        float(parameters.rescale_divisor(chain[i]))
        for i in range(1, len(chain))
    ]
    auxiliary_offsets: list[int] | None = None
    auxiliary_ids: list[int] = []
    if chain.auxiliary is not None:
        auxiliary_offsets = [0]
        for primes in chain.auxiliary:
            auxiliary_ids.extend(primes)
            auxiliary_offsets.append(len(auxiliary_ids))
    return ckks_dialect.chain(
        context,
        offsets,
        ids,
        [float(scale) for scale in chain.scales],
        [1.0, *divisors],
        auxiliary_offsets,
        auxiliary_ids,
    )


def set_module_parameters(
    module: ir.Operation, parameters: CkksParameters
) -> None:
    """Attach ``fhelium_ckks.primes`` and ``fhelium_ckks.chain`` of ``parameters`` to a module operation."""

    context = module.context
    module.attributes["fhelium_ckks.primes"] = primes_attribute(
        context, parameters
    )
    module.attributes["fhelium_ckks.chain"] = chain_attribute(
        context, parameters
    )


def ciphertext_type(
    context: ir.Context,
    *,
    prime_ids: Sequence[int],
    scale: float,
    polynomial_domain: str = "coefficient",
    residue_representation: str = "standard",
    component_count: int = 2,
    modulus_basis: str = "Q",
    batch_shape: Sequence[int] = (),
) -> ir.Type:
    return ckks_dialect.ciphertext_type(
        context,
        list(prime_ids),
        float(scale),
        DOMAINS.index(polynomial_domain),
        RESIDUES.index(residue_representation),
        component_count,
        BASES.index(modulus_basis),
        list(batch_shape),
    )


def plaintext_type(
    context: ir.Context,
    *,
    prime_ids: Sequence[int],
    scale: float,
    representation: str,
    polynomial_domain: str = "coefficient",
    residue_representation: str = "standard",
    modulus_basis: str = "Q",
    batch_shape: Sequence[int] = (),
) -> ir.Type:
    return ckks_dialect.plaintext_type(
        context,
        list(prime_ids),
        float(scale),
        ENCODINGS.index(representation),
        DOMAINS.index(polynomial_domain),
        RESIDUES.index(residue_representation),
        BASES.index(modulus_basis),
        list(batch_shape),
    )


def compressed_plaintext_type(
    context: ir.Context,
    *,
    prime_ids: Sequence[int],
    scale: float,
    polynomial_domain: str,
    residue_representation: str,
    compression_layout: str,
    unique_count: int,
    modulus_basis: str = "Q",
    batch_shape: Sequence[int] = (),
) -> ir.Type:
    return ckks_dialect.compressed_plaintext_type(
        context,
        list(prime_ids),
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


def attribute(value: object) -> ir.Attribute:
    """A requirement value or decision record as an MLIR attribute."""
    if value is None:
        return ir.UnitAttr.get()
    if isinstance(value, bool):
        return ir.BoolAttr.get(value)
    if isinstance(value, int):
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)
    if isinstance(value, float):
        return ir.FloatAttr.get_f64(value)
    if isinstance(value, str):
        return ir.StringAttr.get(value)
    if isinstance(value, dict):
        return ir.DictAttr.get(
            {key: attribute(item) for key, item in value.items()}
        )
    return ir.ArrayAttr.get(
        [attribute(item) for item in cast(Sequence[object], value)]
    )

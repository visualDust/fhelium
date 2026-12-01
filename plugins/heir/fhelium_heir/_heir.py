"""Model of a HEIR CKKS-level module: scheme parameters, functions and value types.

The module is the output of ``heir-opt --mlir-to-ckks`` for the HEIR nightly recorded in :data:`HEIR_NIGHTLY`. A ciphertext type ``!lwe.lwe_ciphertext`` records its encoding scale exponent ``scaling_factor`` ($\\log_2$ of the nominal scale), the RNS basis of its ring and its component count; its HEIR level $\\ell$ is the number of ``moduliPerLevel`` groups covered by the basis minus one.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from ._syntax import Dialect, Number, Op, Params, Raw, Shaped, parse

HEIR_NIGHTLY = "nightly-2026.11.29"
"""HEIR nightly tag whose CKKS-level output syntax this plugin reads."""


class UnsupportedProgram(ValueError):
    """A HEIR module that the plugin does not translate."""


@dataclass(frozen=True)
class SchemeParam:
    """``#ckks.scheme_param``: ring degree, Q (level 0 first), P and the per-level prime counts."""

    logN: int
    Q: tuple[int, ...]
    P: tuple[int, ...]
    log_default_scale: int
    moduli_per_level: tuple[int, ...]

    @property
    def max_level(self) -> int:
        return len(self.moduli_per_level) - 1

    def level_of_limbs(self, limbs: int) -> int:
        """HEIR level of a basis that holds the first ``limbs`` primes of Q."""
        total = 0
        for level, count in enumerate(self.moduli_per_level):
            total += count
            if total == limbs:
                return level
        raise UnsupportedProgram(
            f"an RNS basis of {limbs} primes does not end on a level boundary"
        )


@dataclass(frozen=True)
class CiphertextType:
    level: int
    scale_bits: int
    size: int


@dataclass(frozen=True)
class PlaintextType:
    scale_bits: int


def _int(value: Any) -> int:
    if isinstance(value, Number):
        return int(value.value)
    raise UnsupportedProgram(f"expected an integer, found {value!r}")


def _ints(value: Any) -> tuple[int, ...]:
    if isinstance(value, list):
        return tuple(_int(item) for item in value)
    if isinstance(value, (Params, Dialect)):
        return tuple(_int(item) for _, item in value.params)
    values = getattr(value, "values", None)
    if values is not None:
        return tuple(int(item) for item in values)
    raise UnsupportedProgram(f"expected an integer list, found {value!r}")


def _encoding_bits(encoding: Any) -> int:
    if (
        not isinstance(encoding, Dialect)
        or encoding.name != "lwe.inverse_canonical_encoding"
    ):
        raise UnsupportedProgram(
            f"unsupported plaintext encoding {encoding!r}; the plugin reads "
            "CKKS inverse canonical encodings"
        )
    return _int(encoding.get("scaling_factor"))


def ring_degree(ring: Any) -> int:
    modulus = ring.get("polynomialModulus")
    text = " ".join(
        item.text if isinstance(item, Raw) else str(item)
        for _, item in getattr(modulus, "params", ())
    )
    match = re.search(r"x\*\*(\d+)", text)
    if not match:
        raise UnsupportedProgram(f"unsupported polynomial modulus {text!r}")
    return int(match.group(1))


def is_ciphertext(t: Any) -> bool:
    return isinstance(t, Dialect) and t.name == "lwe.lwe_ciphertext"


def is_plaintext(t: Any) -> bool:
    return isinstance(t, Dialect) and t.name == "lwe.lwe_plaintext"


def is_ciphertext_tensor(t: Any) -> bool:
    return isinstance(t, Shaped) and is_ciphertext(t.element)


@dataclass
class Module:
    """Functions and scheme parameters of a parsed HEIR CKKS module."""

    op: Op
    scheme: SchemeParam
    functions: dict[str, Op]

    def ciphertext_type(self, t: Any) -> CiphertextType:
        if not is_ciphertext(t):
            raise UnsupportedProgram(f"expected a ciphertext type, found {t!r}")
        if t.get("plaintext_space") is not None and t.get("encoding") is None:
            raise UnsupportedProgram(
                "ciphertext types use the pre-2026.11 `plaintext_space` "
                f"syntax; regenerate the input with HEIR {HEIR_NIGHTLY}"
            )
        space = t.get("ciphertext_space")
        ring = space.get("ring")
        basis = ring.get("coefficientType")
        limbs = len(basis.params)
        size = space.get("size")
        return CiphertextType(
            level=self.scheme.level_of_limbs(limbs),
            scale_bits=_encoding_bits(t.get("encoding")),
            size=2 if size is None else _int(size),
        )

    def plaintext_type(self, t: Any) -> PlaintextType:
        space = t.get("plaintext_space")
        return PlaintextType(_encoding_bits(space.get("encoding")))

    def functions_with_role(self, role: str) -> list[Op]:
        return [
            op
            for op in self.functions.values()
            if role in interface(op).get("roles", [])
        ]


def interface(function: Op) -> dict[str, Any]:
    value = function.attributes.get("heir.interface")
    return value if isinstance(value, dict) else {}


def symbol_name(function: Op) -> str:
    return function.properties["sym_name"]


def load_module(text: str) -> Module:
    """Parse HEIR generic CKKS output and read its scheme parameters."""

    op = parse(text)
    attributes = op.attributes
    if "scheme.bgv" in attributes or "scheme.bfv" in attributes:
        raise UnsupportedProgram(
            "BGV/BFV programs are not supported; the plugin translates CKKS"
        )
    param = attributes.get("ckks.schemeParam")
    if not isinstance(param, Dialect):
        raise UnsupportedProgram(
            "the module has no ckks.schemeParam; run `heir-opt --mlir-to-ckks`"
        )
    Q = _ints(param.get("Q"))
    per_level = param.get("moduliPerLevel")
    scheme = SchemeParam(
        logN=_int(param.get("logN")),
        Q=Q,
        P=_ints(param.get("P")),
        log_default_scale=_int(param.get("logDefaultScale")),
        moduli_per_level=(1,) * len(Q)
        if per_level is None
        else _ints(per_level),
    )
    functions = {}
    for child in op.regions[0].blocks[0].operations:
        if child.name == "func.func":
            functions[child.properties["sym_name"]] = child
    return Module(op, scheme, functions)


__all__ = [
    "HEIR_NIGHTLY",
    "CiphertextType",
    "Module",
    "PlaintextType",
    "SchemeParam",
    "UnsupportedProgram",
    "interface",
    "is_ciphertext",
    "is_ciphertext_tensor",
    "is_plaintext",
    "load_module",
    "ring_degree",
    "symbol_name",
]

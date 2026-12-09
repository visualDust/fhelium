"""Eager call specifications shared by MLIR execution and Python emission."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from ._ir import value_state


ENGINE_METHODS = {
    "to_montgomery": "standard_residues_to_montgomery_residues",
    "to_standard": "montgomery_residues_to_standard_residues",
    "to_ntt": "coefficient_domain_to_ntt_domain",
    "from_ntt": "ntt_domain_to_coefficient_domain",
    "add": "add",
    "subtract": "subtract",
    "negate": "negate",
    "multiply": "multiply",
    "multiply_plaintext": "multiply_plaintext",
    "add_plaintext": "add_plaintext",
}

KEY_SWITCH = ("output_domain", "moddown_rounding", "basis_conversion")


def attributes(op) -> dict[str, Any]:
    values = {}
    for name in op.attributes:
        attribute = op.attributes[name]
        value = getattr(attribute, "value", None)
        if value is None and hasattr(attribute, "__len__"):
            value = list(attribute)
        values[name] = value
    return values


@dataclass(frozen=True)
class Operand:
    index: int
    attribute: str | None = None


@dataclass(frozen=True)
class IntegerTerms:
    count: int


def _resolve(argument, operands) -> Any:
    if isinstance(argument, Operand):
        value = operands[argument.index]
        return (
            getattr(value, argument.attribute) if argument.attribute else value
        )
    if isinstance(argument, IntegerTerms):
        terms, weights = operands[:-1], operands[-1]
        return list(terms) if len(terms) == weights.shape[-1] else terms[0]
    if isinstance(argument, (list, tuple)):
        return type(argument)(_resolve(item, operands) for item in argument)
    return argument


def _source(argument, names) -> str:
    if isinstance(argument, Operand):
        return names[argument.index] + (
            f".{argument.attribute}" if argument.attribute else ""
        )
    if isinstance(argument, IntegerTerms):
        terms = ", ".join(names[:-1])
        return (
            f"([{terms}] if {argument.count} == {names[-1]}.shape[-1] "
            f"else {names[0]})"
        )
    if isinstance(argument, (list, tuple)):
        contents = ", ".join(_source(item, names) for item in argument)
        if isinstance(argument, list):
            return f"[{contents}]"
        return f"({contents},)" if contents else "()"
    return repr(argument)


@dataclass(frozen=True)
class EagerCall:
    method: str
    arguments: tuple
    options: dict = field(default_factory=dict)
    receiver: int | None = None
    multiple: bool = False

    def execute(self, engine, operands) -> list[object]:
        args = tuple(_resolve(value, operands) for value in self.arguments)
        kwargs = {
            key: _resolve(value, operands)
            for key, value in self.options.items()
        }
        if self.method == "reinterpret_scale":
            result = copy.copy(args[0])
            result.scale = kwargs["scale"]
        else:
            receiver = (
                engine if self.receiver is None else operands[self.receiver]
            )
            result = getattr(receiver, self.method)(*args, **kwargs)
        return list(result) if self.multiple else [result]

    def statements(self, results: list[str], names: list[str]) -> list[str]:
        if self.method == "reinterpret_scale":
            return [
                f"{results[0]} = copy.copy({names[0]})",
                f"{results[0]}.scale = {self.options['scale']!r}",
            ]
        receiver = "engine" if self.receiver is None else names[self.receiver]
        arguments = [
            *(_source(value, names) for value in self.arguments),
            *(
                f"{key}={_source(value, names)}"
                for key, value in self.options.items()
            ),
        ]
        target = ", ".join(results)
        if self.multiple and len(results) == 1:
            target += ","
        expression = f"{receiver}.{self.method}({', '.join(arguments)})"
        return [f"{target} = {expression}" if target else expression]


def eager_call(op) -> EagerCall:
    """Describe the Engine or value method used by one supported CKKS op."""

    name = op.name.removeprefix("fhelium_ckks.")
    attrs = attributes(op)
    operands: tuple[Operand, ...] = tuple(
        Operand(index) for index in range(len(op.operands))
    )

    def options(names=KEY_SWITCH):
        return {name: attrs[name] for name in names if name in attrs}

    method = ENGINE_METHODS.get(name)
    if method is not None:
        return EagerCall(method, operands)
    if name == "rotate_many":
        return EagerCall(
            "rotate_many_with_keys",
            (operands[0], list(operands[1:])),
            {"use_hoisting": attrs.get("use_hoisting", True), **options()},
            multiple=True,
        )
    if name in ("encode", "prepare_compressed"):
        kwargs = {
            "basis": attrs["prime_ids"],
            "scale": attrs["scale"],
            "device": Operand(0, "device"),
        }
        if name == "prepare_compressed":
            kwargs.update(
                modulus_basis=attrs.get("modulus_basis", "Q"),
                polynomial_domain=attrs.get("polynomial_domain", "ntt"),
            )
        return EagerCall(
            "encode" if name == "encode" else "prepare_compressed_plaintext",
            (operands[0],),
            kwargs,
        )
    if name == "to_rns":
        return EagerCall(
            "integer_coefficients_to_rns",
            operands,
            {"modulus_basis": attrs.get("modulus_basis", "Q")},
        )
    if name in ("rotate", "relinearize", "conjugate"):
        return EagerCall(
            "rotate_with_key" if name == "rotate" else name,
            operands,
            options((*KEY_SWITCH, "rescale", "rescale_rounding"))
            if name == "relinearize"
            else options(),
        )
    if name == "rescale":
        return EagerCall(
            "rescale",
            (*operands, value_state(op.results[0].type).prime_ids),
            options(("rounding",)),
        )
    if name == "mod_switch":
        return EagerCall(
            "mod_switch", (*operands, value_state(op.results[0].type).prime_ids)
        )
    if name == "multiply_integer_scalar":
        return EagerCall(name, (*operands, attrs["scalar"]))
    if name == "sum_plaintext_products":
        count = len(op.opview.ciphertexts)
        ciphertexts, plaintexts = list(operands[:count]), list(operands[count:])
        return EagerCall(
            name,
            (
                list(ciphertexts) if count > 1 else ciphertexts[0],
                list(plaintexts) if len(plaintexts) > 1 else plaintexts[0],
            ),
            options(("implementation", "term_chunk_size")),
        )
    if name == "sum_integer_scalar_products":
        return EagerCall(
            name,
            (IntegerTerms(len(operands) - 1), operands[-1]),
            options(("weight_scale", "weight_bits")),
        )
    if name in ("add_scalar", "multiply_scalar"):
        return EagerCall(
            "add_scalar" if name == "add_scalar" else "_multiply_scalar",
            (operands[0], attrs["scalar"]),
            {"scalar_scale": attrs["scalar_scale"]},
        )
    if name == "copy":
        return EagerCall("clone", (), receiver=0)
    if name == "select_batch":
        return EagerCall(
            "select_batch",
            (attrs["index"],),
            {"dim": attrs.get("dim", 0)},
            receiver=0,
        )
    if name == "reinterpret_scale":
        return EagerCall(name, operands, {"scale": attrs["scale"]})
    raise ValueError(f"Eager Python does not support operation {op.name!r}")

"""Describe the call conditions under which a compiled specialization is reused."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import torch

from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    Plaintext,
    KeySwitchKey,
    RotationKey,
)

_STATE_FIELDS = (
    "depth",
    "scale",
    "prime_ids",
    "polynomial_domain",
    "residue_representation",
    "modulus_basis",
    "representation",
    "component_count",
    "batch_shape",
    "compression_layout",
    "unique_count",
)
_MISSING = object()


def value_state(value: object) -> dict[str, object]:
    """The CKKS state fields of a Ciphertext, Plaintext or CompressedPlaintext."""
    return {
        name: item
        for name in _STATE_FIELDS
        if (item := getattr(value, name, _MISSING)) is not _MISSING
    }


@dataclass(frozen=True)
class ArgumentSignature:
    """Record one argument's type, layout, and represented value state.

    Tensor contents and storage addresses are excluded. Immutable Python scalar
    values are included because capture records them as constants of the
    captured function. Reuse requires equality of all recorded fields.
    """

    name: str
    kind: str
    properties: tuple[tuple[str, object], ...]

    def get(self, name: str, default: object = None) -> object:
        """Read one recorded property for a caller-selected pass pipeline."""

        return next(
            (value for key, value in self.properties if key == name), default
        )


@dataclass(frozen=True)
class CallSignature:
    """Collect the conditions of one call.

    ``arguments`` describes the argument leaves in order: tuples, lists, dictionaries and dataclasses of arguments are flattened. ``context`` holds the Torch execution modes and the argument structure.
    """

    arguments: tuple[ArgumentSignature, ...]
    context: tuple[object, ...] = ()

    def argument(self, name: str) -> ArgumentSignature:
        """Return a named argument description."""

        return next(
            argument for argument in self.arguments if argument.name == name
        )


class SpecializationMiss(RuntimeError):
    """Report that execution requires a specialization not prepared yet."""


def _tensor_properties(value: torch.Tensor) -> tuple[tuple[str, object], ...]:
    return (
        ("shape", tuple(value.shape)),
        ("strides", tuple(value.stride())),
        ("dtype", str(value.dtype)),
        ("device", str(value.device)),
        ("requires_grad", value.requires_grad),
    )


def _scalar_key(value: object) -> object:
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, complex):
        return (value.real.hex(), value.imag.hex())
    return value


def sequence_kind(value: object) -> str | None:
    """The signature kind of a tuple or list of Plaintexts or of CompressedPlaintexts, such as ``"list[Plaintext]"``, or None."""
    if type(value) not in (tuple, list) or not value:
        return None
    items = cast(tuple | list, value)
    kinds = set(map(type, items))
    if len(kinds) != 1 or not kinds <= {Plaintext, CompressedPlaintext}:
        return None
    return f"{type(value).__name__}[{type(items[0]).__name__}]"


def describe_argument(name: str, value: object) -> ArgumentSignature:
    """Read metadata without inspecting payload contents or copying storage.

    A tuple or list of Plaintexts or of CompressedPlaintexts (:func:`sequence_kind`) records its ``count`` and, when its items have equal properties, their common properties, otherwise the properties of each item as ``items``.
    """

    kind = sequence_kind(value)
    if kind is not None:
        items = [
            describe_argument(name, item).properties
            for item in cast(Sequence, value)
        ]
        common = all(item == items[0] for item in items)
        return ArgumentSignature(
            name,
            kind,
            (("count", len(items)),)
            + (items[0] if common else (("items", tuple(items)),)),
        )
    if isinstance(value, (Ciphertext, Plaintext, CompressedPlaintext)):
        if isinstance(value, Plaintext):
            payload = (
                value.message if value.representation == "slots" else value.data
            )
        else:
            payload = value.data
        properties = tuple(value_state(value).items())
        if payload is not None:
            properties += _tensor_properties(payload)
        if (
            isinstance(value, CompressedPlaintext)
            and value.implicit_data is not None
        ):
            properties += tuple(
                ("implicit_" + key, item)
                for key, item in _tensor_properties(value.implicit_data)
            )
        return ArgumentSignature(name, type(value).__name__, properties)
    if isinstance(value, KeySwitchKey):
        properties = _tensor_properties(value.data) + (
            ("prime_ids", value.prime_ids),
            ("digit_prime_ids", value.digit_prime_ids),
            ("polynomial_domain", value.polynomial_domain),
            ("basis", value.modulus_basis),
            ("residue_representation", value.residue_representation),
        )
        if isinstance(value, RotationKey):
            properties += (("rotation_step", value.rotation_step),)
        return ArgumentSignature(name, type(value).__name__, properties)
    if isinstance(value, torch.Tensor):
        return ArgumentSignature(name, "Tensor", _tensor_properties(value))
    if value is None or type(value) in (bool, int, float, complex, str):
        return ArgumentSignature(
            name, type(value).__name__, (("value", _scalar_key(value)),)
        )
    from fhelium.eager import Engine

    if type(value) is Engine:
        return ArgumentSignature(name, "Engine", (("identity", id(value)),))
    raise TypeError(
        f"Compiled argument {name!r} has unsupported type {type(value).__name__}; "
        "arguments are CKKS values, keys, Tensors, Engines, Python scalars "
        "and tuples, lists, dictionaries and dataclasses of them"
    )


def describe_call(arguments: Mapping[str, object]) -> CallSignature:
    """The signature of a call; a declared key argument (data on the ``meta`` device) matches keys on the device of the first Ciphertext argument."""
    described = tuple(
        describe_argument(name, value) for name, value in arguments.items()
    )
    device = next(
        (
            str(value.data.device)
            for value in arguments.values()
            if isinstance(value, Ciphertext)
        ),
        None,
    )
    return CallSignature(
        tuple(
            ArgumentSignature(
                argument.name,
                argument.kind,
                tuple(
                    (field, device)
                    if field == "device" and value == "meta"
                    else (field, value)
                    for field, value in argument.properties
                ),
            )
            if isinstance(arguments[argument.name], KeySwitchKey)
            and device is not None
            else argument
            for argument in described
        )
    )


__all__ = ["ArgumentSignature", "CallSignature", "SpecializationMiss"]


def prepare_match(
    signature: CallSignature, argument_types: tuple[type, ...]
) -> Callable[[tuple[object, ...]], bool]:
    """Compile direct comparisons for one prepared invocation's conditions.

    The signature remains inspectable; matching reads current metadata without
    reconstructing descriptors or hashing nested property tuples.
    """
    namespace: dict[str, object] = {}
    terms: list[str] = []
    fields = {"basis": "modulus_basis"}
    tensor_fields = {"shape", "strides", "dtype", "device", "requires_grad"}
    for index, (argument, expected_type) in enumerate(
        zip(signature.arguments, argument_types, strict=True)
    ):
        value = f"values[{index}]"
        namespace[f"type{index}"] = expected_type
        terms.append(f"type({value}) is type{index}")
        properties = dict(argument.properties)
        if "count" in properties:
            # A plaintext sequence: its length and item type here, the first
            # item's properties below; the material guard checks the layout
            # of each item it reads that is not the bound one.
            item = (
                "Plaintext"
                if argument.kind.endswith("[Plaintext]")
                else ("CompressedPlaintext")
            )
            namespace[f"count{index}"] = properties["count"]
            namespace[f"item{index}"] = (
                Plaintext if item == "Plaintext" else CompressedPlaintext
            )
            terms.append(f"len({value}) == count{index}")
            terms.append(f"type({value}[0]) is item{index}")
            if "items" in properties:
                continue
            value = f"{value}[0]"
            expected_type = cast(type, namespace[f"item{index}"])
        if argument.kind == "Tensor":
            payload = value
        elif issubclass(expected_type, Plaintext):
            payload = value + (
                ".message"
                if properties.get("representation") == "slots"
                else ".data"
            )
        elif issubclass(
            expected_type, (Ciphertext, CompressedPlaintext, KeySwitchKey)
        ):
            payload = value + ".data"
        else:
            payload = None
        for ordinal, (field, expected) in enumerate(argument.properties):
            if field == "count":
                continue
            symbol = f"expected{index}_{ordinal}"
            if field == "value":
                expression = (
                    f"{value}.hex()"
                    if expected_type is float
                    else f"({value}.real.hex(), {value}.imag.hex())"
                    if expected_type is complex
                    else value
                )
            elif field == "identity":
                expression = f"id({value})"
            elif field in tensor_fields or field.startswith("implicit_"):
                active_payload = (
                    value + ".implicit_data"
                    if field.startswith("implicit_")
                    else payload
                )
                field = field.removeprefix("implicit_")
                if active_payload is None:
                    continue
                expression = (
                    f"{active_payload}.stride()"
                    if field == "strides"
                    else f"{active_payload}.{field}"
                )
                if field == "dtype":
                    expected = getattr(
                        torch, str(expected).removeprefix("torch.")
                    )
                elif field == "device":
                    expected = torch.device(str(expected))
            else:
                expression = f"{value}.{fields.get(field, field)}"
            namespace[symbol] = expected
            terms.append(f"{expression} == {symbol}")
    source = (
        "def matches(values):\n    return "
        + (" and ".join(f"({term})" for term in terms) or "True")
        + "\n"
    )
    exec(compile(source, "<fhelium-specialization-match>", "exec"), namespace)
    return cast(Callable[[tuple[object, ...]], bool], namespace.pop("matches"))

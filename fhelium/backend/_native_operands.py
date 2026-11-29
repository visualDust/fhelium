"""Argument conversion from Backend invocations to whole libfhelium operations.

Whole operations receive each table family as one positional ``Tensor?[]``
list (``fhelium.native.tables``), and key-switching operations receive the
flattened fields of the C++ ``KeySwitchOptions``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TypedDict, cast

import torch

from fhelium.native.tables import slot_names, table_slots

from .implementation import InvocationAttributes


class KeySwitchOptions(TypedDict):
    """Keyword fields of the C++ ``KeySwitchOptions`` taken by native key-switching operations."""

    ntt_backend: str
    digits: list[int]
    key_row_start: int
    key_p_row_start: int
    key_q_rows: list[int]
    basis_conversion: str
    p_count: int
    moddown_rounding: str
    input_domain: str
    output_domain: str
    key_seeds: list[torch.Tensor]
    key_rounds: int


def named_tables(
    family: str,
    names: Sequence[str],
    values: Sequence[torch.Tensor],
    **options: object,
) -> list[torch.Tensor | None]:
    """Order the trailing ``len(names)`` values into the slots of ``family``."""
    names = list(names)
    return table_slots(
        family,
        dict(zip(names, values[len(values) - len(names) :], strict=True)),
        **options,  # type: ignore[arg-type]
    )


def mapping_tables(
    family: str, tensors: Mapping[str, torch.Tensor], prefix: str = ""
) -> list[torch.Tensor | None]:
    """Order a name-to-Tensor mapping into the slots of ``family``."""
    return table_slots(
        family, {prefix + name: value for name, value in tensors.items()}
    )


def galois_operands(
    inputs: Sequence[torch.Tensor], start: int, count: int
) -> tuple[list[torch.Tensor | None], int]:
    """Return the Galois table operands of ``count`` automorphisms at ``start`` and the index after them.

    A whole operation that applies automorphisms receives their tables as operands after its keys and key seeds, three per automorphism in :func:`fhelium.native.tables.galois_tables` order, followed by its key-switch tables.
    """
    end = start + count * len(slot_names("galois"))
    return list(inputs[start:end]), end


def flat_digits(digits: Iterable[Iterable[int]]) -> list[int]:
    """Flatten ``(start, stop, key_digit)`` hybrid digit triples."""
    return [int(value) for span in digits for value in span]


def key_switch_options(
    attributes: InvocationAttributes, prefix: str = ""
) -> KeySwitchOptions:
    """Return the key-switch fields of invocation attributes.

    ``prefix`` selects attributes of a nested key switch, such as the
    ``low_`` switch of encapsulated modulus raising.
    """

    def get(name, default=None):
        value = attributes.get(prefix + name, default)
        if value is None:
            raise KeyError(prefix + name)
        return value

    return {
        "ntt_backend": str(get("ntt_backend")),
        "digits": flat_digits(get("digits")),
        "key_row_start": int(get("key_row_start", 0)),
        "key_p_row_start": int(attributes.get(prefix + "key_p_row_start", -1)),
        "key_q_rows": [
            int(i) for i in attributes.get(prefix + "key_q_rows", ())
        ],
        "basis_conversion": str(get("basis_conversion", "exact")),
        "p_count": int(get("p_count")),
        "moddown_rounding": str(
            attributes.get(
                "rounding", attributes.get("moddown_rounding", "nearest")
            )
        ),
        "input_domain": str(get("input_domain", "coefficient")),
        "output_domain": str(get("output_domain", "coefficient")),
        "key_seeds": [],
        "key_rounds": int(attributes.get(prefix + "key_rounds", 0)),
    }


class RotationSumRescale(TypedDict):
    rescale: bool
    joint_drop_count: int
    joint_drop_is_prefix: bool


def rotation_sum_rescale(
    attributes: InvocationAttributes,
) -> RotationSumRescale:
    """Return the joint-rescale arguments of a native rotation sum.

    Rescaling rotation sums carry ``joint_drop_count`` and
    ``joint_drop_is_prefix``; their absence selects the quotient by P alone.
    """
    count = attributes.get("joint_drop_count")
    return {
        "rescale": count is not None,
        "joint_drop_count": int(cast(int, count or 0)),
        "joint_drop_is_prefix": bool(
            attributes.get("joint_drop_is_prefix", False)
        ),
    }


def seeded_key_operands(
    attributes: InvocationAttributes,
    inputs: Sequence[torch.Tensor],
    start: int,
    count: int,
    prefix: str = "",
) -> tuple[KeySwitchOptions, int]:
    """Return the key-switch options with the seed operands at ``start``.

    Seeded keys (``key_rounds`` > 0) supply ``count`` seed operands after the
    operation's other operands; dense keys supply none. The second result is
    the index after the seed operands.
    """
    options = key_switch_options(attributes, prefix)
    if options["key_rounds"]:
        options["key_seeds"] = list(inputs[start : start + count])
        start += count
    return options, start


__all__ = [
    "KeySwitchOptions",
    "flat_digits",
    "galois_operands",
    "key_switch_options",
    "seeded_key_operands",
    "mapping_tables",
    "named_tables",
]

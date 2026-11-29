"""Positional table operands of the whole native operations.

A whole native operation receives each table family as one ``Tensor?[]``
argument. The slot order is the field order of the family's table struct in
``fhelium/operation_tables.h`` and is reported by the
``table_slot_names`` operator; an absent table is ``None``. Families with
digit groups (``key_switch`` and ``encapsulation``) append one group of
``digit{i}_`` slots per key-switching digit.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import cache

import torch

from fhelium.native.wrapper import ckks_ops

# Prepared ring tables store the forward NTT parameter column as
# ``parameters``; the ring struct names it ``forward_0``.
_ALIASES = {"forward_0": "parameters"}


@cache
def slot_names(family: str, digit_count: int = 0) -> tuple[str, ...]:
    """Return the positional slot names of one table family."""
    return tuple(ckks_ops.table_slot_names(family, digit_count))


def digit_count(names: Iterable[str], prefix: str = "") -> int:
    """Return the number of ``{prefix}digit{i}_`` groups among ``names``."""
    pattern = re.compile(re.escape(prefix) + r"digit(\d+)_")
    return 1 + max(
        (
            int(match.group(1))
            for name in names
            if (match := pattern.match(name))
        ),
        default=-1,
    )


def table_slots(
    family: str,
    tables: Mapping[str, torch.Tensor],
    *,
    prefix: str = "",
    digits: int | None = None,
) -> list[torch.Tensor | None]:
    """Order named ``tables`` into the positional slots of ``family``.

    ``prefix`` selects the names of one NTT basis or direction, such as
    ``q_forward_`` for the ``ntt`` family. The digit-group count is read from
    the names unless ``digits`` is given.
    """
    if digits is None:
        digits = digit_count(
            tables, "low_" if family == "encapsulation" else ""
        )
    slots: list[torch.Tensor | None] = []
    for name in slot_names(family, digits):
        value = tables.get(prefix + name)
        if value is None and name in _ALIASES:
            value = tables.get(prefix + _ALIASES[name])
        slots.append(value)
    return slots


def named_slots(
    family: str,
    names: Iterable[str],
    values: Iterable[torch.Tensor],
    **options: object,
) -> list[torch.Tensor | None]:
    """Order parallel ``names`` and ``values`` into the slots of ``family``."""
    return table_slots(family, dict(zip(names, values, strict=True)), **options)  # type: ignore[arg-type]


def galois_tables(
    ring_dimension: int, galois_element: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Build the tables of $\sigma_g: X \mapsto X^g$ in $\mathbb{Z}[X]/(X^N+1)$.

    The tables are ``(ntt_indices, coefficient_indices, coefficient_signs)`` with shape ``[N]``: the gather of bit-reversed NTT evaluations (int32), and the coefficient gather (int32) with its signs (int8), so that coefficient $j$ of $\sigma_g(a)$ is ``coefficient_signs[j] * a[coefficient_indices[j]]``. Every call builds new Tensors on ``device`` through ``fhelium_ckks_ops::galois_table_set``; :meth:`fhelium.backend.ckks.materialization.CkksDeviceResources.galois_tables` keeps one set per element for a device.
    """
    # Built outside any active fake mode: the tables are data that traced operations read.
    from torch.utils._python_dispatch import _disable_current_modes

    with _disable_current_modes():
        ntt, indices, signs = ckks_ops.galois_table_set(
            ring_dimension.bit_length() - 1,
            int(galois_element),
            torch.device(device),
        )
    return ntt, indices, signs


__all__ = [
    "digit_count",
    "galois_tables",
    "named_slots",
    "slot_names",
    "table_slots",
]

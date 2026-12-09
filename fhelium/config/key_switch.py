"""Selection among application-supplied hybrid key-switch keys for one use."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ckks import CkksParameters
    from fhelium.values import KeySwitchKey


def select_key(
    parameters: CkksParameters,
    basis: tuple[int, ...],
    keys: Iterable[KeySwitchKey],
    *,
    rescale: bool = False,
) -> KeySwitchKey | None:
    """Prefer the default layout, then minimum active row work among inventory keys.

    The caller supplies application-owned keys matching its role, Q rows, dtype and device. Selection preserves their supplied layouts without noise admission. Row work uses the stored digit planes intersected with active Q. Fused rescaling also needs P disjoint from restored output rows.
    """
    default = parameters.key_layout(basis)
    q = default.source_ids
    choices = []
    for key in keys:
        q_count = sum(map(len, key.digit_prime_ids))
        p = key.prime_ids[q_count:]
        if rescale and set(p).intersection(parameters.chain.next(basis)):
            continue
        is_default = (
            key.prime_ids == (*q, *default.auxiliary_ids)
            and key.digit_prime_ids == default.digit_prime_ids
        )
        k = sum(any(i in q for i in digit) for digit in key.digit_prime_ids)
        choices.append(
            ((not is_default, (k + 1) * (len(q) + len(p)), key.nbytes), key)
        )
    return min(choices, key=lambda item: item[0])[1] if choices else None


__all__ = ["select_key"]

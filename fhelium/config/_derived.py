"""Configuration facts derived once per CKKS parameter set.

Compiler operations carry their CKKS parameters as JSON text. :func:`parameters_from_text` returns one :class:`CkksParameters` object per distinct text, so the facts that capture, lowering, selection and Backend preparation derive from the same parameters are stored once in :func:`derived_fact`'s table on that object.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Hashable
from functools import lru_cache
from typing import TypeVar

from .ckks import CkksParameters

_T = TypeVar("_T")


@lru_cache(maxsize=64)
def parameters_from_text(text: str) -> CkksParameters:
    """Parse serialized CKKS parameters, returning one object per distinct text."""

    return CkksParameters.parse(json.loads(text))


def derived_fact(
    parameters: CkksParameters,
    kind: str,
    key: Hashable,
    compute: Callable[[], _T],
) -> _T:
    """Return the fact ``kind`` of ``parameters`` for ``key``, computing it on first use.

    Facts are functions of the configuration and the key. Callers that mutate a returned container copy it first.
    """

    # The configuration is immutable; cached_property stores its values the same way.
    table = parameters.__dict__.get("_derived_facts")
    if table is None:
        table = parameters.__dict__["_derived_facts"] = {}
    entry = (kind, key)
    try:
        return table[entry]
    except KeyError:
        value = table[entry] = compute()
        return value


__all__ = ["parameters_from_text", "derived_fact"]

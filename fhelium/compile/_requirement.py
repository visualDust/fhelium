"""Named application requirements consumed by compiler passes."""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass


@dataclass(frozen=True, init=False, eq=False)
class Requirement(Mapping[str, Hashable]):
    """An immutable, hashable collection of named values for compiler passes.

    ``Requirement(**fields)`` stores hashable values such as numbers, strings and tuples. ``get(name, default)`` reads a value; each consuming pass defines its field names, meanings and defaults. Custom passes can introduce fields through the same interface. The full collection participates in compilation cache keys.
    """

    _fields: frozenset[tuple[str, Hashable]]

    def __init__(self, **fields: Hashable):
        object.__setattr__(self, "_fields", frozenset(fields.items()))

    def __getitem__(self, name: str) -> Hashable:
        for key, value in self._fields:
            if key == name:
                return value
        raise KeyError(name)

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(key for key, _ in self._fields))

    def __len__(self) -> int:
        return len(self._fields)

    def __hash__(self) -> int:
        return hash(self._fields)

    def __repr__(self) -> str:
        return (
            "Requirement("
            + ", ".join(f"{key}={self[key]!r}" for key in self)
            + ")"
        )


__all__ = ["Requirement"]

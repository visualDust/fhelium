"""Process settings taken from environment variables.

Each attribute reads its environment variable when it is accessed. Assigning an attribute overrides the variable for the current process, and deleting the attribute returns to the variable. The settings describe the machine and deployment of a process: the persistent cache location, the compile bypass, logging, shadow execution, the Triton compilation threads and the launcher's process ranks.

- ``cache_dir`` (``FHELIUM_CACHE_DIR``): root of the persistent compile cache, ``~/.cache/fhelium`` when unset; ``None``, which disables persistence, when set to ``""``, ``"0"`` or ``"off"``.
- ``compile_disable`` (``FHELIUM_COMPILE_DISABLE``): ``True`` for ``1``, ``true``, ``yes`` or ``on``; calls of compiled callables then run their source functions with Eager operations.
- ``log`` (``FHELIUM_LOG``): comma-separated log components; ``compile`` logs each prepared specialization and ``keys`` each evaluation key that an Engine generates or copies on demand. :func:`logger` returns the logger of an enabled component.
- ``shadow`` (``FHELIUM_SHADOW``): ``True`` for ``1``, ``true``, ``yes`` or ``on``; Eager Ciphertext operators then also evaluate their plaintext reference and record the error of every result (:mod:`fhelium.testing`).
- ``compile_threads`` (``FHELIUM_COMPILE_THREADS``): worker threads of concurrent Triton kernel compilation; ``None`` keeps the executor default.
- ``rank``, ``world_size`` and ``local_rank`` (``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``): the launcher's process ranks, ``0``, ``1`` and ``0`` when unset.
"""

from __future__ import annotations

import logging
import os
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, Generic, TypeVar

_T = TypeVar("_T")


class _Knob(Generic[_T]):
    def __init__(
        self, variable: str, parse: Callable[[str | None], _T]
    ) -> None:
        self.variable = variable
        self.parse = parse

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, module: Any, owner: type | None = None) -> _T:
        overrides = module.__dict__["_overrides"]
        if self.name in overrides:
            return overrides[self.name]
        return self.parse(os.environ.get(self.variable))

    def __set__(self, module: Any, value: _T) -> None:
        module.__dict__["_overrides"][self.name] = value

    def __delete__(self, module: Any) -> None:
        module.__dict__["_overrides"].pop(self.name, None)


def _cache_dir(value: str | None) -> Path | None:
    if value is None:
        return Path.home() / ".cache" / "fhelium"
    if value in ("", "0", "off"):
        return None
    return Path(value)


def _flag(value: str | None) -> bool:
    return value is not None and value.strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _components(value: str | None) -> frozenset[str]:
    if not value:
        return frozenset()
    return frozenset(
        part.strip().lower() for part in value.split(",") if part.strip()
    )


def _threads(value: str | None) -> int | None:
    if not value:
        return None
    threads = int(value)
    if threads < 1:
        raise ValueError(
            f"FHELIUM_COMPILE_THREADS must be a positive integer; got {value!r}"
        )
    return threads


def _integer(default: int) -> Callable[[str | None], int]:
    return lambda value: default if not value else int(value)


class _Knobs(types.ModuleType):
    cache_dir = _Knob("FHELIUM_CACHE_DIR", _cache_dir)
    compile_disable = _Knob("FHELIUM_COMPILE_DISABLE", _flag)
    log = _Knob("FHELIUM_LOG", _components)
    shadow = _Knob("FHELIUM_SHADOW", _flag)
    compile_threads = _Knob("FHELIUM_COMPILE_THREADS", _threads)
    rank = _Knob("RANK", _integer(0))
    world_size = _Knob("WORLD_SIZE", _integer(1))
    local_rank = _Knob("LOCAL_RANK", _integer(0))


def logger(component: str) -> logging.Logger | None:
    """Return the ``fhelium.<component>`` logger when :data:`log` names ``component``, otherwise None.

    A logger without handlers receives one on standard error at level INFO.
    """
    if component not in sys.modules[__name__].log:
        return None
    result = logging.getLogger(f"fhelium.{component}")
    if not result.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
        result.addHandler(handler)
        result.propagate = False
    if result.level == logging.NOTSET or result.level > logging.INFO:
        result.setLevel(logging.INFO)
    return result


_overrides: dict[str, object] = {}
sys.modules[__name__].__class__ = _Knobs

cache_dir: Path | None
compile_disable: bool
log: frozenset[str]
shadow: bool
compile_threads: int | None
rank: int
world_size: int
local_rank: int

__all__ = [
    "cache_dir",
    "compile_disable",
    "compile_threads",
    "local_rank",
    "log",
    "logger",
    "rank",
    "shadow",
    "world_size",
]

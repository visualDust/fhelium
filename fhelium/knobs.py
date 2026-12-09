"""Process settings taken from environment variables.

Each attribute reads its environment variable when it is accessed. Assigning an attribute overrides the variable for the current process, and deleting the attribute returns to the variable. The settings describe the machine and deployment of a process: the persistent cache location, the compile bypass, logging, shadow execution, the Triton compilation workers and the launcher's process ranks.

- ``cache_dir`` (``FHELIUM_CACHE_DIR``): root of the persistent compile cache and the ``targets/``, ``cost/`` and ``platforms/`` calibration directories, ``~/.cache/fhelium`` when unset; ``None``, which disables compile-cache persistence while calibration uses ``~/.cache/fhelium``, when set to ``""``, ``"0"`` or ``"off"``.
- ``calibration`` (``FHELIUM_CALIBRATION``): exported calibration file path or locally imported name; ``None`` uses the local calibration directories. Device and build identities must match the installation.
- ``on_miss`` (``FHELIUM_ON_MISS``): default miss policy for newly created compiled callables, ``"eager"`` (default), ``"compile"`` or ``"error"``; an explicit callable option overrides it.
- ``compile_disable`` (``FHELIUM_COMPILE_DISABLE``): ``True`` for ``1``, ``true``, ``yes`` or ``on``; calls of compiled callables then run their source functions with Eager operations.
- ``log`` (``FHELIUM_LOG``): comma-separated log components; ``compile`` logs each prepared specialization and ``keys`` each evaluation key that an Engine generates or copies on demand. :func:`logger` returns the logger of an enabled component.
- ``shadow`` (``FHELIUM_SHADOW``): ``True`` for ``1``, ``true``, ``yes`` or ``on``; Eager Ciphertext operators then also evaluate their plaintext reference and record the error of every result (:mod:`fhelium.testing`).
- ``compile_workers`` (``FHELIUM_COMPILE_WORKERS``): worker processes of the pool that compiles Triton kernels; ``None`` uses one per CPU available to the process.
- ``compile_priority`` (``FHELIUM_COMPILE_PRIORITY``): scheduling priority of the compile process and the Triton compilation workers, ``"normal"`` (default) or ``"low"`` (nice 10 on POSIX, below-normal priority class on Windows). ``"low"`` leaves more CPU time to Eager execution in the foreground while compilation takes longer. A process reads it when it starts.
- ``rank``, ``world_size`` and ``local_rank`` (``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``): the launcher's process ranks, ``0``, ``1`` and ``0`` when unset.

Calibrate the current machine with ``fhelium platform calibrate``. Install an exported record with ``fhelium platform import calibration.json``. In a cluster, container, CI job or process with a read-only home, read shared data with ``FHELIUM_CALIBRATION=/shared/calibration.json`` or ``knobs.calibration = "/shared/calibration.json"``; set ``FHELIUM_CACHE_DIR=/tmp/fhelium`` for writable caches or ``FHELIUM_CACHE_DIR=off`` to disable compile-cache persistence.
"""

from __future__ import annotations

import logging
import os
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar, cast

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


def _workers(value: str | None) -> int | None:
    if not value:
        return None
    workers = int(value)
    if workers < 1:
        raise ValueError(
            f"FHELIUM_COMPILE_WORKERS must be a positive integer; got {value!r}"
        )
    return workers


def _priority(value: str | None) -> str:
    if not value:
        return "normal"
    priority = value.strip().lower()
    if priority not in ("normal", "low"):
        raise ValueError(
            f"FHELIUM_COMPILE_PRIORITY must be 'normal' or 'low'; got {value!r}"
        )
    return priority


def _on_miss(value: str | None) -> Literal["eager", "compile", "error"]:
    policy = "eager" if not value else value.strip().lower()
    if policy not in ("eager", "compile", "error"):
        raise ValueError(
            f"FHELIUM_ON_MISS must be 'eager', 'compile' or 'error'; got {value!r}"
        )
    return cast(Literal["eager", "compile", "error"], policy)


def _integer(default: int) -> Callable[[str | None], int]:
    return lambda value: default if not value else int(value)


class _Knobs(types.ModuleType):
    cache_dir = _Knob("FHELIUM_CACHE_DIR", _cache_dir)
    calibration = _Knob("FHELIUM_CALIBRATION", lambda value: value or None)
    on_miss = _Knob("FHELIUM_ON_MISS", _on_miss)
    compile_disable = _Knob("FHELIUM_COMPILE_DISABLE", _flag)
    log = _Knob("FHELIUM_LOG", _components)
    shadow = _Knob("FHELIUM_SHADOW", _flag)
    compile_workers = _Knob("FHELIUM_COMPILE_WORKERS", _workers)
    compile_priority = _Knob("FHELIUM_COMPILE_PRIORITY", _priority)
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
calibration: str | Path | None
on_miss: Literal["eager", "compile", "error"]
compile_disable: bool
log: frozenset[str]
shadow: bool
compile_workers: int | None
compile_priority: str
rank: int
world_size: int
local_rank: int

__all__ = [
    "cache_dir",
    "calibration",
    "compile_disable",
    "compile_priority",
    "compile_workers",
    "local_rank",
    "log",
    "logger",
    "on_miss",
    "rank",
    "shadow",
    "world_size",
]

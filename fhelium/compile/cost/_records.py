"""Record views of described work and estimates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

ROLES = (
    "ciphertext",
    "plaintext",
    "key",
    "table",
    "workspace",
    "random",
    "local",
)
KINDS = ("kernel", "memset", "copy", "other")


@dataclass(frozen=True)
class Stream:
    """One operand stream of a launch: its role (:data:`ROLES`), the value it accesses and the bytes read and written.

    ``value`` identifies the accessed storage within one description; two streams with the same value access the same bytes, which determines reuse distance and liveness.
    """

    role: str
    value: int | None
    read_bytes: int
    write_bytes: int


@dataclass(frozen=True)
class Provenance:
    """The operators whose execution created a launch: ``operator`` is the outermost dispatched operator and ``call`` the innermost one, by operator name such as ``"fhelium_ckks_ops::rotate_many_out"``."""

    operator: str | None
    call: str | None


@dataclass(frozen=True)
class KernelRecord:
    """One launch of a kernel, memset or copy.

    ``grid`` and ``block`` are the launch configuration. ``registers_per_thread``, ``shared_bytes`` and the kernel binary come from the architecture of the device that described the work. ``modmuls`` counts modular multiplications by residue type (``"int32"``, ``"int64"``) and ``other_ops`` other integer operations; ``instructions`` counts the executed PTX instructions of a generated kernel, which include its modular multiplications. Like ``streams``, they do not depend on the device.

    ``copy_kind`` is ``"HtoD"``, ``"DtoH"``, ``"DtoD"`` or ``"PtoP"`` for a classified copy and empty otherwise. Copy devices use -1 for CPU and nonnegative CUDA indices. ``host_pinned`` indicates whether the host operand is pinned, or is None when no host operand exists. ``host_numa`` is the NUMA node of the host operand's first page, or None when absent or unknown.
    """

    kind: str
    kernel: str
    variant: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    registers_per_thread: int
    shared_bytes: int
    modmuls: Mapping[str, int]
    other_ops: int
    streams: tuple[Stream, ...]
    provenance: Provenance
    measured_seconds: float | None = None
    copy_kind: str = ""
    source_device: int | None = None
    target_device: int | None = None
    host_pinned: bool | None = None
    host_numa: int | None = None
    instructions: int = 0


@dataclass(frozen=True)
class Estimate:
    """Estimated ``seconds`` and ``peak_bytes`` of a program with their decomposition.

    ``breakdown`` maps names to arrays or tables, such as per-launch seconds (``"seconds"``), their compute and memory terms and per-kernel totals (``"kernels"``).
    """

    seconds: float
    peak_bytes: int
    error: float | None = None
    breakdown: Mapping[str, Any] = field(default_factory=dict)

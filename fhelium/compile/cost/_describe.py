"""Describe the launches of operations and programs without executing them.

A description runs the operation or program while its CUDA stream is captured into a graph that is never instantiated, so no kernel executes. The same launch code that runs the work records, per native launch, the modular multiplications, other integer operations and operand bytes (``fhelium/describe.h``); a dispatcher observer records the operators and their Tensor operands; the captured graph supplies each launch's configuration and the resources of the compiled kernel. Generated kernels contribute their buffer operands, and their PTX determines which operands each kernel reads and writes.

Pageable CPU/CUDA copies with matching dtype, shape and view flags and contiguous storage are recorded directly as CUDA memcpy nodes. Work that cannot run under stream capture, such as a host synchronization or a read of device data on the host, raises during the description.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .._callable import CompiledCallable, collecting_calls, observing_calls
from ._liveness import Run, constants, described, runner_rows
from ._records import KINDS, ROLES, KernelRecord, Provenance, Stream

_NODE_COLUMNS = 21
_COPY_KINDS = ("", "HtoD", "DtoH", "DtoD", "PtoP")
_LAUNCH_COLUMNS = (
    "copy_kind",
    "copy_source_device",
    "copy_target_device",
    "copy_pinned",
    "copy_host_numa",
    "device",
)


def _native() -> Any:
    import fhelium.native.wrapper  # noqa: F401  (registers the operators)

    return torch.ops.fhelium_describe


# Generated kernels --------------------------------------------------------

_REGISTER = re.compile(r"%[A-Za-z_][\w]*")
_BRACKET = re.compile(r"\[([^\]]*)\]")


def ptx_access(ptx: str, name: str) -> list[tuple[bool, bool]]:
    """Per parameter of kernel ``name`` in ``ptx``, whether the kernel reads and writes global memory through it.

    Registers derived from a parameter, through any instruction other than a memory load, carry that parameter; a global load, store or atomic whose address carries it reads, writes or both.
    """
    start = ptx.find(f".entry {name}(")
    if start < 0:
        return []
    close = ptx.index(")", start)
    parameters = re.findall(r"\b(\w+_param_\d+)\b", ptx[start:close])
    index = {parameter: i for i, parameter in enumerate(parameters)}
    body_start = ptx.index("{", close)
    depth, end = 0, body_start
    for end in range(body_start, len(ptx)):
        if ptx[end] == "{":
            depth += 1
        elif ptx[end] == "}":
            depth -= 1
            if depth == 0:
                break
    instructions = []
    # Comments and line directives (.loc) end without a semicolon.
    body = "\n".join(
        line
        for line in (
            raw.split("//", 1)[0]
            for raw in ptx[body_start + 1 : end].splitlines()
        )
        if not line.lstrip().startswith((".loc", ".file", ".pragma"))
    )
    for text in body.split(";"):
        text = text.strip()
        if text.startswith("@"):
            text = text.split(None, 1)[1] if " " in text else ""
        if not text or text.startswith(("//", ".", "$")) or text.endswith(":"):
            # Labels share a statement with the instruction that follows.
            if ":" in text:
                text = text.rsplit(":", 1)[1].strip()
            if not text or text.startswith((".", "//")):
                continue
        opcode, _, operands = text.partition(" ")
        instructions.append((opcode, operands))
    taint: dict[str, set[int]] = {}
    read: set[int] = set()
    written: set[int] = set()
    for _ in range(8):
        changed = False
        for opcode, operands in instructions:
            if opcode.startswith("ld.param"):
                destination = _REGISTER.findall(operands)[:1]
                sources = {
                    index[p] for p in re.findall(r"\w+_param_\d+", operands)
                }
                if destination and not sources <= taint.get(
                    destination[0], set()
                ):
                    taint.setdefault(destination[0], set()).update(sources)
                    changed = True
                continue
            addresses: list[set[int]] = []
            for bracket in _BRACKET.findall(operands):
                found: set[int] = set()
                for register in _REGISTER.findall(bracket):
                    found |= taint.get(register, set())
                addresses.append(found)
            if opcode.startswith(("st.", "red.")):
                for found in addresses:
                    written |= found
                continue
            if opcode.startswith("atom."):
                for found in addresses:
                    read |= found
                    written |= found
                continue
            if opcode.startswith("cp.async"):
                for found in addresses[1:]:
                    read |= found
                continue
            if opcode.startswith("ld."):
                for found in addresses:
                    read |= found
                continue
            registers = _REGISTER.findall(operands)
            if len(registers) < 2:
                continue
            if operands.lstrip().startswith("{"):
                group = operands[: operands.index("}") + 1]
                destinations = _REGISTER.findall(group)
                sources_registers = registers[len(destinations) :]
            else:
                destinations, sources_registers = registers[:1], registers[1:]
            carried: set[int] = set()
            for register in sources_registers:
                carried |= taint.get(register, set())
            if not carried:
                continue
            for destination in destinations:
                current = taint.setdefault(destination, set())
                if not carried <= current:
                    current |= carried
                    changed = True
        if not changed:
            break
    return [(i in read, i in written) for i in range(len(parameters))]


@dataclass
class _Generated:
    parameter_types: tuple[str, ...]
    access: list[tuple[bool, bool]]
    instructions: int
    # Modular multiplications per thread by residue width (32, 64 bits).
    modmuls: tuple[int, int]
    # Bytes per thread that the kernel's register spills load from and
    # store to local memory.
    spills: tuple[int, int]


def _specializations(callables: Iterable[Any]) -> Iterable[Any]:
    for item in callables:
        yield from item.specializations


def _schedules(function: Any) -> Iterable[Any]:
    """The schedules a schedule function runs: its own and those it calls."""
    planned = getattr(function, "_schedule", None)
    if planned is None:
        return
    pending = [planned()]
    seen: set[int] = set()
    while pending:
        schedule = pending.pop()
        if id(schedule) in seen or schedule.code is None:
            continue
        seen.add(id(schedule))
        yield schedule
        for event in schedule.code.references():
            if event[0] == "call":
                callee = schedule.objects[event[1]]
                if hasattr(callee, "schedule"):
                    pending.append(callee.schedule)


# Generated kernels are named by content hash; their descriptions are kept
# for later descriptions in this process.
_generated: dict[str, _Generated] = {}
# Launch objects already read, held so that their ids stay unique.
_generated_launches: dict[tuple[int, object], object] = {}
_generated_artifacts: set[str] = set()


def generated_kernels(callables: Iterable[Any]) -> dict[str, _Generated]:
    """Parameter types, per-parameter access and instruction count of the generated kernels that the specializations of the compiled functions ``callables``, and the compiled functions they call, launch, by kernel name."""
    kernels = _generated
    artifacts = _generated_artifacts
    for specialization in _specializations(callables):
        # Specializations loaded from the compile cache keep their kernels in
        # the artifact file.
        loaded = getattr(specialization.function, "loaded", None)
        if loaded is not None and loaded.path not in artifacts:
            artifacts.add(loaded.path)
            _artifact_kernels(loaded, kernels)
        schedule_kernels(specialization.function)
    return kernels


def schedule_kernels(function: Any) -> dict[str, _Generated]:
    """:func:`generated_kernels` of the generated kernels that the schedule function ``function`` and the schedules it calls launch."""
    kernels = _generated
    seen = _generated_launches
    for schedule in _schedules(function):
        for event in schedule.code.references():
            if event[0] != "launch":
                continue
            _, index, signature = event
            if (id(schedule.objects[index]), signature) in seen:
                continue
            seen[(id(schedule.objects[index]), signature)] = schedule.objects[
                index
            ]
            record = schedule.objects[index].record(*signature)
            if record.name in kernels or not record.ptx:
                continue
            kernels[record.name] = _generated_kernel(
                record.ptx,
                record.name,
                record.parameter_types,
                record.image if record.image_kind == "cubin" else None,
            )
    return kernels


def _artifact_kernels(loaded: Any, kernels: dict[str, _Generated]) -> None:
    from fhelium.native.artifact import load_container

    records = loaded.manifest.get("kernels", ())
    if all(r["name"] in kernels or "ptx" not in r["images"] for r in records):
        return
    tensors, _ = load_container(loaded.path)
    architecture = _architecture()
    for r in records:
        if r["name"] in kernels or "ptx" not in r["images"]:
            continue
        ptx = tensors[r["images"]["ptx"]].numpy().tobytes().decode()
        image = r["images"].get(architecture)
        kernels[r["name"]] = _generated_kernel(
            ptx,
            r["name"],
            r["parameter_types"],
            None if image is None else tensors[image].numpy().tobytes(),
        )


def _generated_kernel(
    ptx: str, name: str, parameter_types: Iterable[str], cubin: bytes | None
) -> _Generated:
    return _Generated(
        tuple(parameter_types),
        ptx_access(ptx, name),
        _instruction_count(ptx, name),
        modular_products(ptx, name),
        (0, 0) if cubin is None else spill_bytes(cubin),
    )


_LOCAL_ACCESS = re.compile(r"\b(LDL|STL)((?:\.\w+)*)")


def spill_bytes(cubin: bytes) -> tuple[int, int]:
    """Bytes per thread that the local loads and stores of ``cubin`` move.

    Register allocation inserts these instructions after PTX, so the PTX streams and instruction counts omit their traffic. Counts are static, as the kernels' loops are unrolled. Without ``cuobjdump``, which Triton for Windows does not ship, both counts are 0.
    """
    from triton import knobs

    try:
        cuobjdump = knobs.nvidia.cuobjdump.path
    except RuntimeError:
        return (0, 0)
    # cuobjdump opens the file after it is closed, which Windows requires.
    with tempfile.NamedTemporaryFile(
        suffix=".cubin", delete_on_close=False
    ) as file:
        file.write(cubin)
        file.close()
        sass = subprocess.run(
            [cuobjdump, "-sass", file.name],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    moved = [0, 0]
    for opcode, suffix in _LOCAL_ACCESS.findall(sass):
        width = 16 if ".128" in suffix else 8 if ".64" in suffix else 4
        moved[opcode == "STL"] += width
    return (moved[0], moved[1])


def _instruction_count(ptx: str, name: str) -> int:
    start = ptx.find(f".entry {name}(")
    if start < 0:
        return 0
    body = ptx[ptx.index("{", ptx.index(")", start)) :]
    return sum(
        1
        for line in body.splitlines()
        if (text := line.strip())
        and not text.startswith(("//", ".", "{", "}", "$"))
        and not text.endswith(":")
    )


def modular_products(ptx: str, name: str) -> tuple[int, int]:
    """Modular multiplications per thread of kernel ``name`` in ``ptx`` with 32-bit and 64-bit residues.

    Every modular product of FHElium's generated arithmetic (Montgomery and Shoup multiplication) forms the high word of one product of its operands: one ``mul.hi`` whose operands are not themselves low product words. Montgomery reduction forms the high word of ``m q`` as well, where ``m`` is a low product word, masked for 62-bit radices; it does not count again. Counts are static, as the kernels' loops are unrolled.
    """
    start = ptx.find(f".entry {name}(")
    if start < 0:
        return (0, 0)
    body = ptx[ptx.index("{", ptx.index(")", start)) :]
    low: set[str] = set()
    counts = [0, 0]
    for line in body.splitlines():
        text = line.split("//", 1)[0].strip().rstrip(";")
        opcode, _, operands = text.partition(" ")
        registers = _REGISTER.findall(operands)
        if not registers:
            continue
        if opcode.startswith("mul.lo.") or (
            opcode.startswith(("and.", "mov.", "cvt."))
            and any(r in low for r in registers[1:])
        ):
            low.add(registers[0])
        elif opcode in ("mul.hi.u32", "mul.hi.u64") and not any(
            r in low for r in registers[1:]
        ):
            counts[opcode.endswith("64")] += 1
    return (counts[0], counts[1])


# Descriptions -------------------------------------------------------------


@dataclass
class Description:
    """Launches of described work, one array per field.

    Launch ``i`` has signature ``signature[i]``; launches of equal signature have the same kind, kernel, variant, configuration, resources, operation counts and stream byte pattern, so per-signature arrays (``kind``, ``kernel``, ``variant``, ``grid``, ``block``, ``shared_bytes``, ``registers``, ``modmul32``, ``modmul64``, ``other_ops``, ``instructions``) hold them once. ``modmul32`` and ``modmul64`` count modular multiplications with 32-bit and 64-bit residues and ``other_ops`` further integer operations of FHElium's native kernels; ``instructions`` counts the executed PTX instructions of generated kernels (instructions per thread times threads), which include their modular multiplications. A generated kernel whose register allocation spills has a further ``local`` stream without an address for the bytes its local loads and stores move (:func:`spill_bytes`), whose allocation bytes are its stack bytes per thread times the threads of the grid. ``stream_sectors`` holds the bytes of the 32-byte sectors that each stream's reads move from L2 to the multiprocessors and ``stream_requests`` the number of 128-byte line requests that carry them for streams that native kernels gather through an index table (0 for other streams, which move their read bytes): a warp requests the lines of the sectors that its 32 index entries select and that no earlier warp of its thread block has read. Streams of launch ``i`` are rows ``stream_offsets[i]:stream_offsets[i + 1]`` of the stream arrays: role code (index into :data:`ROLES`), value (storage identity within this description, -1 when unknown), device address (0 when unknown), read and write bytes, and the base address and bytes of the allocation that holds the stream. ``operator`` and ``call`` give each launch's outermost and innermost operator as indices into ``strings`` (-1 for none); ``invocation`` numbers the outermost operator calls, so launches of one call of a multi-launch operator share it (-1 for none). ``columns`` holds further per-launch arrays by name, such as measured seconds, categories (indices into ``strings``) or occupancy of a recorded trace. ``architecture`` names the device that described the work, which determined registers and shared memory of compiled kernels; ``device`` holds the device properties (``multiprocessors``) that FHElium launch code sized its grids from, when they were taken from a Target rather than the executing device. ``timings`` holds the host seconds of capture and processing.

    Copy metadata in ``columns`` is per launch: ``copy_kind`` encodes 0 for none, 1 for HtoD, 2 for DtoH, 3 for DtoD and 4 for PtoP; ``copy_source_device`` and ``copy_target_device`` use -1 for CPU, nonnegative CUDA indices and -2 for non-copy launches; ``copy_pinned`` is -1 without a host operand, 0 for pageable host memory and 1 for pinned host memory. ``copy_host_numa`` records the NUMA node of the host operand's first page, or -1 when absent or unknown. Stream read bytes and write bytes each give the one-way transfer size. ``device`` is the CUDA device that runs a kernel or memset and the GPU of a copy (its source device unless that is the host), -1 for other graph nodes.
    """

    strings: list[str]
    signature: np.ndarray
    kind: np.ndarray
    kernel: np.ndarray
    variant: np.ndarray
    grid: np.ndarray
    block: np.ndarray
    shared_bytes: np.ndarray
    registers: np.ndarray
    modmul32: np.ndarray
    modmul64: np.ndarray
    other_ops: np.ndarray
    instructions: np.ndarray
    stream_offsets: np.ndarray
    stream_role: np.ndarray
    stream_value: np.ndarray
    stream_address: np.ndarray
    stream_read: np.ndarray
    stream_write: np.ndarray
    stream_allocation: np.ndarray
    stream_allocation_bytes: np.ndarray
    stream_sectors: np.ndarray
    stream_requests: np.ndarray
    operator: np.ndarray
    call: np.ndarray
    invocation: np.ndarray
    architecture: str
    columns: dict[str, np.ndarray] = field(default_factory=dict)
    device: dict[str, int] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    unresolved: dict[str, int] = field(default_factory=dict)
    steps: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 4), np.int64)
    )
    """Program steps of Runner schedules, one row ``(first launch, depth, step, instruction)`` per change: the launches from ``first launch`` up to the next row belong to program entry ``step`` (-1 for work outside any entry) and Runner instruction ``instruction`` of the schedule running at call ``depth``, 0 for a top-level run and ``d + 1`` for a schedule that the step of the last row at depth ``d`` calls. A top-level run always starts a row."""
    edges: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), np.int64)
    )
    """Dependencies of the captured work, one row ``(before, after)`` of launch indices per edge of the captured graph: work captured on one stream depends on the previous work of that stream, and work after an event wait also on the work before the recorded event, including across devices."""
    lifetimes: dict[str, np.ndarray] = field(default_factory=dict)
    """Storage lifetimes of the described work in launch units, launch ``i`` spanning ``[i, i + 1)``, one array per column: ``device`` (-1 for the host), ``bytes``, arena or output-region ``offset``, ``storage`` and ``category`` (indices into ``STORAGES`` and ``CATEGORIES`` of :mod:`fhelium.compile.cost._liveness`), planned interval ``start``/``end``, use interval ``use_start``/``use_end`` (-1 when unused), and for buffers of compiled calls the ``call`` index, argument ``position``, result index ``output`` and the ``launch`` that starts the use (-1 otherwise). Compiled calls contribute their Runner buffers with the intervals the schedule planner assigned; storage allocated outside calls lives from its allocation to its release, and storage that the work uses without allocating it from 0 to its release or the end."""

    def __len__(self) -> int:
        return len(self.signature)

    @property
    def signatures(self) -> int:
        return len(self.kind)

    def counts(self) -> np.ndarray:
        """Launches per signature."""
        return np.bincount(self.signature, minlength=self.signatures)

    def name(self, i: int) -> str:
        """The kernel name of launch ``i``."""
        return self.strings[self.kernel[self.signature[i]]]

    def names(self) -> list[str]:
        """Kernel names per launch."""
        names = [self.strings[k] if k >= 0 else "" for k in self.kernel]
        return [names[s] for s in self.signature]

    def record(self, i: int) -> KernelRecord:
        """The record view of launch ``i``."""
        s = int(self.signature[i])
        begin, end = self.stream_offsets[i], self.stream_offsets[i + 1]
        streams = tuple(
            Stream(
                ROLES[r] if r >= 0 else "workspace",
                int(v) if v >= 0 else None,
                int(a),
                int(b),
            )
            for r, v, a, b in zip(
                self.stream_role[begin:end],
                self.stream_value[begin:end],
                self.stream_read[begin:end],
                self.stream_write[begin:end],
                strict=True,
            )
        )
        text = self.strings
        copy_kind = (
            int(self.columns["copy_kind"][i])
            if "copy_kind" in self.columns
            else 0
        )
        source_device = target_device = host_pinned = host_numa = None
        if copy_kind:
            source_device = int(self.columns["copy_source_device"][i])
            target_device = int(self.columns["copy_target_device"][i])
            pinned = int(self.columns["copy_pinned"][i])
            host_pinned = bool(pinned) if pinned >= 0 else None
            numa = int(self.columns["copy_host_numa"][i])
            host_numa = numa if numa >= 0 else None
        return KernelRecord(
            kind=KINDS[self.kind[s]],
            kernel=text[self.kernel[s]] if self.kernel[s] >= 0 else "",
            variant=text[self.variant[s]] if self.variant[s] >= 0 else "",
            grid=(
                int(self.grid[s, 0]),
                int(self.grid[s, 1]),
                int(self.grid[s, 2]),
            ),
            block=(
                int(self.block[s, 0]),
                int(self.block[s, 1]),
                int(self.block[s, 2]),
            ),
            registers_per_thread=int(self.registers[s]),
            shared_bytes=int(self.shared_bytes[s]),
            modmuls={
                "int32": int(self.modmul32[s]),
                "int64": int(self.modmul64[s]),
            },
            other_ops=int(self.other_ops[s]),
            instructions=int(self.instructions[s]),
            streams=streams,
            copy_kind=_COPY_KINDS[copy_kind],
            source_device=source_device,
            target_device=target_device,
            host_pinned=host_pinned,
            host_numa=host_numa,
            provenance=Provenance(
                text[self.operator[i]] if self.operator[i] >= 0 else None,
                text[self.call[i]] if self.call[i] >= 0 else None,
            ),
        )

    def records(self) -> list[KernelRecord]:
        """Record views of all launches."""
        return [self.record(i) for i in range(len(self))]

    def select(self, rows: np.ndarray) -> Description:
        """The launches ``rows``, in increasing order, as one description with the edges and step records among them."""
        begin = self.stream_offsets[rows]
        counts = self.stream_offsets[rows + 1] - begin
        offsets = np.concatenate(([0], np.cumsum(counts)))
        streams = np.repeat(begin - offsets[:-1], counts) + np.arange(
            offsets[-1]
        )
        position = np.full(len(self) + 1, -1, np.int64)
        position[rows] = np.arange(len(rows))
        edges = position[self.edges]
        steps = self.steps.copy()
        steps[:, 0] = np.searchsorted(rows, steps[:, 0])
        lifetimes = dict(self.lifetimes)
        for k in ("start", "end", "use_start", "use_end"):
            if k in lifetimes:
                lifetimes[k] = np.where(
                    lifetimes[k] >= 0, np.searchsorted(rows, lifetimes[k]), -1
                )
        if "launch" in lifetimes:
            lifetimes["launch"] = np.where(
                lifetimes["launch"] >= 0,
                position[np.maximum(lifetimes["launch"], 0)],
                -1,
            )
        return replace(
            self,
            signature=self.signature[rows],
            operator=self.operator[rows],
            call=self.call[rows],
            invocation=self.invocation[rows],
            stream_offsets=offsets,
            columns={k: v[rows] for k, v in self.columns.items()},
            steps=steps,
            edges=edges[(edges >= 0).all(axis=1)],
            lifetimes=lifetimes,
            **{
                k: getattr(self, k)[streams]
                for k in (
                    "stream_role",
                    "stream_value",
                    "stream_address",
                    "stream_read",
                    "stream_write",
                    "stream_allocation",
                    "stream_allocation_bytes",
                    "stream_sectors",
                    "stream_requests",
                )
            },
        )

    @classmethod
    def concatenate(cls, parts: Sequence[Description]) -> Description:
        """The launches of ``parts`` in order, as one description; stream values are identified by device address across parts."""
        strings: list[str] = []
        ids: dict[str, int] = {}

        def remap(part: Description, codes: np.ndarray) -> np.ndarray:
            table = np.array(
                [ids.setdefault(t, len(ids)) for t in part.strings] or [0],
                np.int64,
            )
            return np.where(codes >= 0, table[np.maximum(codes, 0)], -1)

        per_signature = (
            "kind",
            "grid",
            "block",
            "shared_bytes",
            "registers",
            "modmul32",
            "modmul64",
            "other_ops",
            "instructions",
        )
        per_stream = (
            "stream_role",
            "stream_address",
            "stream_read",
            "stream_write",
            "stream_allocation",
            "stream_allocation_bytes",
            "stream_sectors",
            "stream_requests",
        )
        joined: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                *per_signature,
                *per_stream,
                "kernel",
                "variant",
                "signature",
                "operator",
                "call",
                "invocation",
                "stream_value",
            )
        }
        offsets = [np.zeros(1, np.int64)]
        signatures = streams = invocations = launches = 0
        steps: list[np.ndarray] = [np.zeros((0, 4), np.int64)]
        edges: list[np.ndarray] = [np.zeros((0, 2), np.int64)]
        columns: dict[str, list[np.ndarray]] = {}
        lifetimes: dict[str, list[np.ndarray]] = {}
        for part in parts:
            for k, v in part.lifetimes.items():
                shifted = k in (
                    "start",
                    "end",
                    "use_start",
                    "use_end",
                    "launch",
                )
                lifetimes.setdefault(k, []).append(
                    np.where(v >= 0, v + launches, v) if shifted else v
                )
            for k in per_signature + per_stream:
                joined[k].append(getattr(part, k))
            for k in ("kernel", "variant", "operator", "call"):
                joined[k].append(remap(part, getattr(part, k)))
            joined["signature"].append(part.signature + signatures)
            joined["invocation"].append(
                np.where(
                    part.invocation >= 0, part.invocation + invocations, -1
                )
            )
            joined["stream_value"].append(part.stream_value)
            offsets.append(part.stream_offsets[1:] + streams)
            signatures += part.signatures
            streams += len(part.stream_role)
            invocations += (
                int(part.invocation.max()) + 1 if len(part.invocation) else 0
            )
            for k, v in part.columns.items():
                columns.setdefault(k, []).append(v)
            steps.append(part.steps + [launches, 0, 0, 0])
            edges.append(part.edges + launches)
            launches += len(part)
        strings = list(ids)
        arrays = {
            k: np.concatenate(v) if v else np.zeros(0, np.int64)
            for k, v in joined.items()
        }
        address = arrays["stream_address"]
        value = np.full(len(address), -1, np.int64)
        known = address != 0
        value[known] = np.unique(address[known], return_inverse=True)[1]
        arrays["stream_value"] = value
        return cls(
            strings=strings,
            steps=np.concatenate(steps),
            edges=np.concatenate(edges),
            stream_offsets=np.concatenate(offsets),
            architecture=parts[0].architecture if parts else "",
            device=parts[0].device if parts else {},
            columns={k: np.concatenate(v) for k, v in columns.items()},
            lifetimes={k: np.concatenate(v) for k, v in lifetimes.items()},
            timings={
                k: sum(p.timings.get(k, 0.0) for p in parts)
                for k in (parts[0].timings if parts else {})
            },
            unresolved={k: v for p in parts for k, v in p.unresolved.items()},
            **arrays,
        )


def _multiprocessors(target: Any) -> int:
    """The multiprocessor count of ``target`` that FHElium launch code sizes grids from, 0 for the executing device."""
    if isinstance(target, str):
        from ..target import Target

        target = Target.parse(target)
    return (
        0 if target is None else int(target.get("devices.gpu.multiprocessors"))
    )


def _execution_devices(values: object) -> list[torch.device]:
    """The CUDA devices of Tensors in ``values`` in first-appearance order, or the current CUDA device when ``values`` hold none, followed by the other devices on which the caching allocator holds memory, whose resources the call may use."""
    found: list[torch.Tensor] = []
    _tensors(values, found, set())
    devices = list(dict.fromkeys(t.device for t in found if t.is_cuda))
    devices = devices or [torch.device("cuda", torch.cuda.current_device())]
    others = (torch.device("cuda", i) for i in range(torch.cuda.device_count()))
    return devices + [
        d for d in others if d not in devices and torch.cuda.memory_reserved(d)
    ]


class _PageableCopies(TorchDispatchMode):
    """Record pageable host transfers through CUDA's captureable memcpy API."""

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if function == torch.ops.aten.copy_.default:
            target, source = args[:2]
            host = source if source.device.type == "cpu" else target
            route = {source.device.type, target.device.type}
            if route == {"cpu", "cuda"} and not host.is_pinned():
                return _native().capture_copy_(target, source)
        elif function == torch.ops.aten._to_copy.default:
            source = args[0]
            device = torch.device(kwargs.get("device") or source.device)
            if {source.device.type, device.type} == {"cpu", "cuda"}:
                pinned = (
                    source.is_pinned()
                    if source.device.type == "cpu"
                    else kwargs.get("pin_memory", False)
                )
                if not pinned:
                    options = kwargs.copy()
                    options.pop("non_blocking", None)
                    target = torch.empty_like(source, **options)
                    return _native().capture_copy_(target, source)
        return function(*args, **kwargs)


def _results(value: object, found: list[int]) -> list[int]:
    """Payload storage addresses of the Ciphertexts in a compiled function's returned structure, in result order."""
    from fhelium.values import Ciphertext

    if isinstance(value, Ciphertext):
        found.append(
            0 if value.data is None else value.data.untyped_storage().data_ptr()
        )
    elif isinstance(value, (tuple, list)):
        for item in value:
            _results(item, found)
    return found


def _capture(
    call: Callable[[], object],
    multiprocessors: int,
    devices: Sequence[torch.device],
) -> tuple[Any, list[Any], list[Run], float]:
    """Capture ``call`` on dedicated streams for ``devices``; return the description tables, the compiled functions that ran, their calls and the host seconds."""
    from fhelium.backend.runner import detach_returned_outputs

    ops = _native()
    runs: list[Run] = []
    rows: dict[int, list[list[int]]] = {}
    outer = observing_calls.get()

    def observe(
        callable_: Any, signature: Any, specialization: Any, leaves: tuple
    ) -> object:
        first, allocated = ops.describe_position(), ops.describe_allocations()
        inputs = [
            (
                leaves[i].data.untyped_storage().data_ptr(),
                leaves[i].data.untyped_storage().nbytes(),
            )
            for i in specialization.positions
        ]
        result = (
            specialization.run(leaves)
            if outer is None
            else outer(callable_, signature, specialization, leaves)
        )
        # The Runner exists after the first run.
        if id(specialization) not in rows:
            rows[id(specialization)] = runner_rows(specialization)
        runs.append(
            Run(
                rows[id(specialization)],
                inputs,
                constants(specialization),
                first,
                ops.describe_position(),
                (allocated, ops.describe_allocations()),
                _results(result, []),
            )
        )
        return result

    # A run moves earlier outputs that still occupy the arena to new memory
    # before overwriting it; that copy must execute, not enter the capture.
    detach_returned_outputs()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    streams = [torch.cuda.Stream(device=device) for device in devices]
    primary, *peers = streams
    started = time.perf_counter()
    ops.describe_begin(multiprocessors)
    try:
        with ExitStack() as context:
            for stream in reversed(streams):
                context.enter_context(torch.cuda.stream(stream))
            context.callback(
                observing_calls.reset, observing_calls.set(observe)
            )
            with (
                collecting_calls() as called,
                torch.cuda.graph(
                    graph, stream=primary, capture_error_mode="relaxed"
                ),
            ):
                # Cross-device copies wait on both devices' current streams.
                # Join every participating stream to this capture first.
                for stream in peers:
                    stream.wait_stream(primary)
                with _PageableCopies():
                    call()
                for stream in peers:
                    primary.wait_stream(stream)
        tables = ops.describe_end(graph.raw_cuda_graph())
    except BaseException:
        ops.describe_abandon()
        raise
    finally:
        graph.reset()
    return tables, list(called.values()), runs, time.perf_counter() - started


def _table(tensor: torch.Tensor) -> np.ndarray:
    return tensor.numpy()


def _build(
    tables: Any,
    generated: Mapping[str, _Generated],
    roles: Mapping[int, int],
    runs: Sequence[Run],
) -> Description:
    (
        nodes_t,
        notes_t,
        streams_t,
        frames_t,
        frame_streams_t,
        steps_t,
        edges_t,
        allocations_t,
        strings,
    ) = tables
    nodes, notes = _table(nodes_t), _table(notes_t)
    note_streams, frames = _table(streams_t), _table(frames_t)
    frame_streams = _table(frame_streams_t)
    strings = list(strings)
    n = len(nodes)
    note_begin = np.concatenate(([0], notes[:-1, 4])) if len(notes) else notes

    # Outermost operator of each frame.
    root = np.arange(len(frames))
    for f in range(len(frames)):
        parent = frames[f, 1]
        if parent >= 0:
            root[f] = root[parent]
    innermost = nodes[:, 14] if n else np.zeros(0, np.int64)
    if len(frames):
        inner = np.maximum(innermost, 0)
        invocation = np.where(innermost >= 0, root[inner], -1)
        operator = np.where(innermost >= 0, frames[root[inner], 0], -1)
        call = np.where(innermost >= 0, frames[inner, 0], -1)
    else:
        operator = call = invocation = np.full(n, -1, np.int64)

    workspace = ROLES.index("workspace")
    unresolved: dict[str, int] = {}
    offsets = np.zeros(n + 1, np.int64)
    pieces: list[np.ndarray] = []
    attributed: set[int] = set()
    variant = np.full(n, -1, np.int64)
    # Modular multiplications (32, 64 bits), other operations, instructions.
    counts = np.zeros((n, 4), np.int64)
    string_id = {name: i for i, name in enumerate(strings)}
    generated_id = {
        string_id[k]: v for k, v in generated.items() if k in string_id
    }
    for i in range(n):
        kind, note = nodes[i, 0], nodes[i, 13]
        rows = None
        if note >= 0:
            rows = note_streams[note_begin[note] : notes[note, 4]].copy()
            variant[i] = notes[note, 0]
            counts[i, :3] = notes[note, 1:4]
            kernel = generated_id.get(nodes[i, 1])
            if strings[notes[note, 0]] == "generated":
                if kernel is None:
                    unresolved[strings[nodes[i, 1]]] = (
                        unresolved.get(strings[nodes[i, 1]], 0) + 1
                    )
                    rows[:, 3] = 0
                else:
                    pointers = [
                        a
                        for t, a in zip(
                            kernel.parameter_types, kernel.access, strict=False
                        )
                        if t.startswith("*")
                    ]
                    if len(pointers) == len(rows):
                        access = np.asarray(pointers, dtype=bool).reshape(-1, 2)
                        size = rows[:, 2].copy()
                        rows[:, 2] = np.where(access[:, 0], size, 0)
                        rows[:, 3] = np.where(access[:, 1], size, 0)
                    else:
                        unresolved[strings[nodes[i, 1]]] = (
                            unresolved.get(strings[nodes[i, 1]], 0) + 1
                        )
                    threads = int(
                        np.prod(nodes[i, 2:5]) * np.prod(nodes[i, 5:8])
                    )
                    counts[i, 0] = kernel.modmuls[0] * threads
                    counts[i, 1] = kernel.modmuls[1] * threads
                    counts[i, 3] = kernel.instructions * threads
                rows[:, 6] = rows[:, 2]
                rows[:, 7] = 0
                rows[:, 0] = -1
                if kernel is not None and any(kernel.spills):
                    # Local memory of the launch: its stack bytes per thread
                    # for every thread of the grid.
                    rows = np.vstack(
                        [
                            rows,
                            [
                                ROLES.index("local"),
                                0,
                                kernel.spills[0] * threads,
                                kernel.spills[1] * threads,
                                0,
                                nodes[i, 11] * threads,
                                kernel.spills[0] * threads,
                                0,
                            ],
                        ]
                    )
        elif kind == 0 or (
            innermost[i] >= 0 and innermost[i] not in attributed
        ):
            frame = innermost[i]
            if frame >= 0 and frame not in attributed:
                attributed.add(frame)
                rows = frame_streams[frames[frame, 4] : frames[frame, 5]]
        elif kind in (1, 2):
            size = nodes[i, 12]
            rows = np.array(
                [
                    [
                        workspace,
                        0,
                        size if kind == 2 else 0,
                        size,
                        0,
                        size,
                        size if kind == 2 else 0,
                        0,
                    ]
                ],
                np.int64,
            )
        if rows is not None and len(rows):
            pieces.append(rows)
            offsets[i + 1] = len(rows)
    offsets = np.cumsum(offsets)
    streams = np.concatenate(pieces) if pieces else np.zeros((0, 8), np.int64)

    # Values: storage addresses in first-access order; roles of unknown
    # streams from the caller's role map, else by whether the program writes
    # them.
    addresses = streams[:, 1]
    known = addresses != 0
    value = np.full(len(streams), -1, np.int64)
    if known.any():
        _, inverse = np.unique(addresses[known], return_inverse=True)
        value[known] = inverse
    role = streams[:, 0].copy()
    if len(streams):
        mapped = np.array([roles.get(int(a), -1) for a in addresses], np.int64)
        role = np.where(mapped >= 0, mapped, role)
        written = np.zeros(int(value.max()) + 2 if len(value) else 1, bool)
        np.logical_or.at(written, value[streams[:, 3] > 0] + 1, True)
        unknown = role < 0
        role = np.where(
            unknown & written[value + 1],
            ROLES.index("ciphertext"),
            np.where(unknown, ROLES.index("table"), role),
        )

    # Signatures.
    keys: dict[tuple, int] = {}
    signature = np.zeros(n, np.int64)
    shared = nodes[:, 8] + nodes[:, 9] if n else np.zeros(0, np.int64)
    pattern = np.column_stack((role, streams[:, 2:4])).tolist()
    stream_keys = [
        tuple(map(tuple, pattern[a:b]))
        for a, b in zip(
            offsets[:-1].tolist(), offsets[1:].tolist(), strict=True
        )
    ]
    for i in range(n):
        key = (
            int(nodes[i, 0]),
            int(nodes[i, 1]),
            int(variant[i]),
            tuple(nodes[i, 2:8].tolist()),
            int(shared[i]),
            int(nodes[i, 10]),
            tuple(counts[i].tolist()),
            stream_keys[i],
        )
        signature[i] = keys.setdefault(key, len(keys))
    first = np.zeros(len(keys), np.int64)
    first[signature[::-1]] = np.arange(n)[::-1]
    steps = _table(steps_t)
    # Top-level Runner instruction of every launch, -1 before the first.
    instructions = np.full(n, -1, np.int64)
    if len(steps):
        top = steps[steps[:, 1] == 0]
        found = np.searchsorted(top[:, 0], np.arange(n), "right") - 1
        instructions[found >= 0] = top[found[found >= 0], 3]
    launch_columns = {
        name: nodes[:, 15 + j] for j, name in enumerate(_LAUNCH_COLUMNS)
    }
    lifetimes = described(
        n,
        launch_columns["device"],
        offsets,
        streams[:, 4],
        streams[:, 5],
        streams[:, 2],
        (
            launch_columns["copy_kind"],
            launch_columns["copy_source_device"],
            launch_columns["copy_target_device"],
        ),
        runs,
        _table(allocations_t),
        instructions,
    )
    return Description(
        strings=strings,
        signature=signature,
        kind=nodes[first, 0].astype(np.int8),
        kernel=nodes[first, 1],
        variant=variant[first],
        grid=nodes[first, 2:5],
        block=nodes[first, 5:8],
        shared_bytes=shared[first],
        registers=nodes[first, 10],
        modmul32=counts[first, 0],
        modmul64=counts[first, 1],
        other_ops=counts[first, 2],
        instructions=counts[first, 3],
        stream_offsets=offsets,
        stream_role=role.astype(np.int8),
        stream_value=value,
        stream_address=addresses,
        stream_read=streams[:, 2],
        stream_write=streams[:, 3],
        stream_allocation=streams[:, 4],
        stream_allocation_bytes=streams[:, 5],
        stream_sectors=streams[:, 6],
        stream_requests=streams[:, 7],
        operator=operator.astype(np.int64),
        call=call.astype(np.int64),
        invocation=invocation.astype(np.int64),
        architecture=_architecture(),
        columns=launch_columns,
        unresolved=unresolved,
        steps=steps,
        edges=_table(edges_t),
        lifetimes=lifetimes,
    )


def _architecture() -> str:
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


def _tensors(
    value: object, found: list[torch.Tensor], seen: set[int], depth: int = 0
) -> None:
    if depth > 6 or id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        found.append(value)
        return
    if isinstance(value, Mapping):
        for item in value.values():
            _tensors(item, found, seen, depth + 1)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _tensors(item, found, seen, depth + 1)
    elif hasattr(value, "__dict__") or hasattr(value, "__slots__"):
        names = list(getattr(value, "__dict__", {}))
        names += list(getattr(type(value), "__slots__", ()))
        for name in names:
            try:
                item = getattr(value, name)
            except AttributeError:
                continue
            _tensors(item, found, seen, depth + 1)


def _role_map(roles: Mapping[str, object] | None) -> dict[int, int]:
    result: dict[int, int] = {}
    for name, objects in (roles or {}).items():
        code = ROLES.index(name)
        found: list[torch.Tensor] = []
        _tensors(objects, found, set())
        for tensor in found:
            if tensor.is_cuda:
                result[tensor.data_ptr()] = code
    return result


def describe(
    op: str | Callable[..., object],
    *args: object,
    target: Any = None,
    **kwargs: object,
) -> Description:
    """Describe the launches of one call of ``op`` without executing them.

    ``op`` is an operator name such as ``"fhelium_rns_ops::rescale"`` or a callable; ``args`` and ``kwargs`` are its arguments, whose Tensors need correct shapes, dtypes and devices but not initialized contents. Host Tensor operands of a CPU/CUDA copy must be pinned, as required by Torch stream capture. Describing needs the CUDA device that the arguments reside on. The description captures a dedicated stream on each CUDA device found among the arguments (the current device when there are none) and on each other device on which the caching allocator holds memory, with event dependencies joining them into one graph. With ``target``, FHElium launch code sizes grids from the Target's multiprocessor count instead of the executing device's; ATen kernels keep the launch configuration of the executing device.
    """
    function = _operator(op) if isinstance(op, str) else op
    multiprocessors = _multiprocessors(target)
    devices = _execution_devices((args, kwargs))
    with torch.cuda.device(devices[0]):
        tables, called, runs, seconds = _capture(
            lambda: function(*args, **kwargs), multiprocessors, devices
        )
        started = time.perf_counter()
        description = _build(tables, generated_kernels(called), {}, runs)
    description.device = (
        {"multiprocessors": multiprocessors} if multiprocessors else {}
    )
    description.timings = {
        "capture_seconds": seconds,
        "build_seconds": time.perf_counter() - started,
    }
    return description


def describe_program(
    function: Callable[..., object],
    *args: object,
    roles: Mapping[str, object] | None = None,
    target: Any = None,
    **kwargs: object,
) -> Description:
    """Describe the launches of one call of a compiled program without executing them.

    ``function`` is a compiled function (:func:`fhelium.compile.compile`), whose specialization for ``args`` is prepared without running it, or any callable whose compiled functions already have prepared specializations for the call. Generated kernels are identified through the compiled functions that run during the call and those they call. ``roles`` maps role names of :data:`ROLES` to objects whose Tensors, found through containers and attributes, have that role, such as ``{"key": engine.keys}``; other operands of generated and Torch kernels count as ciphertexts when the program writes them and as tables otherwise. ``target`` is as for :func:`describe`.
    """
    if isinstance(function, CompiledCallable):
        function.prepare(*args, **kwargs)
    role_map = _role_map(roles)
    multiprocessors = _multiprocessors(target)
    devices = _execution_devices((args, kwargs))
    with torch.cuda.device(devices[0]):
        tables, called, runs, seconds = _capture(
            lambda: function(*args, **kwargs), multiprocessors, devices
        )
        started = time.perf_counter()
        generated = generated_kernels(called)
        lookup = time.perf_counter() - started
        description = _build(tables, generated, role_map, runs)
    description.device = (
        {"multiprocessors": multiprocessors} if multiprocessors else {}
    )
    description.timings = {
        "capture_seconds": seconds,
        "kernel_lookup_seconds": lookup,
        "build_seconds": time.perf_counter() - started - lookup,
    }
    return description


def _operator(name: str) -> Callable[..., object]:
    _native()
    namespace, _, rest = name.partition("::")
    operator, _, overload = rest.partition(".")
    packet = getattr(getattr(torch.ops, namespace), operator)
    return getattr(packet, overload) if overload else packet


__all__ = [
    "Description",
    "describe",
    "describe_program",
    "generated_kernels",
    "ptx_access",
]

"""Storage lifetimes of described or recorded work and their peak bytes.

A lifetime row holds ``bytes`` of storage on one memory resource over its planned interval: a Runner buffer from the start that the schedule planner assigned, or from its allocation, to its release; a storage block outside compiled schedules, such as an argument, evaluation key, table, weight or the result of an operation, from its allocation or from the start of the work when it already exists, to its release or the end of the work. The peak of a memory resource is the largest sum of the bytes of rows whose planned intervals contain one instant. :class:`~fhelium.compile.cost.CostModel` computes the peak of a description from these rows in launch units.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from fhelium._mlir._mlir_libs import _fhelium_cost

# Storage classes of Runner buffers, in the order of Runner.lifetimes.
CLASSES = (
    "input",
    "output",
    "arena",
    "material",
    "state",
    "internal",
    "pinned",
)

# Lifetime storage of Runner storage classes; inputs after the payloads are
# bound constants.
STORAGE = {
    "input": "input",
    "output": "output",
    "arena": "arena",
    "material": "resident",
    "state": "resident",
    "internal": "allocation",
    "pinned": "pinned",
}

STORAGES = _fhelium_cost.STORAGES
CATEGORIES = (
    "ciphertext",
    "plaintext",
    "key",
    "table",
    "intermediate",
    "workspace",
    "unknown",
)


def material(value: object) -> str:
    from fhelium.values import Ciphertext, Plaintext

    if isinstance(value, Ciphertext):
        return "ciphertext"
    if isinstance(value, Plaintext):
        return "plaintext"
    if isinstance(value, torch.Tensor):
        return "table"
    return "key"


def constants(specialization: Any) -> list[tuple[str, int, int]]:
    """Category, storage address and storage bytes of each constant that ``specialization`` binds, read at a call: later calls can bind other materials and release these."""
    materials = specialization.materials
    found = []
    for (kind, item, _), held in zip(
        specialization.recipes, specialization.constants, strict=True
    ):
        storage = held.untyped_storage()
        found.append(
            (
                material(materials[item])
                if kind == "material"
                else "plaintext"
                if kind == "plaintexts"
                else "table",
                storage.data_ptr(),
                storage.nbytes(),
            )
        )
    return found


def runner_rows(specialization: Any) -> list[list[int]]:
    """Runner lifetime rows of ``specialization``."""
    return [list(row) for row in specialization.function._runner.lifetimes()]


@dataclass
class Buffer:
    """One buffer of a compiled call: its lifetime storage, device (-1 for the host), bytes (-1 unknown), arena or output-region offset (-1 none), argument position and result index (-1 none), use and planned intervals, the launch of the call that starts its use (None without one), storage address (0 unknown) and, for a bound constant, its category."""

    storage: str
    device: int
    bytes: int
    offset: int
    position: int
    output: int
    use: tuple[int, int]
    planned: tuple[int, int] | None
    launch: int | None
    address: int
    category: str | None = None


def buffers(
    rows: list[list[int]],
    payloads: int,
    bound: list[tuple[str, int, int]],
    instructions: Sequence[int],
    times: Sequence[tuple[int, int] | None],
) -> list[Buffer]:
    """The buffers of one call of a compiled function with Runner lifetime ``rows``, ``payloads`` Ciphertext arguments and bound constants ``bound`` (:func:`constants`).

    ``instructions`` and ``times`` give, for every launch of the call, the top-level Runner instruction that issued it and its ``(start, end)``, or None without one. An instruction range covers the launches that its instructions issued, from the start of the first to the end of the last; a range without launches is the instant at the start of the next launch. Buffers of called schedules take the range of their call instruction. Inputs and bound constants (``input`` and ``resident``) are used for the whole call; the caller places their storage. Outputs live until the end of the call.
    """
    timed = [i for i, t in enumerate(times) if t is not None]
    if not timed:
        return []
    order = sorted(timed, key=lambda i: instructions[i])
    pcs = np.array([instructions[i] for i in order], np.int64)
    starts = np.array([times[i][0] for i in order], np.int64)  # type: ignore[index]
    ends = np.array([times[i][1] for i in order], np.int64)  # type: ignore[index]
    call_start, call_end = int(starts.min()), int(ends.max())
    # Range minimum and maximum over launches ordered by instruction.
    lows, highs = [starts], [ends]
    while 2 ** len(lows) <= len(pcs):
        w = 2 ** (len(lows) - 1)
        lows.append(np.minimum(lows[-1][:-w], lows[-1][w:]))
        highs.append(np.maximum(highs[-1][:-w], highs[-1][w:]))
    following = np.minimum.accumulate(starts[::-1])[::-1]

    def interval(first: int, last: int) -> tuple[int, int, int | None]:
        lo = int(np.searchsorted(pcs, first, "left"))
        hi = int(np.searchsorted(pcs, last, "right"))
        if lo == hi:
            t = int(following[lo]) if lo < len(pcs) else call_end
            return t, t, None
        k = (hi - lo).bit_length() - 1
        return (
            int(min(lows[k][lo], lows[k][hi - 2**k])),
            int(max(highs[k][lo], highs[k][hi - 2**k])),
            order[lo],
        )

    found: list[Buffer] = []
    for (
        _,
        kind,
        device,
        size,
        offset,
        depth,
        position,
        output,
        first,
        last,
        planned_first,
        planned_last,
        caller,
        address,
    ) in rows:
        storage = STORAGE[CLASSES[kind]]
        if depth and storage in ("input", "output"):
            continue  # buffers of the caller
        category = None
        launch = None
        use: tuple[int, int] = (call_start, call_end)
        planned: tuple[int, int] | None = use
        if position >= payloads:
            storage = "resident"
            category, address, size = bound[position - payloads]
        elif position >= 0:
            storage = "input"
        elif storage == "resident":
            category = "table"
        else:
            if depth:
                *range_, launch = interval(caller, caller)
                use = planned = (range_[0], range_[1])
            else:
                *range_, launch = interval(first, last)
                use = (range_[0], range_[1])
                planned = (
                    None
                    if planned_first < 0
                    else interval(planned_first, planned_last)[:2]
                )
            if output >= 0 and not depth:
                use = (use[0], call_end)
                if planned is not None:
                    planned = (planned[0], call_end)
                elif offset >= 0:
                    planned = (call_start, call_end)  # output region
        found.append(
            Buffer(
                storage,
                device,
                size,
                offset,
                position,
                output if not depth else -1,
                use,
                planned,
                launch,
                address,
                category,
            )
        )
    return found


def peaks(
    resource: Sequence[Any],
    size: Sequence[int | None],
    start: Sequence[int | None],
    end: Sequence[int | None],
) -> dict[Any, int]:
    """The peak bytes of every resource: the largest sum of ``size`` over the rows of that resource whose interval ``[start, end)`` contains one instant. Rows without bytes or interval, or with an empty interval, hold nothing."""
    deltas: dict[Any, list[tuple[int, int]]] = {}
    for r, b, s, e in zip(resource, size, start, end, strict=True):
        if b is None or b <= 0 or s is None or e is None or e <= s:
            continue
        deltas.setdefault(r, []).extend(((s, b), (e, -b)))
    found = {}
    for r, items in deltas.items():
        items.sort(key=lambda item: (item[0], item[1]))
        live = peak = 0
        for _, b in items:
            live += b
            peak = max(peak, live)
        found[r] = peak
    return found


def described(
    n: int,
    launch_device: np.ndarray,
    stream_offsets: np.ndarray,
    stream_allocation: np.ndarray,
    stream_allocation_bytes: np.ndarray,
    stream_read: np.ndarray,
    copy: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    runs: Sequence[Any],
    allocations: np.ndarray,
    instructions: np.ndarray,
) -> dict[str, np.ndarray]:
    """The lifetime rows of a description of ``n`` launches, in launch units: launch ``i`` spans ``[i, i + 1)``.

    ``runs`` lists the compiled calls of the description (:class:`Run`), ``allocations`` the caching allocator requests made while describing (``(1 allocation or 0 free request, device, address, bytes, launches before the request)``) and ``instructions`` the top-level Runner instruction of every launch. ``copy`` gives the copy kind, source and target device of every launch. Calls contribute their Runner buffers (:func:`buffers`); allocations outside calls, and storage that calls or other launches use without allocating it while described, are storage blocks. A block allocated before the description starts at 0, and one never released ends at ``n``. Results of calls live until the end of the last call or launch that uses their storage.
    """
    columns: dict[str, list[int]] = {
        k: []
        for k in (
            "device",
            "bytes",
            "offset",
            "storage",
            "category",
            "start",
            "end",
            "use_start",
            "use_end",
            "call",
            "position",
            "output",
            "launch",
            "address",
        )
    }

    def add(**row: int) -> int:
        for k, v in columns.items():
            v.append(row.get(k, -1))
        return len(columns["device"]) - 1

    inside = np.zeros(len(allocations), bool)
    for run in runs:
        inside[run.allocations[0] : run.allocations[1]] = True
    # Blocks allocated while described outside calls: address -> rows.
    blocks: dict[int, list[int]] = {}
    seen: set[int] = set()
    # First free request of storage allocated before the description.
    released: dict[int, int] = {}
    for e, (action, device, address, size, position) in enumerate(
        allocations.tolist()
    ):
        if action == 1:
            seen.add(address)
            if not inside[e]:
                blocks.setdefault(address, []).append(
                    add(
                        device=device,
                        bytes=size,
                        storage=STORAGES.index("allocation"),
                        category=CATEGORIES.index("workspace"),
                        start=position,
                        end=n,
                    )
                )
        else:
            found = blocks.get(address)
            if found and columns["end"][found[-1]] == n:
                columns["end"][found[-1]] = position
            elif address not in seen:
                released.setdefault(address, position)
    preexisting: dict[int, int] = {}
    # Rows of call results by storage address.
    results: dict[int, int] = {}

    def use(row: int, begin: int, end: int) -> None:
        if columns["use_start"][row] < 0:
            columns["use_start"][row], columns["use_end"][row] = begin, end
        else:
            columns["use_start"][row] = min(columns["use_start"][row], begin)
            columns["use_end"][row] = max(columns["use_end"][row], end)

    def held(
        address: int,
        device: int,
        size: int,
        storage: str,
        category: str,
        begin: int,
        end: int,
    ) -> None:
        """Storage that work uses over ``[begin, end)`` without allocating it."""
        if not address or size <= 0:
            return
        row = results.get(address)
        if row is not None and columns["start"][row] <= begin:
            columns["end"][row] = max(columns["end"][row], end)
            return
        for row in reversed(blocks.get(address, ())):
            if columns["start"][row] <= begin:
                use(row, begin, end)
                if category not in ("workspace", "unknown"):
                    columns["category"][row] = CATEGORIES.index(category)
                return
        row = preexisting.get(address)
        if row is None:
            row = preexisting[address] = add(
                device=device,
                bytes=size,
                storage=STORAGES.index(storage),
                category=CATEGORIES.index(category),
                start=0,
                end=released.get(address, n),
            )
        use(row, begin, end)

    call_of = np.full(n, -1, np.int64)
    for k, run in enumerate(runs):
        call_of[run.first : run.end] = k
    for k, run in enumerate(runs):
        times = [(i, i + 1) for i in range(run.first, run.end)]
        for b in buffers(
            run.rows,
            len(run.inputs),
            run.bound,
            instructions[run.first : run.end].tolist(),
            times,
        ):
            if b.storage in ("input", "resident"):
                address, size = (
                    run.inputs[b.position]
                    if b.storage == "input"
                    else (b.address, b.bytes)
                )
                held(
                    address,
                    b.device,
                    size,
                    b.storage,
                    b.category or "ciphertext",
                    *b.use,
                )
                continue
            if b.planned is None:
                continue
            row = add(
                device=b.device,
                bytes=b.bytes,
                offset=b.offset,
                storage=STORAGES.index(b.storage),
                category=CATEGORIES.index(
                    "intermediate" if b.use[0] != b.use[1] else "workspace"
                ),
                start=b.planned[0],
                end=b.planned[1],
                use_start=b.use[0],
                use_end=b.use[1],
                call=k,
                position=b.position,
                output=b.output,
                launch=-1 if b.launch is None else run.first + b.launch,
            )
            if 0 <= b.output < len(run.outputs):
                results[run.outputs[b.output]] = row
    # Storage that launches outside calls use.
    for i in np.flatnonzero(call_of < 0).tolist():
        for s in range(int(stream_offsets[i]), int(stream_offsets[i + 1])):
            device = int(launch_device[i])
            if copy is not None and copy[0][i]:
                device = int(copy[1][i] if stream_read[s] > 0 else copy[2][i])
            held(
                int(stream_allocation[s]),
                device,
                int(stream_allocation_bytes[s]),
                "input",
                "unknown",
                i,
                i + 1,
            )
    return {k: np.asarray(v, np.int64) for k, v in columns.items()}


@dataclass
class Run:
    """One compiled call of a description: its Runner lifetime rows, the storage ``(address, bytes)`` of its Ciphertext arguments, bound constants, launches ``[first, end)``, allocator requests ``allocations`` and the storage addresses of its Ciphertext results."""

    rows: list[list[int]]
    inputs: list[tuple[int, int]]
    bound: list[tuple[str, int, int]]
    first: int
    end: int
    allocations: tuple[int, int]
    outputs: list[int]

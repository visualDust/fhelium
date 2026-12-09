"""Calibration microbenchmarks that measure the Target fields of a local GPU.

:func:`calibrate` runs each microbenchmark on one CUDA device and returns the calibration record: measured ``values`` by Target path and the raw ``measurements`` behind them. Device times are medians of CUDA-event intervals after one warm-up; a sleeping kernel precedes each timed interval so that the interval contains no host submission time.

- Device memory: Triton kernels that read (sum), write (fill) and copy a buffer of at least eight L2 capacities give the read, write and copy bandwidth; each takes the best of a few tile shapes.
- L2 reuse capacity: a producer kernel writes ``S`` bytes and eight consumer kernels then read them in turn, for ``S`` from 1/16 of to 4 times the L2 capacity in eighth-octave steps. With the time :math:`t(S)` of the eight reads, its value :math:`t_0` at 64 KiB and the measured DRAM and L2 read bandwidths, the fraction read from L2 is :math:`h(S) = (8S/B_{dram} + t_0 - t(S)) / (8S/B_{dram} - 8S/B_{L2})`, clipped to [0, 1]; the reuse capacity is the largest swept ``S`` with :math:`h(S) \\ge 0.9`, the knee of the curve.
- L2 bandwidth: one kernel reads or writes a buffer of a quarter of the L2 capacity many times, bypassing L1.
- L2 gather throughput: resident indexed gathers over multiple permutations and dimensions fit line-request and 32-byte sector traffic under the complete hardware max model; another dimension and permutation are held out.
- Load latency: one thread follows a chain of dependent loads, each reading the index of the next and bypassing L1. For L2 the chain visits the 128-byte lines of a buffer of a quarter of the L2 capacity in random order after a pass that loads them; for device memory it visits each line of a buffer once, page by page and in random order within each 2 MiB page, after a write of twice the L2 capacity has displaced the buffer from L2. The latency is the time per load.
- Montgomery modular multiplication: each thread runs independent chains of 32- or 64-bit Montgomery products (two low and two high multiplications, one subtraction and one conditional addition); throughput is products per second over the device. The same kernel reads the SM cycle counter and the global timer, which give the sustained SM clock.
- Launch and Graph node: one-element kernels queued behind a sleeping kernel give the device-side interval between consecutive launches; a CUDA Graph of the same kernels gives the interval per node.
- Sustained clock: one SM-clock read after rotations of a batch of 8 ciphertexts on chain basis 2 run for 6 s.
- Thread-block dispatch: the time difference of two empty kernels of 2^16 and 2^18 blocks, divided by the difference in blocks.
"""

from __future__ import annotations

import dataclasses
import json
import statistics
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ._device import query

if TYPE_CHECKING:
    from . import Platform, Target

import torch
import triton
import triton.language as tl


def _hold(seconds: float = 2e-4) -> None:
    """Enqueue a sleeping kernel, so the work submitted after it is queued before the device reaches it and timed intervals exclude host submission."""
    clock = query(torch.cuda.current_device())[0]["devices.gpu.max_clock_hz"]
    torch.cuda._sleep(int(seconds * clock))


def _events(
    function: Callable[[], object], repeats: int, hold: float = 2e-4
) -> float:
    """Median device seconds of ``function`` over ``repeats`` runs after one warm-up, each queued behind a sleeping kernel of ``hold`` seconds."""
    function()
    times = []
    for _ in range(repeats):
        _hold(hold)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e-3)
    return statistics.median(times)


@triton.jit
def _read(source, partial, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        source + offsets, mask=offsets < n, other=0, cache_modifier=".cg"
    )
    tl.store(partial + tl.program_id(0), tl.sum(values))


@triton.jit
def _write(target, n, value, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        target + offsets, tl.full((BLOCK,), value, tl.int32), mask=offsets < n
    )


@triton.jit
def _copy(source, target, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(target + offsets, tl.load(source + offsets, mask=mask), mask=mask)


@triton.jit
def _read_repeated(source, partial, tiles, repeats, BLOCK: tl.constexpr):
    program = tl.program_id(0)
    total = tl.zeros((BLOCK,), tl.int32)
    for r in range(repeats):
        tile = (program + r * 7) % tiles
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        total += tl.load(source + offsets, cache_modifier=".cg")
    tl.store(partial + program, tl.sum(total))


@triton.jit
def _write_repeated(target, tiles, repeats, BLOCK: tl.constexpr):
    program = tl.program_id(0)
    for r in range(repeats):
        tile = (program + r * 7) % tiles
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        tl.store(
            target + offsets,
            tl.full((BLOCK,), r, tl.int32),
            cache_modifier=".cg",
        )


@triton.jit
def _chase(chain, result, start, steps):
    index = start
    for _ in range(steps):
        index = tl.load(chain + index, cache_modifier=".cg")
    tl.store(result, index)


@triton.jit
def _empty(value):
    pass


@triton.jit
def _clock():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %clock64;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )


@triton.jit
def _globaltimer():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;",
        "=l",
        [],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _montgomery(
    values, cycles, nanoseconds, constants, iterations, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(constants)
    q_inverse = tl.load(constants + 1)
    a0 = tl.load(values + offsets)
    a1 = a0 + 1
    a2 = a0 + 2
    a3 = a0 + 3
    b = a0 | 1
    start_cycles = _clock()
    start_time = _globaltimer()
    for _ in range(iterations):
        low = a0 * b
        high = tl.umulhi(a0, b)
        correction = tl.umulhi(low * q_inverse, q)
        a0 = tl.where(
            high < correction, high - correction + q, high - correction
        )
        low = a1 * b
        high = tl.umulhi(a1, b)
        correction = tl.umulhi(low * q_inverse, q)
        a1 = tl.where(
            high < correction, high - correction + q, high - correction
        )
        low = a2 * b
        high = tl.umulhi(a2, b)
        correction = tl.umulhi(low * q_inverse, q)
        a2 = tl.where(
            high < correction, high - correction + q, high - correction
        )
        low = a3 * b
        high = tl.umulhi(a3, b)
        correction = tl.umulhi(low * q_inverse, q)
        a3 = tl.where(
            high < correction, high - correction + q, high - correction
        )
    end_cycles = _clock()
    end_time = _globaltimer()
    tl.store(values + offsets, a0 ^ a1 ^ a2 ^ a3)
    first = tl.arange(0, BLOCK) == 0
    tl.store(
        cycles + tl.program_id(0) + tl.arange(0, BLOCK),
        end_cycles - start_cycles,  # pyright: ignore[reportOperatorIssue]
        mask=first,
    )
    tl.store(
        nanoseconds + tl.program_id(0) + tl.arange(0, BLOCK),
        end_time - start_time,  # pyright: ignore[reportOperatorIssue]
        mask=first,
    )


_CHAINS = 4
_INT32_MODULUS = 1073741789  # 2^30 - 35
_INT64_MODULUS = 2305843009213693951  # 2^61 - 1


def _launch(
    kernel: Any, grid: tuple[int, ...], *args: Any, **meta: Any
) -> None:
    kernel[grid](*args, **meta)


def _grid(n: int, block: int) -> tuple[int]:
    return (triton.cdiv(n, block),)


def device_bandwidth(
    capacity: int, l2: int, repeats: int = 10
) -> dict[str, float]:
    """Attainable read, write and copy bandwidth of device memory in bytes per second; copy counts bytes read plus bytes written."""
    size = min(max(8 * l2, 1 << 30), capacity // 8) // 4 * 4
    n = size // 4
    source = torch.ones(n, dtype=torch.int32, device="cuda")
    target = torch.empty_like(source)
    best = {"read": 0.0, "write": 0.0, "copy": 0.0}
    for block, warps in ((2048, 4), (4096, 8), (8192, 8)):
        partial = torch.empty(
            triton.cdiv(n, block), dtype=torch.int32, device="cuda"
        )
        grid = _grid(n, block)
        timed = {
            "read": _events(
                lambda: _launch(
                    _read,
                    grid,
                    source,
                    partial,
                    n,
                    BLOCK=block,
                    num_warps=warps,
                ),
                repeats,
            ),
            "write": _events(
                lambda: _launch(
                    _write, grid, target, n, 1, BLOCK=block, num_warps=warps
                ),
                repeats,
            ),
            "copy": _events(
                lambda: _launch(
                    _copy, grid, source, target, n, BLOCK=block, num_warps=warps
                ),
                repeats,
            ),
        }
        for kind, seconds in timed.items():
            moved = 2 * size if kind == "copy" else size
            best[kind] = max(best[kind], moved / seconds)
    return best


def l2_bandwidth(l2: int, repeats: int = 10) -> dict[str, float]:
    """Read and write bandwidth of the L2 cache in bytes per second, on a buffer of a quarter of its capacity."""
    block = 2048
    tiles = max(1, l2 // 4 // (4 * block))
    buffer = torch.ones(tiles * block, dtype=torch.int32, device="cuda")
    count = 8 * query(buffer.device.index)[0]["devices.gpu.multiprocessors"]
    passes = 64
    partial = torch.empty(count, dtype=torch.int32, device="cuda")
    moved = count * passes * block * 4
    read = _events(
        lambda: _launch(
            _read_repeated,
            (count,),
            buffer,
            partial,
            tiles,
            passes,
            BLOCK=block,
            num_warps=4,
        ),
        repeats,
    )
    write = _events(
        lambda: _launch(
            _write_repeated,
            (count,),
            buffer,
            tiles,
            passes,
            BLOCK=block,
            num_warps=4,
        ),
        repeats,
    )
    return {"read": moved / read, "write": moved / write}


def _fit_gather_rates(cases: list[dict[str, Any]]) -> dict[str, float]:
    """Fit positive request and sector rates under the complete hardware max model."""
    import numpy as np

    training = [row for row in cases if row["split"] == "fit"]
    requests, sectors, base, ordinary, overhead, actual = (
        np.array([row[key] for row in training])[:, None, None]
        for key in (
            "requests",
            "sector_bytes",
            "base_seconds",
            "ordinary_sector_seconds",
            "overhead_seconds",
            "seconds",
        )
    )
    weights = actual / actual.sum()
    limits = [
        (0.0, float((actual / work).max())) for work in (requests, sectors)
    ]
    best = (0.0, 0.0)
    for _ in range(3):
        grids = [np.linspace(low, high, 65) for low, high in limits]
        predicted = (
            np.maximum(
                base,
                ordinary
                + requests * grids[0][None, :, None]
                + sectors * grids[1][None, None, :],
            )
            + overhead
        )
        error = (weights * np.log(predicted / actual) ** 2).sum(axis=0)
        indices = np.unravel_index(int(error.argmin()), error.shape)
        best = (float(grids[0][indices[0]]), float(grids[1][indices[1]]))
        limits = [
            (float(grid[max(0, i - 1)]), float(grid[min(64, i + 1)]))
            for grid, i in zip(grids, indices)
        ]
    if min(best) <= 0:
        raise RuntimeError(
            "Gather samples do not identify both positive L2 rates"
        )
    return {"request_rate": 1 / best[0], "sector_rate": 1 / best[1]}


def l2_gather_rates(target: Target | str, repeats: int = 7) -> dict[str, Any]:
    """Fit L2 line-request and sector-byte rates with resident indexed gathers.

    Pure gathers cover two ring dimensions, row counts, batches and five Galois permutations, including rotation step 1 and conjugation. A third ring dimension and another permutation are held out; coefficient automorphisms are controls. The fit uses the complete CostModel max expression without implementation-family factors, using the second of two consecutive gathers.
    """
    import functools

    from fhelium.native.tables import galois_tables
    from fhelium.native.wrapper import ckks_ops
    from fhelium.utils.rotation import rotation_galois_element
    from ..cost import CostModel, describe_program
    from ..cost._calibrate import _kernel_seconds

    if isinstance(target, str):
        from . import Target

        target = Target.parse(target)
    model = CostModel(target, families={})
    l2 = target.memory("l2").capacity_bytes
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(0)

    def sample(
        log_n: int, batch: int, size: int, g: int, kind: str, split: str
    ) -> dict[str, Any]:
        n = 1 << log_n
        rows = max(1, size // (batch * n * 4))
        source = torch.randint(
            1,
            _INT32_MODULUS,
            (batch, rows, n),
            dtype=torch.int32,
            device=device,
            generator=generator,
        )
        output = torch.empty_like(source)
        _, indices, signs = galois_tables(n, g, device)
        if kind == "gather":
            call = functools.partial(
                ckks_ops.apply_ntt_galois_automorphism_out,
                source,
                indices,
                output,
            )
        else:
            modulus = torch.full(
                (rows,), 2 * _INT32_MODULUS, dtype=torch.int32, device=device
            )
            call = functools.partial(
                ckks_ops.apply_coefficient_galois_automorphism_out,
                source,
                indices,
                signs,
                modulus,
                output,
            )

        def pair() -> None:
            call()
            call()

        pair()
        description = describe_program(pair)
        seconds = _kernel_seconds(pair, description.names(), repeats)
        if seconds is None:
            raise RuntimeError("No kernel trace for L2 sector calibration")
        launch = next(
            i
            for i in reversed(range(len(description)))
            if description.kind[description.signature[i]] == 0
        )
        begin, end = description.stream_offsets[launch : launch + 2]
        terms = model.program(description).breakdown
        gather = description.stream_requests[begin:end] > 0
        base = max(
            terms["compute_seconds"][launch],
            terms["dram_seconds"][launch] + terms["l2_seconds"][launch],
            terms["dispatch_seconds"][launch]
            + terms["latency_seconds"][launch],
            terms["floor_seconds"][launch],
        )
        return {
            "kind": kind,
            "split": split,
            "log_n": log_n,
            "rows": rows,
            "batch": batch,
            "galois_element": g,
            "read_bytes": int(description.stream_read[begin:end].sum()),
            "requests": int(description.stream_requests[begin:end].sum()),
            "sector_bytes": int(
                description.stream_sectors[begin:end][gather].sum()
            ),
            "write_bytes": int(description.stream_write[begin:end].sum()),
            "base_seconds": float(base),
            "ordinary_sector_seconds": float(
                description.stream_sectors[begin:end][~gather].sum()
                / model.l2_read
            ),
            "overhead_seconds": float(terms["overhead_seconds"][launch]),
            "seconds": float(seconds[launch]),
        }

    cases = []
    for log_n in (14, 16):
        n = 1 << log_n
        for batch, size in ((1, l2 // 16), (2, 3 * l2 // 16)):
            for g in (
                5,
                25,
                pow(5, 7, 2 * n),
                rotation_galois_element(n, 1),
                2 * n - 1,
            ):
                cases.append(sample(log_n, batch, size, g, "gather", "fit"))
    rates = _fit_gather_rates(cases)
    for batch, size in ((1, 5 * l2 // 64), (3, 7 * l2 // 32)):
        for g in (125, rotation_galois_element(1 << 15, 1), (1 << 16) - 1):
            cases.append(sample(15, batch, size, g, "gather", "validation"))
            cases.append(sample(15, batch, size, g, "coefficient", "control"))
    for row in cases:
        row["predicted_seconds"] = (
            max(
                row["base_seconds"],
                row["ordinary_sector_seconds"]
                + row["requests"] / rates["request_rate"]
                + row["sector_bytes"] / rates["sector_rate"],
            )
            + row["overhead_seconds"]
        )
        row["error_percent"] = (
            row["predicted_seconds"] / row["seconds"] - 1
        ) * 100
    return {**rates, "cases": cases}


def l2_reuse(
    l2: int, dram_read: float, l2_read: float, repeats: int = 11
) -> dict[str, Any]:
    """Times of eight consecutive reads of ``S`` bytes that a producer kernel has just written, the fraction read from L2 at each size and the reuse capacity: the largest swept size from which at least 90% is read from L2."""
    block = 4096
    largest = 4 * l2
    buffer = torch.empty(largest // 4, dtype=torch.int32, device="cuda")
    partial = torch.empty(
        triton.cdiv(largest // 4, block), dtype=torch.int32, device="cuda"
    )

    sweeps = 8

    def consumer(size: int) -> float:
        n = size // 4
        grid = _grid(n, block)
        times = []
        for _ in range(repeats + 1):
            _hold()
            _launch(_write, grid, buffer, n, 1, BLOCK=block, num_warps=8)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(sweeps):
                _launch(
                    _read, grid, buffer, partial, n, BLOCK=block, num_warps=8
                )
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1e-3)
        return statistics.median(times[1:])

    fixed = consumer(4 * block)
    sizes = sorted(
        {
            int(l2 / 16 * 2 ** (k / 8)) // (4 * block) * (4 * block)
            for k in range(0, 49)
        }
    )
    points = []
    for size in sizes:
        seconds = consumer(size)
        from_dram, from_l2 = sweeps * size / dram_read, sweeps * size / l2_read
        hit = (from_dram + fixed - seconds) / (from_dram - from_l2)
        points.append(
            {
                "bytes": size,
                "seconds": seconds,
                "l2_fraction": min(1.0, max(0.0, hit)),
            }
        )
    capacity = max(
        (point["bytes"] for point in points if point["l2_fraction"] >= 0.9),
        default=0,
    )
    return {
        "fixed_seconds": fixed,
        "points": points,
        "reuse_capacity_bytes": capacity,
    }


_LINE = 32  # int32 elements per 128-byte line
_PAGE_LINES = (2 << 20) // 128


def load_latency(l2: int, steps: int = 1 << 16) -> dict[str, float]:
    """Seconds of one dependent load served by L2 and by device memory."""
    generator = torch.Generator().manual_seed(0)
    result = torch.empty(1, dtype=torch.int32, device="cuda")

    def chain(order: torch.Tensor, lines: int) -> torch.Tensor:
        # Line order[k] holds the index of line order[k + 1].
        values = torch.zeros(lines * _LINE, dtype=torch.int32)
        values[order * _LINE] = (torch.roll(order, -1) * _LINE).to(torch.int32)
        return values.cuda()

    def timed(buffer: torch.Tensor, start: int, count: int) -> float:
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        _hold()
        begin.record()
        _launch(_chase, (1,), buffer, result, start, count, num_warps=1)
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) * 1e-3 / count

    lines = l2 // 4 // 128
    order = torch.randperm(lines, generator=generator)
    cached = chain(order, lines)
    start = int(order[0]) * _LINE
    _launch(_chase, (1,), cached, result, start, lines, num_warps=1)
    l2_seconds = statistics.median(
        timed(cached, start, min(steps, lines)) for _ in range(5)
    )
    del cached

    pages = triton.cdiv(steps, _PAGE_LINES)
    order = torch.cat(
        [
            page * _PAGE_LINES
            + torch.randperm(_PAGE_LINES, generator=generator)
            for page in range(pages)
        ]
    )
    memory = chain(order, pages * _PAGE_LINES)
    scratch = torch.empty(2 * l2 // 4, dtype=torch.int32, device="cuda")
    start = int(order[0]) * _LINE
    device_seconds = []
    for _ in range(5):
        scratch.fill_(1)
        device_seconds.append(timed(memory, start, steps))
    return {"l2": l2_seconds, "device": statistics.median(device_seconds)}


def sustained_clock(seconds: float = 6.0) -> dict[str, Any]:
    """Read the device SM clock after a sustained CKKS key-switch load."""
    from fhelium.config import Preset
    from fhelium.eager import Engine
    from fhelium.native.runtime import sm_clock_hz

    index = torch.cuda.current_device()
    engine = Engine(
        Preset.slots32768_scale40_levels34,
        allow_automatic_key_generation=False,
    )
    secret = engine.create_secret_key(device="cuda")
    key = engine.create_rotation_key(
        1, secret, source_basis=engine.parameters.chain[-3], device="cuda"
    )
    message = torch.zeros(engine.num_slots, dtype=torch.float64, device="cuda")
    value = engine.encrypt_message(
        message,
        engine.create_public_key(secret),
        basis=engine.parameters.chain[-3],
    )
    value = type(value).stack_batch([value] * 8)
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        for _ in range(10):
            engine.rotate_with_key(value, key)
        torch.cuda.synchronize()
    return {"clock_hz": sm_clock_hz(index)}


def modmul_throughput(repeats: int = 5) -> dict[str, Any]:
    """Montgomery products per second over the device for 32- and 64-bit residues, and the sustained SM clock in Hz under that load."""
    count = query(torch.cuda.current_device())[0]["devices.gpu.multiprocessors"]
    block = 256
    programs = count * 16
    iterations = 4096
    result: dict[str, Any] = {}
    clocks = []
    for name, dtype, modulus in (
        ("int32", torch.uint32, _INT32_MODULUS),
        ("int64", torch.uint64, _INT64_MODULUS),
    ):
        width = 32 if name == "int32" else 64
        inverse = pow(modulus, -1, 1 << width)
        # Two's-complement bit patterns of the unsigned constants.
        signed = torch.int32 if width == 32 else torch.int64
        constants = torch.tensor(
            [
                modulus,
                inverse - (1 << width)
                if inverse >= 1 << (width - 1)
                else inverse,
            ],
            dtype=signed,
            device="cuda",
        ).view(dtype)
        values = (
            torch.arange(programs * block, device="cuda", dtype=torch.int64)
            % modulus
        ).to(dtype)
        cycles = torch.zeros(programs, dtype=torch.int64, device="cuda")
        nanoseconds = torch.zeros(programs, dtype=torch.int64, device="cuda")
        steps = iterations if name == "int32" else iterations // 4
        seconds = _events(
            lambda: _launch(
                _montgomery,
                (programs,),
                values,
                cycles,
                nanoseconds,
                constants,
                steps,
                BLOCK=block,
                num_warps=block // 32,
            ),
            repeats,
        )
        result[name] = programs * block * steps * _CHAINS / seconds
        clocks.append(
            float((cycles.double() / nanoseconds.double()).median()) * 1e9
        )
    result["clock_hz"] = clocks[0]
    return result


def launch_overhead(count: int = 1000, repeats: int = 5) -> dict[str, float]:
    """Device-side seconds between consecutive empty kernels launched on one stream (queued behind a sleeping kernel so that host submission does not limit them), seconds per empty kernel node of a replayed CUDA Graph, device-wide seconds per dispatched thread block of an empty kernel, and host submission seconds per Triton launch."""
    value = torch.zeros(1, device="cuda")
    _launch(_empty, (1,), value)
    clock = query(value.device.index)[0]["devices.gpu.max_clock_hz"]
    began = time.perf_counter()
    for _ in range(count):
        _launch(_empty, (1,), value)
    # The sleeping kernel outlasts the submission of the queued launches.
    sleep = 4 * (time.perf_counter() - began)
    launches, submits = [], []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(int(sleep * clock))
        start.record()
        began = time.perf_counter()
        for _ in range(count):
            _launch(_empty, (1,), value)
        submits.append((time.perf_counter() - began) / count)
        end.record()
        end.synchronize()
        launches.append(start.elapsed_time(end) * 1e-3 / count)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _launch(_empty, (1,), value)
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(count):
                _launch(_empty, (1,), value)
    node = _events(graph.replay, repeats) / count
    small, large = 1 << 16, 1 << 18
    dispatch = (
        _events(lambda: _launch(_empty, (large,), value), repeats)
        - _events(lambda: _launch(_empty, (small,), value), repeats)
    ) / (large - small)
    return {
        "launch_seconds": statistics.median(launches),
        "graph_node_seconds": node,
        "block_seconds": dispatch,
        "host_submit_seconds": statistics.median(submits),
    }


def calibrate(
    device: Any = None, *, log: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Run the calibration microbenchmarks on a CUDA device (the current one when None) and return calibrated ``values`` by Target path and raw ``measurements`` for the report."""
    from . import Target, _device_index

    target = Target.local(device)
    index = _device_index(device)
    say = log or (lambda message: None)
    measurements: dict[str, Any] = {}

    def measure(name: str, function: Callable[[], Any]) -> Any:
        say(name)
        measurements[name] = result = function()
        return result

    with torch.cuda.device(index):
        l2 = target.memory("l2").capacity_bytes
        capacity = target.memory("device").capacity_bytes
        dram = measure("device_memory", lambda: device_bandwidth(capacity, l2))
        cache = measure("l2_bandwidth", lambda: l2_bandwidth(l2))
        reuse = measure(
            "l2_reuse", lambda: l2_reuse(l2, dram["read"], cache["read"])
        )
        latency = measure("latency", lambda: load_latency(l2))
        modmul = measure("modmul", modmul_throughput)
        say("sustained clock")
        measurements["sustained_clock"] = sustained = sustained_clock()
        launch = measure("launch", launch_overhead)
    values: dict[str, Any] = {
        "memories.device.read_bandwidth": dram["read"],
        "memories.device.write_bandwidth": dram["write"],
        "memories.device.copy_bandwidth": dram["copy"],
        "memories.l2.read_bandwidth": cache["read"],
        "memories.l2.write_bandwidth": cache["write"],
        "memories.l2.reuse_capacity_bytes": reuse["reuse_capacity_bytes"],
        "memories.l2.latency_seconds": latency["l2"],
        "memories.device.latency_seconds": latency["device"],
        "devices.gpu.clock_hz": modmul["clock_hz"],
        "devices.gpu.sustained_clock_hz": sustained["clock_hz"]
        or modmul["clock_hz"],
        "devices.gpu.modmul_throughput.int32": modmul["int32"],
        "devices.gpu.modmul_throughput.int64": modmul["int64"],
        "devices.gpu.launch_seconds": launch["launch_seconds"],
        "devices.gpu.graph_node_seconds": launch["graph_node_seconds"],
        "devices.gpu.block_seconds": launch["block_seconds"],
    }
    with torch.cuda.device(index):
        gather = measure(
            "l2_gather", lambda: l2_gather_rates(target.replace(**values))
        )
    values.update(
        {
            "devices.gpu.l2_request_rate": gather["request_rate"],
            "devices.gpu.l2_sector_rate": gather["sector_rate"],
        }
    )
    return {
        "identity": dataclasses.asdict(target.identity),
        "key": target.key,
        "values": values,
        "measurements": measurements,
    }


def calibrate_platform(
    *,
    output: Any,
    devices: list[str] | None = None,
    all_routes: bool = False,
    rounds: int = 2,
    threads: int | None = None,
    report_path: Any = None,
    log: Callable[[str], None] | None = None,
    store: bool = False,
) -> Platform:
    """Calibrate hardware, implementation families and operation-price uncertainty.

    Every completed stage writes the platform and a separate report. Physical
    device selectors are PCI addresses or NVML indices. Unselected instances
    receive class parameters. Set CUDA_VISIBLE_DEVICES before CUDA initialization
    to confine contexts: Torch peer copies initialize events on all visible GPUs.
    """
    from pathlib import Path
    import os
    from fhelium.native.runtime import measure_cpu, query_machine
    from ..cost import (
        calibrate_collectives,
        calibrate_kernels,
        save_kernel_families,
    )
    from . import Platform, save_calibration, calibration_directory
    from ._platform import _component, _component_path, _differences, _leaves
    from ._calibrate_routes import (
        calibrate_routes,
        calibrate_shared,
        validate_routes,
    )

    say = log or (lambda _: None)
    started = time.perf_counter()
    destination = Path(output)
    report_file = (
        Path(report_path)
        if report_path is not None
        else destination.with_suffix(".report.json")
    )
    platform = Platform.local(calibrated=False)
    machine = query_machine()
    indices = {
        platform.node_for_pci(device["pci_bus_id"]): device["index"]
        for device in machine["devices"]
    }
    selected = (
        list(indices)
        if devices is None
        else [
            platform.node_for_pci(value) if ":" in value else f"gpu{int(value)}"
            for value in devices
        ]
    )
    # Resolve selection before any measurement; unavailable physical devices
    # cannot be measured by the current process's CUDA visibility.
    for node in selected:
        indices[node]
    report: dict[str, Any] = {
        "selected_devices": selected,
        "rounds": rounds,
        "stages": [],
        "devices": {},
        "cpu": {},
        "threads": {
            "intra_op": torch.get_num_threads(),
            "inter_op": torch.get_num_interop_threads(),
            "cpu_override": threads,
            "environment": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                )
            },
        },
    }

    def checkpoint(stage: str) -> None:
        report["stages"].append(stage)
        report["wall_seconds"] = time.perf_counter() - started
        destination.parent.mkdir(parents=True, exist_ok=True)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(platform.dumps(), indent=2) + "\n"
        destination.write_text(serialized)
        if store:
            cache = calibration_directory()
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "platform.json").write_text(serialized)
        report_file.write_text(json.dumps(report, indent=2) + "\n")
        say(f"saved {stage}")

    checkpoint("discovery")
    cpu_nodes = [
        name
        for name, node in platform.nodes.items()
        if node.get("compute", {}).get("class") == "cpu"
    ]
    for node in cpu_nodes:
        numa = platform.nodes[node]["identity"]["numa_node"]
        say(f"{node} capabilities")
        samples = [measure_cpu(numa, threads=threads) for _ in range(rounds)]
        best = {
            key: max(sample["all_cores"][key] for sample in samples)
            for key in samples[0]["all_cores"]
        }
        report["cpu"][node] = {
            "samples": samples,
            "spread_percent": {
                key: (
                    max(sample["all_cores"][key] for sample in samples)
                    / min(sample["all_cores"][key] for sample in samples)
                    - 1
                )
                * 100
                for key in best
                if key != "threads"
            },
        }
        capabilities = platform.nodes[node]["compute"]["capabilities"]
        capabilities["modmul"] = {
            width: best[f"modmul_{width}"] for width in ("int32", "int64")
        }
        platform.nodes[node]["compute"]["cpu"]["measured_threads"] = best[
            "threads"
        ]
        host = platform.nodes[f"host{numa}"]
        for kind in ("read", "write", "copy"):
            host[f"{kind}_bandwidth"] = best[f"{kind}_bandwidth"]
        for target in cpu_nodes:
            memory = platform.nodes[target]["identity"]["numa_node"]
            if memory == numa:
                measured = best
            else:
                say(f"{node} -> host{memory}")
                remote = [
                    measure_cpu(numa, threads=threads, memory_node=memory)
                    for _ in range(rounds)
                ]
                report["cpu"][node][f"host{memory}"] = remote
                measured = {
                    key: max(sample["all_cores"][key] for sample in remote)
                    for key in remote[0]["all_cores"]
                }
            route = platform.routes[f"{node}->host{memory}"]
            route["modes"] = {
                kind: {"rate": measured[f"{kind}_bandwidth"]}
                for kind in ("read", "write", "copy")
            }
            platform.sources.update(
                (path, "calibrated")
                for path in _leaves(route, f"routes.{node}->host{memory}")
            )
        platform.sources.update(
            (path, "calibrated")
            for path in _leaves(
                capabilities, f"nodes.{node}.compute.capabilities"
            )
        )
        platform.sources[f"nodes.{node}.compute.cpu.measured_threads"] = (
            "calibrated"
        )
        for kind in ("read", "write", "copy"):
            platform.sources[f"nodes.host{numa}.{kind}_bandwidth"] = (
                "calibrated"
            )
    groups: dict[str, list[str]] = {}
    for node in selected:
        groups.setdefault(platform.nodes[node]["component"], []).append(node)
    for component, members in groups.items():
        node = members[0]
        say(f"{node} device class {component}")
        records = [calibrate(indices[node], log=say) for _ in range(rounds)]
        values = {
            path: (min if path.endswith("seconds") else max)(
                record["values"][path] for record in records
            )
            for path in records[0]["values"]
        }
        report["devices"][node] = {
            "samples": records,
            "spread_percent": {
                path: (
                    max(record["values"][path] for record in records)
                    / min(record["values"][path] for record in records)
                    - 1
                )
                * 100
                if min(record["values"][path] for record in records)
                else None
                for path in values
            },
        }
        views = {
            name: platform.view(name).replace(values, source="calibrated")
            for name, entry in platform.nodes.items()
            if entry.get("component") == component
        }
        target = views[node]
        platform.components[component] = _component(target)
        for path in values:
            if not path.startswith("memories.device."):
                platform.sources[
                    f"components.{component}.{_component_path(path)}"
                ] = "calibrated"
        for name, view in views.items():
            entry = platform.nodes[name]
            entry["overrides"] = _differences(
                platform.components[component], _component(view)
            )
            platform.sources[f"nodes.{name}.component"] = (
                "calibrated" if name == node else "class"
            )
            for path, value in values.items():
                if path.startswith("memories.device."):
                    key = path.removeprefix("memories.device.")
                    platform.nodes[f"{name}.dram"][key] = value
                    platform.sources[f"nodes.{name}.dram.{key}"] = (
                        "calibrated" if name == node else "class"
                    )
        if store:
            save_calibration(target.key, {"values": values})
    checkpoint("devices")
    calibrate_routes(
        platform,
        selected,
        indices,
        report,
        rounds=rounds,
        all_routes=all_routes,
        log=say,
    )
    checkpoint("routes")
    fitted = calibrate_shared(
        platform, selected, indices, report, rounds=rounds, log=say
    )
    checkpoint("shared_capacities")
    for members in groups.values():
        node = members[0]
        say(f"{node} kernel families")
        kernel_report: dict[str, Any] = {}
        report.setdefault("kernel_samples", {})[node] = kernel_report
        families = calibrate_kernels(
            indices[node],
            platform=platform,
            devices=[indices[name] for name in selected],
            report=kernel_report,
            log=say,
        )
        if len(members) >= 2 and torch.distributed.is_nccl_available():
            collective_report: dict[str, Any] = {}
            kernel_report["collectives"] = collective_report
            families.update(
                calibrate_collectives(
                    platform,
                    [indices[name] for name in members],
                    report=collective_report,
                    log=say,
                )
            )
        report.setdefault("kernel_families", {})[node] = families
        from ..cost._tables import table_record

        target = platform.view(node)
        transports = kernel_report.get("collectives", {}).get("transports")
        platform.cost_tables[target.key] = table_record(
            target, families, transports=transports
        )
        if store:
            save_kernel_families(target, families, transports=transports)
    checkpoint("kernel_families")
    from ..cost._uncertainty import calibrate_operation_uncertainty

    for members in groups.values():
        node = members[0]
        target = platform.view(node)
        uncertainty_report: dict[str, Any] = {}
        report.setdefault("operation_uncertainty", {})[node] = (
            uncertainty_report
        )
        uncertainty = calibrate_operation_uncertainty(
            target, indices[node], report=uncertainty_report, log=say
        )
        platform.cost_tables[target.key]["operation_uncertainty"] = uncertainty
        if store:
            save_kernel_families(
                target,
                report["kernel_families"][node],
                uncertainty=uncertainty,
            )
    checkpoint("operation_uncertainty")
    validate_routes(platform, selected, indices, report, fitted)
    checkpoint("validation")
    return platform


__all__ = [
    "calibrate",
    "calibrate_platform",
    "device_bandwidth",
    "l2_bandwidth",
    "l2_gather_rates",
    "l2_reuse",
    "launch_overhead",
    "load_latency",
    "modmul_throughput",
    "sustained_clock",
]

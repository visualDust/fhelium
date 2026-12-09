"""Calibration of kernel-family efficiencies on a local device.

A kernel family is the kernel function without template arguments, together with its implementation variant (:func:`family`). The roofline terms of :class:`~fhelium.compile.cost.CostModel` assume full Montgomery throughput and full bandwidth; a family's ``compute`` and ``memory`` factors scale those terms to the time its kernels take on a Target. :func:`calibrate_kernels` measures the factors with eager operations and small compiled programs on synthetic ciphertexts over a sweep of ring dimensions, chain positions and batch sizes, and returns them for storage as the cost table of the Target and build (:func:`~fhelium.compile.cost.save_kernel_families`).
"""

from __future__ import annotations

import functools
import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import torch

from .._driver import compile as compile_function
from ..target import Platform, Target, _device_index
from ._model import INFLIGHT_BYTES, CostModel, family

_CONVERSIONS: tuple[Literal["exact"], Literal["normalized_crt"]] = (
    "exact",
    "normalized_crt",
)

# Factor grid of the fit: 10^-0.5 .. 10^1.5, and the latency floors.
_GRID = np.logspace(-0.5, 1.5, 41)
# Memory factors are at least 1: the bandwidths are calibrated peaks, and the
# described bytes already exclude L2 hits.
_MEMORY_GRID = _GRID[_GRID >= 1.0]
_FLOORS = np.concatenate(([0.0], np.logspace(-6.5, -4.5, 21)))
# Bytes in flight per thread: 1/4 .. 256 in half octaves.
_INFLIGHT = 2.0 ** np.arange(-2, 8.5, 0.5)
# Weight of the squared log factors in the fit, which keeps the factor of a
# term that no measurement constrains at 1, and of the squared log ratio of
# the bytes in flight to INFLIGHT_BYTES.
REGULARIZATION = 0.01
INFLIGHT_REGULARIZATION = 0.001


def _kernel_seconds(
    call: Callable[[], object], names: list[str], repeats: int = 5
) -> np.ndarray | None:
    """Median device seconds of each described launch of ``call`` (kernel names ``names``), aligned with the trace by kernel family; NaN for launches without a trace record."""
    import difflib

    from torch.autograd import DeviceType  # pyright: ignore[reportPrivateImportUsage]
    from torch.profiler import ProfilerActivity, profile

    call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(repeats):
            call()
        torch.cuda.synchronize()
    events = sorted(
        (e for e in prof.events() or () if e.device_type == DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    if not events or len(events) % repeats:
        return None
    per_call = len(events) // repeats
    seconds = np.array([e.time_range.elapsed_us() * 1e-6 for e in events])
    seconds = np.median(seconds.reshape(repeats, per_call), axis=0)
    traced = [family(e.name) for e in events[:per_call]]
    described = [family(name) for name in names]
    result = np.full(len(names), np.nan)
    matcher = difflib.SequenceMatcher(None, described, traced, autojunk=False)
    for block in matcher.get_matching_blocks():
        result[block.a : block.a + block.size] = seconds[
            block.b : block.b + block.size
        ]
    return result


def _cases(device: torch.device, log: Callable[[str], None]):
    """Calls of the sweep: (label, call, compiled functions)."""
    from fhelium import Preset
    from fhelium.eager import Engine

    sweep = (
        (
            Preset.slots16384_scale40_levels16,
            {0: (1, 2), 8: (1, 2), 14: (1, 2)},
        ),
        (
            Preset.slots32768_scale40_levels34,
            {
                0: (1,),
                1: (1,),
                2: (1, 2, 8),
                12: (1, 2, 8),
                22: (1, 2),
                31: (1, 2),
            },
        ),
    )
    # Batches of 8 at chain positions 2 and 12 exceed the L2 capacity of current GPUs,
    # so each family is also measured on data streamed from device memory.
    for preset, consumed_batches in sweep:
        engine = Engine(preset, allow_automatic_key_generation=False)
        top = len(engine.parameters.chain) - 1
        level_batches = {
            top - consumed: batches
            for consumed, batches in consumed_batches.items()
        }
        levels = tuple(level_batches)
        secret = engine.create_secret_key(device=device)
        public = engine.create_public_key(secret)
        slots = engine.num_slots
        generator = torch.Generator().manual_seed(0)
        message = (
            torch.rand(slots, generator=generator, dtype=torch.float64) * 2 - 1
        ).to(device)
        for level in levels:
            keys = [
                engine.create_rotation_key(
                    step,
                    secret,
                    source_basis=engine.parameters.chain[level],
                    device=device,
                )
                for step in (1, 2, 3, 5)
            ]
            compact = [key.compact() for key in keys]
            relinearization = engine.create_relinearization_key(
                secret,
                source_basis=engine.parameters.chain[level],
                device=device,
            )
            plaintexts = [
                engine.prepare_plaintext_for_multiplication(
                    engine.encode(
                        torch.roll(message, step),
                        basis=engine.parameters.chain[level],
                        device=device,
                    )
                )
                for step in range(8)
            ]
            for batch in level_batches[level]:
                x = engine.encrypt_message(
                    message, public, basis=engine.parameters.chain[level]
                )
                if batch > 1:
                    x = type(x).stack_batch([x] * batch)
                y = engine.coefficient_domain_to_ntt_domain(x)
                tag = f"{preset.name} l{level} b{batch}"
                e = engine
                yield (
                    f"{tag} ntt",
                    lambda e=e, x=x: e.coefficient_domain_to_ntt_domain(x),
                    (),
                )
                yield (
                    f"{tag} intt",
                    lambda e=e, y=y: e.ntt_domain_to_coefficient_domain(y),
                    (),
                )
                for conversion in _CONVERSIONS:
                    yield (
                        f"{tag} rotate {conversion}",
                        functools.partial(
                            e.rotate_with_key,
                            x,
                            keys[0],
                            basis_conversion=conversion,
                        ),
                        (),
                    )
                    yield (
                        f"{tag} rotate_many {conversion}",
                        functools.partial(
                            e.rotate_many_with_keys,
                            x,
                            keys,
                            basis_conversion=conversion,
                            output_domain="ntt",
                        ),
                        (),
                    )
                # Compact keys generate their uniform component in the
                # key-switching kernels.
                yield (
                    f"{tag} rotate compact",
                    functools.partial(e.rotate_with_key, x, compact[0]),
                    (),
                )
                yield (
                    f"{tag} rotate_many compact",
                    functools.partial(
                        e.rotate_many_with_keys,
                        x,
                        compact,
                        output_domain="ntt",
                    ),
                    (),
                )
                yield (
                    f"{tag} multiply relinearize",
                    lambda e=e, y=y, r=relinearization: e.relinearize(
                        e.multiply(y, y), r
                    ),
                    (),
                )
                yield (
                    f"{tag} multiply_plaintext",
                    lambda e=e, y=y: e.multiply_plaintext(y, plaintexts[0]),
                    (),
                )
                yield (
                    f"{tag} rescale",
                    lambda e=e, y=y: e.rescale(y),
                    (),
                )
                for terms in (4, 8):
                    yield (
                        f"{tag} sum_plaintext_products {terms}",
                        lambda e=e, y=y, t=terms: e.sum_plaintext_products(
                            [y] * t, plaintexts[:t]
                        ),
                        (),
                    )
                # Grouped sums: each term ciphertext is read by every group.
                if batch == 1 and top - level in (8, 12, 22):
                    for groups, terms in ((8, 16), (32, 16), (16, 64)):
                        stacked = type(y).stack_batch([y] * terms)
                        rows = [
                            [plaintexts[(g + t) % 8] for t in range(terms)]
                            for g in range(groups)
                        ]
                        yield (
                            f"{tag} sum_plaintext_product_groups {groups}x{terms}",
                            lambda e=e, c=stacked, r=rows: (
                                e.sum_plaintext_product_groups(c, r)
                            ),
                            (),
                        )
                if batch < 8 and (
                    top - level in (8, 12, 31)
                    or (
                        preset == Preset.slots32768_scale40_levels34
                        and top - level in (0, 1)
                    )
                ):
                    programs = {
                        "rotate-ntt-product-rescale": compile_function(
                            lambda v, e=e: e.rescale(
                                e.multiply_plaintext(
                                    e.coefficient_domain_to_ntt_domain(
                                        e.rotate_with_key(v, keys[0])
                                    ),
                                    plaintexts[0],
                                )
                            ),
                            cache=False,
                        ),
                        "multiply-relinearize-rescale": compile_function(
                            lambda v, e=e, r=relinearization: e.relinearize(
                                e.multiply(v, v), r, rescale=True
                            ),
                            cache=False,
                        ),
                    }
                    for name, program in programs.items():
                        argument = x if name.startswith("rotate") else y
                        yield (
                            f"{tag} compiled {name}",
                            lambda p=program, a=argument: p(a),
                            (program,),
                        )
        # Forward and inverse NTT of the other NTT backends.
        from fhelium.config.ntt import compatible_ntt_backends

        for backend in compatible_ntt_backends(engine.parameters.ring.logN):
            other = Engine(
                preset,
                ntt_backend=backend,
                allow_automatic_key_generation=False,
            )
            key = other.create_secret_key(device=device)
            encryption = other.create_public_key(key)
            for level in levels:
                x = other.encrypt_message(
                    message, encryption, basis=other.parameters.chain[level]
                )
                y = other.coefficient_domain_to_ntt_domain(x)
                tag = f"{preset.name} l{level} b1 {backend}"
                yield (
                    f"{tag} ntt",
                    lambda e=other, x=x: e.coefficient_domain_to_ntt_domain(x),
                    (),
                )
                yield (
                    f"{tag} intt",
                    lambda e=other, y=y: e.ntt_domain_to_coefficient_domain(y),
                    (),
                )
            del other
        del engine
        torch.cuda.empty_cache()
        log(f"swept {preset.name}")


def measure_kernels(
    device: Any = None,
    *,
    log: Callable[[str], None] | None = None,
    select: Callable[[str], bool] | None = None,
    report: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run the sweep on a CUDA device and return per case the description and measured seconds of each launch."""
    from . import _describe

    say = log or (lambda message: None)
    index = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    results = []
    with torch.cuda.device(index), torch.inference_mode():
        for label, call, compiled in _cases(index, say):
            if select is not None and not select(label):
                continue
            try:
                call()
                torch.cuda.synchronize()
                description = _describe.describe_program(call)
                seconds = _kernel_seconds(call, description.names())
            except Exception as error:  # noqa: BLE001  (a case that cannot run is skipped)
                say(
                    f"skipped {label}: {type(error).__name__}: {str(error)[:120]}"
                )
                if report is not None:
                    report.setdefault("failures", []).append(
                        {
                            "label": label,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                continue
            if seconds is None:
                say(f"skipped {label}: no trace")
                continue
            if report is not None:
                report.setdefault("cases", []).append(
                    {
                        "label": label,
                        "seconds": [float(value) for value in seconds],
                    }
                )
            results.append(
                {"label": label, "description": description, "seconds": seconds}
            )
            say(f"{label}: {len(description)} launches")
    return results


def fit_families(
    model: CostModel, cases: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, float]]:
    """Fit ``compute`` and ``memory`` factors, the bytes in flight per thread and a latency floor per kernel family that minimize the time-weighted squared log error of :math:`\\max(a t_c, b t_p, t_b + t_l m_0/m, f)` against the measured kernel seconds, for the peak-bandwidth term :math:`t_p`, the latency term :math:`t_l` at :data:`~fhelium.compile.cost._model.INFLIGHT_BYTES` :math:`m_0` and the block-dispatch term :math:`t_b` of :class:`CostModel`."""
    samples: dict[str, list[tuple[float, ...]]] = {}
    for case in cases:
        d = case["description"]
        estimate = model.program(d, families=False)
        compute = estimate.breakdown["compute_seconds"]
        peak = estimate.breakdown["peak_seconds"]
        latency = (
            estimate.breakdown["latency_seconds"]
            * estimate.breakdown["inflight_bytes"]
        )
        dispatch = estimate.breakdown["dispatch_seconds"]
        names = d.names()
        variants = [
            d.strings[v] if v >= 0 else "" for v in d.variant[d.signature]
        ]
        for i, measured in enumerate(case["seconds"]):
            if d.kind[d.signature[i]] != 0 or not measured > 0:
                continue
            samples.setdefault(family(names[i], variants[i]), []).append(
                (
                    float(compute[i]),
                    float(peak[i]),
                    float(latency[i]),
                    float(dispatch[i]),
                    float(measured),
                )
            )
    fitted = {}
    m0 = INFLIGHT_BYTES
    for name, rows in samples.items():
        values = np.array(rows)
        c, p, lat, b_t, t = (values[:, k, None, None] for k in range(5))
        weight = t / t.sum()
        # Memory term by (memory factor, bytes in flight).
        memory = _MEMORY_GRID[None, :, None] * p
        penalty = (
            REGULARIZATION * (np.log(_MEMORY_GRID)[:, None] ** 2)
            + INFLIGHT_REGULARIZATION * np.log(_INFLIGHT / m0)[None, :] ** 2
        )
        best = (math.inf, 1.0, 1.0, m0, 0.0)
        for floor in _FLOORS:
            fixed = np.maximum(
                memory, np.maximum(b_t + lat / _INFLIGHT[None, None, :], floor)
            )
            for a in _GRID:
                predicted = np.maximum(a * c, fixed)
                error = (
                    weight * np.log(np.maximum(predicted, 1e-12) / t) ** 2
                ).sum(axis=0) + (REGULARIZATION * np.log(a) ** 2 + penalty)
                j, k = np.unravel_index(int(error.argmin()), error.shape)
                if error[j, k] < best[0]:
                    best = (
                        float(error[j, k]),
                        float(a),
                        float(_MEMORY_GRID[j]),
                        float(_INFLIGHT[k]),
                        float(floor),
                    )
        error, a, b, inflight, floor = best
        predicted = np.maximum(
            np.maximum(a * c, b * p), np.maximum(b_t + lat / inflight, floor)
        )[:, 0, 0]
        ratios = predicted / t[:, 0, 0]
        error -= (
            REGULARIZATION * (math.log(a) ** 2 + math.log(b) ** 2)
            + INFLIGHT_REGULARIZATION * math.log(inflight / m0) ** 2
        )
        fitted[name] = {
            "compute": a,
            "memory": b,
            "inflight_bytes": inflight,
            "floor_seconds": floor,
            "launches": len(rows),
            "measured_seconds": float(t.sum()),
            "rms_log_error": math.sqrt(max(error, 0.0)),
            "median_ratio": float(statistics.median(ratios)),
        }
    return fitted


def calibrate_copies(
    platform: Platform | str,
    device: Any = None,
    *,
    log: Callable[[str], None] | None = None,
    devices: Sequence[int] | None = None,
) -> dict[str, dict[str, float]]:
    """Measure Torch copy implementation overhead above calibrated hardware routes.

    Each sample contains fifty consecutive 4 KiB ``copy_`` calls after a warm-up; five samples yield the median interval. Pinned and peer copies use CUDA events, and pageable copies use synchronized host wall time. The nonnegative difference from the hardware-route prediction becomes ``copy.<kind>[.pinned|.pageable].overhead_seconds`` in the family cost table.
    """
    from ...native.runtime import host_numa_node

    if isinstance(platform, str):
        platform = Platform.parse(platform)
    index = _device_index(device)
    nodes = platform.device_nodes()
    model = CostModel(platform, node=nodes[index], families={})
    say = log or (lambda message: None)
    result = {}
    with torch.cuda.device(index):
        gpu = torch.empty(4096, dtype=torch.uint8, device=f"cuda:{index}")
        cases = []
        for pinned in (True, False):
            host = torch.ones(4096, dtype=torch.uint8, pin_memory=pinned)
            suffix = "pinned" if pinned else "pageable"
            cases.extend(
                [
                    (f"copy.HtoD.{suffix}", host, gpu, not pinned),
                    (f"copy.DtoH.{suffix}", gpu, host, not pinned),
                ]
            )
        peer = next(
            (
                other
                for other in (devices if devices is not None else nodes)
                if other != index
                and "p2p"
                in platform.route(
                    f"{nodes[index]}.dram", f"{nodes[other]}.dram"
                )["modes"]
            ),
            None,
        )
        if peer is not None:
            other = torch.empty_like(gpu, device=f"cuda:{peer}")
            cases.append(("copy.PtoP", gpu, other, False))
        for name, source, target, wall in cases:
            say(name)
            host = (
                source
                if not source.is_cuda
                else target
                if not target.is_cuda
                else None
            )
            hardware = model._transfer_seconds(
                name.split(".")[1],
                source.get_device(),
                target.get_device(),
                host.is_pinned() if host is not None else None,
                4096,
                host_numa_node(host.data_ptr()) if host is not None else None,
                implementation=False,
            )
            target.copy_(source, non_blocking=True)
            torch.cuda.synchronize(index)
            samples = []
            for _ in range(5):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                began = time.perf_counter()
                if not wall:
                    start.record()
                for _ in range(50):
                    target.copy_(source, non_blocking=True)
                if wall:
                    torch.cuda.synchronize(index)
                    seconds = time.perf_counter() - began
                else:
                    end.record()
                    end.synchronize()
                    seconds = start.elapsed_time(end) * 1e-3
                samples.append(seconds / 50)
            measured = statistics.median(samples)
            result[name] = {
                "overhead_seconds": max(0.0, measured - hardware),
                "measured_seconds": measured,
                "hardware_seconds": hardware,
                "bytes": 4096.0,
                "copies_per_sample": 50.0,
                "samples": 5.0,
            }
    return result


def calibrate_kernels(
    device: Any = None,
    *,
    log: Callable[[str], None] | None = None,
    platform: Platform | str | None = None,
    devices: Sequence[int] | None = None,
    report: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Measure kernel-family factors on a local GPU, including copy implementation overhead when a calibrated ``platform`` is supplied."""

    if isinstance(platform, str):
        platform = Platform.parse(platform)
    cases = measure_kernels(device, log=log, report=report)
    model = (
        CostModel(
            platform,
            node=platform.device_nodes()[_device_index(device)],
            families={},
        )
        if platform is not None
        else CostModel(Target.local(device), families={})
    )
    factors = fit_families(model, cases)
    if platform is not None:
        factors.update(
            calibrate_copies(platform, device, devices=devices, log=log)
        )
    return factors


__all__ = [
    "calibrate_copies",
    "calibrate_kernels",
    "fit_families",
    "measure_kernels",
]

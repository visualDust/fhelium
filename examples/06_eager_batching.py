#!/usr/bin/env python3

"""Compare one homogeneous CKKS batch with a per-message loop.

The evaluator computes a packed ``y = A @ x`` with
``fhelium.algorithms.linear``, which evaluates the cyclic diagonals of ``A``
with a baby-step giant-step schedule. FHElium preserves every leading message
dimension as a homogeneous batch prefix; the application chooses whether to
submit that batch or to evaluate its members one at a time.

Example:
    python examples/06_eager_batching.py \
        --preset slots8192-scale40-levels7 --level 0 --batch-sizes 1,4,8
"""

from __future__ import annotations

import argparse
import gc
import statistics as stats
import time
from collections.abc import Callable
from typing import Any

import torch
from common import (
    add_engine_args,
    error_stats,
    format_bytes,
    make_engine,
    print_table,
    sync_if_cuda,
)

from fhelium import Ciphertext
from fhelium.algorithms import linear
from fhelium.values import EvaluationKeySet


def _parse_batch_sizes(text: str) -> list[int]:
    batch_sizes = [
        int(item.strip()) for item in text.split(',') if item.strip()
    ]
    if not batch_sizes or any(size <= 0 for size in batch_sizes):
        raise argparse.ArgumentTypeError(
            "batch sizes must be a comma-separated list of positive integers"
        )
    return batch_sizes


def matrix_and_vectors(
    size: int,
    batch_size: int,
    *,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    row = torch.arange(size, dtype=torch.float64, device=device).view(-1, 1)
    column = torch.arange(size, dtype=torch.float64, device=device).view(1, -1)
    matrix = 0.018 * torch.sin((row + 1) * (column + 2) * 0.17)
    matrix += 0.007 * torch.cos((row + column + 1) * 0.23)
    generator = torch.Generator(device=device).manual_seed(seed)
    vectors = (
        torch.randn(
            (batch_size, size),
            generator=generator,
            dtype=torch.float64,
            device=device,
        )
        * 0.025
    )
    return matrix, vectors


def periodic_slots(values: torch.Tensor, num_slots: int) -> torch.Tensor:
    return values.repeat(1, num_slots // values.size(-1))


def dense_transform(
    matrix: torch.Tensor, num_slots: int
) -> linear.LinearTransform:
    r"""Return ``matrix`` as cyclic diagonals over a periodically packed vector.

    Slot $i$ of rotation $k$ (``torch.roll`` with ``shifts=k``) holds
    $x_{(i-k) \bmod n}$, so $d_k[i]=A_{i \bmod n,\,(i-k) \bmod n}$ gives
    $\sum_k d_k\odot\operatorname{Rot}_k(x)=Ax$ in every period.
    """

    size = matrix.size(0)
    row = torch.arange(num_slots) % size
    return linear.LinearTransform(
        {
            step: matrix[row, torch.remainder(row - step, size)].cpu().numpy()
            for step in range(size)
        },
        num_slots,
        name="matrix",
    )


def _time_call(fn: Callable[[], Any], device: torch.device) -> float:
    sync_if_cuda(device)
    start = time.perf_counter()
    result = fn()
    sync_if_cuda(device)
    elapsed_ms = (time.perf_counter() - start) * 1e3
    del result
    return elapsed_ms


def alternating_benchmark(
    batched: Callable[[], Any],
    looped: Callable[[], Any],
    *,
    warmup: int,
    runs: int,
    device: torch.device,
) -> tuple[float, float]:
    """Return paired medians while alternating first-run order."""

    for _ in range(warmup):
        _time_call(batched, device)
        _time_call(looped, device)

    batched_times = []
    looped_times = []
    for run_index in range(runs):
        if run_index % 2 == 0:
            batched_times.append(_time_call(batched, device))
            looped_times.append(_time_call(looped, device))
        else:
            looped_times.append(_time_call(looped, device))
            batched_times.append(_time_call(batched, device))
    return stats.median(batched_times), stats.median(looped_times)


def peak_allocated_mib(
    fn: Callable[[], Any],
    *,
    device: torch.device,
) -> float | None:
    if device.type != "cuda":
        return None
    gc.collect()
    torch.cuda.empty_cache()
    sync_if_cuda(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    result = fn()
    sync_if_cuda(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    del result
    gc.collect()
    torch.cuda.empty_cache()
    return peak / (1 << 20)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_args(parser, default_preset="slots8192-scale40-levels7")
    parser.add_argument("--level", type=int)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument(
        "--batch-sizes",
        type=_parse_batch_sizes,
        default=[1, 4, 8],
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    engine = make_engine(args)
    if args.level is None:
        args.level = len(engine.parameters.chain) - 1
    device = torch.device(args.device)
    if device.type == "cuda":
        # The shared synchronization helper and allocator statistics follow
        # the process-current CUDA device.
        torch.cuda.set_device(device)
    if args.size <= 0 or engine.num_slots % args.size != 0:
        parser.error(
            f"--size must be positive and divide num_slots={engine.num_slots}"
        )
    if not 0 < args.level < len(engine.parameters.chain):
        parser.error(
            f"--level must be a positive level at most {len(engine.parameters.chain) - 1}, which "
            "leaves the rescale of the matrix product"
        )
    if args.warmup < 0 or args.runs <= 0:
        parser.error("--warmup must be non-negative and --runs positive")

    matrix, _ = matrix_and_vectors(args.size, 1, seed=700, device=device)
    transform = dense_transform(matrix, engine.num_slots)
    secret_key = engine.create_secret_key(device=device)
    public_key = engine.create_public_key(secret_key)
    keys = EvaluationKeySet(
        engine.create_rotation_key(step, secret_key)
        for step in linear.plan(transform).required_rotation_offsets(transform)
    )

    parameters = engine.parameters
    layout = parameters.key_layout(parameters.chain[args.level])
    active_q_rows = len(layout.source_ids)
    active_qp_rows = active_q_rows + len(layout.auxiliary_ids)
    qp_digit_bytes = active_qp_rows * parameters.ring.N * engine.dtype.itemsize
    print(
        "Homogeneous batching benchmark\n"
        f"  preset={args.preset}, level={args.level}, "
        f"device={args.device}\n"
        f"  active rows: Q={active_q_rows}, QP={active_qp_rows}\n"
        "  one extended QP digit per message: "
        f"{format_bytes(qp_digit_bytes)}"
    )

    rows = []
    for batch_size in args.batch_sizes:
        _, vectors = matrix_and_vectors(
            args.size,
            batch_size,
            seed=700 + batch_size,
            device=device,
        )
        source = engine.encrypt_message(
            periodic_slots(vectors, engine.num_slots),
            public_key,
            basis=engine.parameters.chain[args.level],
        )
        # unbind_batch returns views. Clone here so the loop represents
        # independently owned, ordinary unbatched request values.
        individual_sources = tuple(
            value.clone() for value in source.unbind_batch()
        )
        # One preparation encodes the diagonals and selects keys. Diagonal
        # encoding draws stochastic-rounding samples, so both paths share it
        # and their ciphertexts can be compared bit for bit.
        prepared = linear.prepare(
            engine, individual_sources[0], transform, keys=keys
        )

        def batched() -> Ciphertext:
            return linear.apply(engine, source, prepared=prepared)

        def looped() -> list[Ciphertext]:
            return [
                linear.apply(engine, value, prepared=prepared)
                for value in individual_sources
            ]

        batched_result = batched()
        stacked_loop = Ciphertext.stack_batch(looped())
        identical = torch.equal(batched_result.data, stacked_loop.data)
        actual = engine.decrypt_message(
            batched_result, secret_key, is_real=True
        ).cpu()[..., : args.size]
        error = error_stats(actual, (vectors @ matrix.T).cpu())
        del batched_result, stacked_loop, actual

        batched_ms, looped_ms = alternating_benchmark(
            batched,
            looped,
            warmup=args.warmup,
            runs=args.runs,
            device=device,
        )
        speedup = looped_ms / batched_ms
        faster_path = "batch" if speedup >= 1.0 else "loop"
        batch_peak = peak_allocated_mib(batched, device=device)
        loop_peak = peak_allocated_mib(looped, device=device)
        rows.append(
            [
                batch_size,
                format_bytes(qp_digit_bytes * batch_size),
                f"{batched_ms:.4f}",
                f"{looped_ms:.4f}",
                f"{speedup:.3f}x",
                faster_path,
                "n/a" if batch_peak is None else f"{batch_peak:.1f}",
                "n/a" if loop_peak is None else f"{loop_peak:.1f}",
                "yes" if identical else "no",
                f"{error['max_abs']:.3e}",
            ]
        )

    print_table(
        [
            "B",
            "B x QP digit",
            "batch ms",
            "loop ms",
            "loop/batch",
            "faster",
            "batch peak MiB",
            "loop peak MiB",
            "batch == loop",
            "max abs error",
        ],
        rows,
    )


if __name__ == "__main__":
    main()

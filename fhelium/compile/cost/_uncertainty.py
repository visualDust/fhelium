"""Calibration of relative operation-price errors from paired implementations.

The margin of a decision kind is the linearly interpolated 90th percentile of ``abs(predicted_B / predicted_A - measured_B / measured_A)``. Key-layout pairs use the default and the fastest predicted alternative admitted by the compiler's noise bound. Conversion pairs compare exact and normalized CRT on coefficient rotations and on NTT rotation/product sums.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from ..target import Target


def calibrate_operation_uncertainty(
    target: Target,
    device: int,
    *,
    report: dict[str, Any],
    log: Callable[[str], None] | None = None,
) -> dict[str, float]:
    """Measure up to seventeen A/B pairs and return margins by decision kind.

    Key layouts cover chain positions 0, 4, 16, 25 and 29 at batches 1 and 4; points with no admitted alternative are skipped. Coefficient conversion covers positions 28, 16 and 4 at batch 1. NTT conversion covers positions 28 and 16 at batches 1 and 8. Each program performs eight hoisted rotations. NTT programs multiply the results by eight prepared plaintexts, sum and rescale. Timings are CUDA Graph intervals after two calls, using three samples or ten when their relative range exceeds five percent. The report includes raw timings, numerical errors, peak memory and total stage wall time.
    """
    from fhelium import CkksParameters, Preset
    from fhelium import compile as fc
    from fhelium._mlir._mlir_libs import _fhelium_cost
    from fhelium.eager import Engine
    from . import CostModel, describe_program

    started = time.perf_counter()
    say = log or (lambda _: None)
    parameters = CkksParameters.parse(Preset.slots32768_scale40_levels29_boot13)
    engine = Engine(parameters, allow_automatic_key_generation=False)
    model = CostModel(target)
    gpu = torch.device("cuda", device)
    pairs: list[dict[str, Any]] = []
    report.update(
        configuration=parameters.dumps(),
        residue_dtype=str(engine.dtype),
        pairs=pairs,
        skipped=[],
    )

    with torch.cuda.device(device):
        torch.cuda.reset_peak_memory_stats(device)
        secret = engine.create_secret_key(device=gpu)
        public = engine.create_public_key(secret)
        generator = torch.Generator().manual_seed(0)
        message = (
            torch.rand(
                engine.num_slots, generator=generator, dtype=torch.float64
            )
            * 2
            - 1
        ).to(gpu)

        def sample(
            kind: str,
            level: int,
            batch: int,
            layout: tuple[str, list[int], list[list[int]]],
            conversion: Any,
            *,
            timed: bool,
        ) -> dict[str, Any]:
            name, prime_ids, digits = layout
            q_rows = sum(map(len, digits))
            keys = [
                engine.create_rotation_key(
                    step,
                    secret,
                    source_basis=parameters.chain[level],
                    digit_prime_ids=tuple(map(tuple, digits)),
                    p_prime_ids=tuple(prime_ids[q_rows:]),
                    device=gpu,
                )
                for step in range(1, 9)
            ]
            value = engine.encrypt_message(
                message, public, basis=parameters.chain[level]
            )
            if batch > 1:
                value = type(value).stack_batch([value] * batch)
            ntt = kind == "basis_conversion_ntt"
            plaintexts = (
                [
                    engine.prepare_plaintext_for_multiplication(
                        engine.encode(
                            torch.roll(message, step),
                            basis=parameters.chain[level],
                            device=gpu,
                        )
                    )
                    for step in range(8)
                ]
                if ntt
                else []
            )

            def operation(value):
                rotated = engine.rotate_many_with_keys(
                    value,
                    keys,
                    output_domain="ntt" if ntt else "coefficient",
                    basis_conversion=conversion,
                )
                if not ntt:
                    return rotated
                result = engine.multiply_plaintext(rotated[0], plaintexts[0])
                for rotated_value, plaintext in zip(
                    rotated[1:], plaintexts[1:]
                ):
                    result = engine.add(
                        result,
                        engine.multiply_plaintext(rotated_value, plaintext),
                    )
                return engine.rescale(result)

            # The A/B definitions fix their layouts and conversion implementations.
            pipeline = fc.Pipeline(
                tuple(
                    entry
                    for entry in fc.default_pipeline(
                        entry_basis=parameters.chain[level]
                    ).passes
                    if entry != "fhelium-select-key-layouts"
                )
            )
            program = fc.compile(
                operation,
                target=target,
                pipeline=pipeline,
                graph=True,
                cache=False,
            )
            try:
                description = describe_program(program, value, target=target)
                row: dict[str, Any] = {
                    "layout": name,
                    "prime_ids": prime_ids,
                    "digit_prime_ids": digits,
                    "conversion": conversion,
                    "predicted_seconds": float(
                        model.program(description).seconds
                    ),
                }
                if not timed:
                    return row
                program(value)
                result: Any = program(value)
                torch.cuda.synchronize(device)

                def intervals(count: int) -> list[float]:
                    values = []
                    for _ in range(count):
                        begin = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        begin.record()
                        program(value)
                        end.record()
                        end.synchronize()
                        values.append(begin.elapsed_time(end) * 1e-3)
                    return values

                times = intervals(3)
                if (max(times) - min(times)) / statistics.median(times) > 0.05:
                    times = intervals(10)
                if ntt:
                    expected = sum(
                        torch.roll(message, step + 1)
                        * torch.roll(message, step)
                        for step in range(8)
                    )
                    error = float(
                        (engine.decrypt_message(result, secret).real - expected)
                        .abs()
                        .max()
                    )
                else:
                    error = max(
                        float(
                            (
                                engine.decrypt_message(rotated, secret).real
                                - torch.roll(message, step)
                            )
                            .abs()
                            .max()
                        )
                        for step, rotated in enumerate(result, 1)
                    )
                row.update(
                    seconds=statistics.median(times),
                    samples_seconds=times,
                    max_abs_error=error,
                )
                return row
            finally:
                program.clear()

        points = (
            [
                ("key_layout", level, batch)
                for level in (0, 4, 16, 25, 29)
                for batch in (1, 4)
            ]
            + [
                ("basis_conversion_coefficient", level, 1)
                for level in (28, 16, 4)
            ]
            + [
                ("basis_conversion_ntt", level, batch)
                for level in (28, 16)
                for batch in (1, 8)
            ]
        )
        for kind, consumed, batch in points:
            level = len(parameters.chain) - 1 - consumed
            say(f"{kind} level={level} batch={batch}")
            base = parameters.key_layout(parameters.chain[level])
            default = (
                "default",
                list(base.source_ids + base.auxiliary_ids),
                [list(digit) for digit in base.digit_prime_ids],
            )
            candidates = []
            if kind == "key_layout":
                layouts = _fhelium_cost.key_layout_candidates(
                    parameters.primes,
                    parameters.ring.N,
                    parameters.ring.sigma,
                    len(parameters.spare_prime_ids),
                    parameters.chain[level],
                    parameters.chain[level - 1] if level > 0 else (),
                    default[1],
                    default[2],
                )
                if len(layouts) == 1:
                    report["skipped"].append(
                        {
                            "kind": kind,
                            "level": level,
                            "batch": batch,
                            "reason": "one admitted layout",
                        }
                    )
                    continue
                candidates = [
                    sample(kind, level, batch, layout, "exact", timed=False)
                    for layout in layouts[1:]
                ]
                choice = min(
                    candidates, key=lambda row: row["predicted_seconds"]
                )
                alternative = (
                    choice["layout"],
                    choice["prime_ids"],
                    choice["digit_prime_ids"],
                )
                conversion = "exact"
            else:
                alternative, conversion = default, "normalized_crt"
            a = sample(kind, level, batch, default, "exact", timed=True)
            b = sample(kind, level, batch, alternative, conversion, timed=True)
            pairs.append(
                {
                    "kind": kind,
                    "level": level,
                    "batch": batch,
                    "A": a,
                    "B": b,
                    "candidates": candidates,
                    "absolute_ratio_error": abs(
                        b["predicted_seconds"] / a["predicted_seconds"]
                        - b["seconds"] / a["seconds"]
                    ),
                }
            )
            torch.cuda.empty_cache()
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    margins = {
        kind: float(
            np.quantile(
                [
                    row["absolute_ratio_error"]
                    for row in pairs
                    if row["kind"] == kind
                ],
                0.9,
            )
        )
        for kind in dict.fromkeys(row["kind"] for row in pairs)
    }
    report.update(
        operation_uncertainty=margins,
        wall_seconds=time.perf_counter() - started,
    )
    return margins

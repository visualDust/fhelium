#!/usr/bin/env python3

"""Inspect the MLIR program of a compiled function and compose its pass pipeline.

``fc.capture`` records the Engine operations that a function applies to its Ciphertext arguments as an MLIR ``fhelium_ckks`` function. Each value type carries the value's basis, actual scale, polynomial domain, residue representation and component count, and evaluation keys appear as typed materials. A ``fc.Pipeline`` runs textual MLIR passes and Python-defined passes on the captured module in order. ``fc.compile`` accepts the same pipeline, then lowers the result to RNS/NTT operations, fuses them into generated kernels, links them against the Backend and schedules them. The example prints the captured program, the operation counts after each stage, and the error of the compiled call against Eager.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from common import print_table

from fhelium import CkksParameters, Preset, compile as fc
from fhelium.eager import Engine
from fhelium.values import Ciphertext


def operation_counts(function) -> Counter[str]:
    """Count the operations of one MLIR function by name."""

    return Counter(op.operation.name for op in function.entry_block.operations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--rotation", type=int, default=3)
    args = parser.parse_args()
    device = torch.device(args.device)

    parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)
    engine = Engine(parameters, rng_seed=13)
    secret_key = engine.create_secret_key(device=device)
    public_key = engine.create_public_key(secret_key, device=device)
    relinearization_key = engine.create_relinearization_key(
        secret_key, device=device
    )
    rotation_key = engine.create_rotation_key(
        args.rotation, secret_key, device=device
    )

    def rotated_square(x: Ciphertext) -> Ciphertext:
        """``(x + roll(x, rotation))^2``, rescaled to the next level."""

        mixed = engine.add(x, engine.rotate_with_key(x, rotation_key))
        ntt = engine.coefficient_domain_to_ntt_domain(mixed)
        return engine.relinearize(
            engine.multiply(ntt, ntt), relinearization_key, rescale=True
        )

    clear_x = torch.linspace(
        -0.5, 0.5, parameters.ring.num_slots, dtype=torch.float64
    )
    x = engine.encrypt_message(clear_x, public_key, device=device)

    # Capture records one call; the keys become typed materials of the function.
    captured = fc.capture(rotated_square, engine, (x,))
    print(captured.to_text())

    # The default CKKS pipeline followed by MLIR's canonicalizer.
    pipeline = fc.Pipeline(
        (*fc.default_pipeline().passes, "func.func(canonicalize)")
    )
    pipeline.run(captured)
    after_pipeline = operation_counts(captured.function)

    # cache=False with on_miss="compile" lowers and links on this call in this
    # process, so the lowered function is available even when an earlier run
    # stored this specialization in the persistent cache.
    compiled = fc.compile(
        rotated_square,
        engine=engine,
        pipeline=pipeline,
        cache=False,
        on_miss="compile",
    )
    result = compiled(x)
    (specialization,) = compiled.specializations
    assert specialization.compiled is not None
    linked = operation_counts(specialization.compiled.captured.function)

    rows = [
        ["after pipeline", sum(after_pipeline.values()), dict(after_pipeline)],
        ["lowered and fused", sum(linked.values()), dict(linked)],
    ]
    print_table(["stage", "operations", "by name"], rows)

    expected = engine.decrypt_message(rotated_square(x), secret_key)
    decoded = engine.decrypt_message(result, secret_key)
    reference = (clear_x + torch.roll(clear_x, args.rotation)) ** 2
    print()
    print_table(
        ["result", "value"],
        [
            ["level", engine.parameters.chain.level(result.prime_ids)],
            ["scale", f"{result.scale:.6e}"],
            [
                "max abs error",
                f"{float((decoded.cpu() - reference).abs().max()):.3e}",
            ],
            [
                "max difference to Eager",
                f"{float((decoded - expected).abs().max()):.3e}",
            ],
            [
                "stage seconds",
                {k: round(v, 4) for k, v in specialization.timings.items()},
            ],
        ],
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

"""Define a Python rewrite pass and run it inside a compile pipeline.

A pipeline entry may be a Python callable, called with the module operation and the pass handle, that rewrites the MLIR module in place through the ``fhelium._mlir`` bindings. The pass below rewrites ``negate(negate(z))`` to ``z`` and ``add(z, z)`` to ``multiply_integer_scalar(z, 2)``, which keeps level and scale and needs no plaintext. Result types follow from native type inference, so a rewrite creates operations only from operands and attributes. ``fc.compile`` runs the caller's pipeline before CKKS→RNS/NTT lowering and fusion. The example reports the rewrites, the operation counts before and after the pass, and bitwise equality of the compiled result with Eager.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from common import print_table

from fhelium import CkksParameters, Preset, compile as fc
from fhelium._mlir import ir
from fhelium._mlir.dialects import fhelium_ckks as ck
from fhelium.eager import Engine
from fhelium.values import Ciphertext


class SimplifyAdditions:
    """Rewrite double negations and self-additions of ciphertexts."""

    def __init__(self) -> None:
        self.rewrites: Counter[str] = Counter()

    def __call__(self, module: ir.Operation, pass_: object) -> None:
        def visit(op: ir.Operation) -> ir.WalkResult:
            name = op.name
            if name == "fhelium_ckks.negate":
                source = op.operands[0]
                if (
                    isinstance(source, ir.OpResult)
                    and source.owner.operation.name == "fhelium_ckks.negate"
                ):
                    op.results[0].replace_all_uses_with(
                        source.owner.operation.operands[0]
                    )
                    self.rewrites["negate(negate(z)) -> z"] += 1
            elif (
                name == "fhelium_ckks.add" and op.operands[0] == op.operands[1]
            ):
                with ir.InsertionPoint(op), op.location:
                    doubled = ck.MultiplyIntegerScalarOp(
                        op.operands[0], scalar=2
                    )
                op.results[0].replace_all_uses_with(doubled.result)
                self.rewrites["add(z, z) -> 2 z"] += 1
            return ir.WalkResult.ADVANCE

        module.walk(visit)


def operation_counts(function) -> Counter[str]:
    """Count the operations of one MLIR function by name."""

    return Counter(op.operation.name for op in function.entry_block.operations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    device = torch.device(args.device)

    parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)
    engine = Engine(parameters, rng_seed=14)
    secret_key = engine.create_secret_key(device=device)
    public_key = engine.create_public_key(secret_key, device=device)

    def triple(x: Ciphertext) -> Ciphertext:
        """``(-(-x)) + (-(-x)) + x``."""

        y = engine.negate(engine.negate(x))
        return engine.add(engine.add(y, y), x)

    clear_x = torch.linspace(
        -0.25, 0.25, parameters.ring.num_slots, dtype=torch.float64
    )
    x = engine.encrypt_message(clear_x, public_key, device=device)

    # Canonicalization after the rewrite erases the unused negations.
    simplify = SimplifyAdditions()
    pipeline = fc.Pipeline(
        (simplify, "func.func(canonicalize)", *fc.default_pipeline().passes)
    )

    captured = fc.capture(triple, engine, (x,))
    before = operation_counts(captured.function)
    pipeline.run(captured)
    after = operation_counts(captured.function)
    print_table(
        ["program", "operations", "by name"],
        [
            ["captured", sum(before.values()), dict(before)],
            ["after pipeline", sum(after.values()), dict(after)],
        ],
    )
    print()
    print_table(["rewrite", "count"], sorted(simplify.rewrites.items()))

    compiled = fc.compile(triple, engine=engine, pipeline=pipeline)
    result = compiled(x)
    expected = triple(x)
    decoded = engine.decrypt_message(result, secret_key)
    print()
    print_table(
        ["result", "value"],
        [
            [
                "equal residues to Eager",
                torch.equal(result.data, expected.data),
            ],
            [
                "max abs error",
                f"{float((decoded.cpu() - 3 * clear_x).abs().max()):.3e}",
            ],
        ],
    )


if __name__ == "__main__":
    main()

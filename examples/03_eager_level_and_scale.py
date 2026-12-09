#!/usr/bin/env python3

"""Inspect the modulus chain of a preset, then plan and track per-value CKKS scales.

The first table lists the prime ids, default scale, and rescale ratio of
selected chain bases. The second part allocates the scales of two plaintext
factors so that their product, after one rescale, reaches a target scale;
moves a second branch to the same basis with a modulus switch; and compares
the result with a power-of-two allocation followed by a bounded scale
reinterpretation.

Run:
    python examples/03_eager_level_and_scale.py --preset slots8192-scale40-levels7
"""

from __future__ import annotations

import argparse
import math

import torch
from common import (
    add_engine_args,
    error_stats,
    format_bytes,
    make_engine,
    print_table,
    sync_if_cuda,
)

import fhelium as fh
from fhelium.eager import Engine


def chain_rows(
    engine: Engine, levels: list[int], device: torch.device
) -> list[list[object]]:
    """Return one display row per selected basis of the engine's modulus chain."""

    chain = engine.parameters.chain
    rows = []
    for level in levels:
        basis = chain[level]
        if level > 0:
            dropped, restored = engine.parameters.basis_transition(
                basis, chain[level - 1]
            )
            ratio = f"{math.log2(engine.parameters.rescale_divisor(basis)):.2f}"
        else:
            dropped, restored, ratio = (), (), "-"
        ciphertext = engine.encrypt_message(
            [1, 2, 3, 4], basis=basis, device=device
        )
        rows.append(
            [
                level,
                len(basis),
                f"{math.log2(math.prod(engine.parameters.moduli_of(basis))):.1f}",
                f"{math.log2(chain.scales[level]):.2f}",
                f"{len(dropped)}/{len(restored)}",
                ratio,
                format_bytes(ciphertext.data.nbytes),
            ]
        )
    return rows


def multiply_twice_then_rescale(
    engine: Engine,
    source: fh.Ciphertext,
    first_message: torch.Tensor,
    second_message: torch.Tensor,
    *,
    first_scale: float,
    second_scale: float,
) -> tuple[fh.Ciphertext, fh.Ciphertext, fh.Ciphertext]:
    r"""Apply two plaintext products at the given scales, then one rescale.

    The actual-scale path is

    $$
    \Delta(c_1)=\Delta(c_0)\Delta(p_1),\qquad
    \Delta(c_2)=\Delta(c_1)\Delta(p_2),\qquad
    \Delta(c_3)=\frac{\Delta(c_2)}{\rho_i},
    \qquad \rho_i=\frac{\prod_{q\in D_i}q}{\prod_{q\in R_i}q}.
    $$

    Decoded slots satisfy $m_3\approx m_0m_1m_2$ up to CKKS approximation
    error. The two products keep the basis $B_i$; the rescale moves to $B_{i+1}$.

    Returns:
        Ciphertexts after the first product, second product, and rescale.
    """

    first = engine.prepare_plaintext_for_multiplication(
        engine.encode(first_message, basis=source.prime_ids, scale=first_scale)
    )
    second = engine.prepare_plaintext_for_multiplication(
        engine.encode(
            second_message, basis=source.prime_ids, scale=second_scale
        )
    )
    after_first = engine.multiply_plaintext(
        engine.coefficient_domain_to_ntt_domain(source), first
    )
    before_rescale = engine.multiply_plaintext(after_first, second)
    return (
        after_first,
        before_rescale,
        engine.rescale(engine.ntt_domain_to_coefficient_domain(before_rescale)),
    )


def scale_row(label: str, value: fh.Ciphertext) -> list[object]:
    """Return one display row for a ciphertext's Q prime count and recorded scale."""

    return [
        label,
        len(value.prime_ids),
        f"{value.scale:.17g}",
        f"{math.log2(value.scale):.9f}",
    ]


def error_row(
    label: str, engine: Engine, value: fh.Ciphertext, expected: torch.Tensor
) -> list[object]:
    """Decrypt one result and return its approximation error."""

    error = error_stats(
        engine.decrypt_message(value).cpu(), expected, engine.num_slots
    )
    return [label, f"{error['max_abs']:.3e}", f"{error['rms']:.3e}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_args(parser, default_preset="slots8192-scale40-levels7")
    parser.add_argument(
        "--levels",
        default=None,
        help="Comma-separated levels for the chain table. Default: first, middle, and last bases.",
    )
    parser.add_argument(
        "--reinterpret-bound",
        type=float,
        default=5e-2,
        help="Maximum symmetric relative scale change accepted by the reinterpretation.",
    )
    args = parser.parse_args()

    engine = make_engine(args)
    device = torch.device(args.device)
    parameters = engine.parameters

    # Part 1: the modulus chain. Each basis B_i is a set of prime ids; a
    # rescale from B_i drops D_i, restores R_i, and divides by rho_i.
    levels = (
        [int(item) for item in args.levels.split(",")]
        if args.levels
        else sorted(
            {
                0,
                1,
                (len(parameters.chain) - 1) // 2,
                (len(parameters.chain) - 1) - 1,
                (len(parameters.chain) - 1),
            }
        )
    )
    print(
        f"Preset {args.preset}: {len(parameters.chain) - 1} levels, "
        f"{len(parameters.chain.prime_ids)} chain and {len(parameters.spare_prime_ids)} spare primes, "
        f"pool bits {parameters.total_modulus_bits} of "
        f"{parameters.maximum_modulus_bits} security budget bits, "
        f"RNS dtype {str(engine.dtype).removeprefix('torch.')}."
    )
    print_table(
        [
            "level",
            "primes",
            "log2 B_i",
            "log2 scale",
            "|D|/|R|",
            "log2 rho_i",
            "CT size",
        ],
        chain_rows(engine, levels, device),
    )

    # Part 2: per-value scales.
    slots = engine.num_slots
    message = 0.01 * torch.sin(
        torch.arange(slots, dtype=torch.float64, device=device) * 0.013
    )
    first_message = torch.linspace(
        0.8, 1.2, slots, dtype=torch.float64, device=device
    )
    second_message = torch.linspace(
        1.1, 0.9, slots, dtype=torch.float64, device=device
    )
    expected_product = message * first_message * second_message

    source = engine.encrypt_message(message)
    rescale_ratio = engine.rescale_divisor(source.prime_ids)

    # Basis alignment is independent of scale alignment: the second branch
    # reaches the next chain basis by a modulus switch, and the planned
    # product targets the scale that switch produces.
    switched_source = engine.mod_switch(
        source, parameters.chain.next(source.prime_ids)
    )
    target_scale = switched_source.scale

    # The first factor receives a precision allocation; the second completes
    # the product that reaches the target after division by rho_0.
    first_scale = float(1 << (math.floor(math.log2(target_scale)) // 2))
    second_scale = (
        target_scale * float(rescale_ratio) / (source.scale * first_scale)
    )
    planned_first, planned_pre, planned = multiply_twice_then_rescale(
        engine,
        source,
        first_message,
        second_message,
        first_scale=first_scale,
        second_scale=second_scale,
    )
    predicted_scale = engine.rescale_output_scale(
        planned_pre.scale, planned_pre.prime_ids
    )
    planned_sum = engine.add(planned, switched_source)

    # The comparison allocation replaces rho_0 by the nearest power of two.
    # Rescale divides by the actual rho_0, so this result's scale differs
    # from the target and the branches cannot be added directly.
    nominal_ratio = 2.0 ** round(math.log2(rescale_ratio))
    approximate_second_scale = (
        target_scale * nominal_ratio / (source.scale * first_scale)
    )
    _, approximate_pre, approximate = multiply_twice_then_rescale(
        engine,
        source,
        first_message,
        second_message,
        first_scale=first_scale,
        second_scale=approximate_second_scale,
    )

    # Reinterpretation records the target scale and keeps the residues; the
    # bound limits the accepted change of the decoded message.
    reinterpreted = engine.reinterpret_at_scale(
        approximate, target_scale, max_relative_change=args.reinterpret_bound
    )
    reinterpreted_sum = engine.add(reinterpreted, switched_source)
    sync_if_cuda(device)

    print(f"\nfirst rescale ratio log2: {math.log2(rescale_ratio):.6f}")
    print(f"target scale on the next basis: {target_scale:.17g}")
    print(f"predicted scale after rescale: {predicted_scale:.17g}")
    print(f"plaintext scales: p1={first_scale:.17g}, p2={second_scale:.17g}")
    print("\nScale states")
    print_table(
        ["value", "Q primes", "scale", "log2(scale)"],
        [
            scale_row("source", source),
            scale_row("planned after product 1", planned_first),
            scale_row("planned before rescale", planned_pre),
            scale_row("planned after rescale", planned),
            scale_row("mod-switched source", switched_source),
            scale_row("power-of-two before rescale", approximate_pre),
            scale_row("power-of-two after rescale", approximate),
            scale_row("reinterpreted", reinterpreted),
        ],
    )
    print(
        "\nRelative scale difference of the power-of-two result: "
        f"{approximate.scale / target_scale - 1.0:.9e}"
    )

    # Reinterpretation multiplies the decoded product by old_scale/new_scale.
    reinterpret_ratio = approximate.scale / reinterpreted.scale
    print("\nDecoded error")
    print_table(
        ["result", "max abs error", "rms error"],
        [
            error_row("planned product", engine, planned, expected_product),
            error_row(
                "power-of-two product", engine, approximate, expected_product
            ),
            error_row(
                "planned product + mod-switched source",
                engine,
                planned_sum,
                expected_product + message,
            ),
            error_row(
                "reinterpreted product + source",
                engine,
                reinterpreted_sum,
                expected_product * reinterpret_ratio + message,
            ),
        ],
    )


if __name__ == "__main__":
    main()

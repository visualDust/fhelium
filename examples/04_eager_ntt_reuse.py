#!/usr/bin/env python3

"""Reuse NTT representations and defer relinearization across products."""

from __future__ import annotations

import argparse
from typing import cast

import torch
from common import (
    add_engine_args,
    error_stats,
    make_engine,
    print_table,
    small_complex_vector,
)

import fhelium as fh
from fhelium.eager import Engine


def _state(ct: fh.Ciphertext) -> str:
    return (
        f"components={ct.component_count},polynomial_domain={ct.polynomial_domain},"
        f"residue_representation={ct.residue_representation},scale={ct.scale:.3e}"
    )


def late_relinearization(
    engine: Engine, pair_count: int, device: torch.device
) -> tuple[fh.Ciphertext, torch.Tensor]:
    accumulator: fh.Ciphertext | None = None
    reference: torch.Tensor | None = None
    for index in range(pair_count):
        multiplicand = small_complex_vector(
            engine.num_slots, seed=100 + index, scale=0.005, device=device
        )
        multiplier = small_complex_vector(
            engine.num_slots, seed=200 + index, scale=0.005, device=device
        )
        multiplicand_ntt = cast(
            fh.Ciphertext,
            engine.coefficient_domain_to_ntt_domain(
                engine.encrypt_message(multiplicand)
            ),
        )
        multiplier_ntt = cast(
            fh.Ciphertext,
            engine.coefficient_domain_to_ntt_domain(
                engine.encrypt_message(multiplier)
            ),
        )
        product = engine.multiply(multiplicand_ntt, multiplier_ntt)
        accumulator = (
            product if accumulator is None else engine.add(accumulator, product)
        )
        reference = (
            multiplicand * multiplier
            if reference is None
            else reference + multiplicand * multiplier
        )

    if accumulator is None or reference is None:
        raise ValueError("pair_count must be positive")
    output = engine.rescale(engine.relinearize(accumulator))
    return output, reference


def ntt_reuse(
    engine: Engine, device: torch.device
) -> tuple[fh.Ciphertext, torch.Tensor]:
    fixed_values = small_complex_vector(
        engine.num_slots, seed=300, scale=0.005, device=device
    )
    fixed = cast(
        fh.Ciphertext,
        engine.coefficient_domain_to_ntt_domain(
            engine.encrypt_message(fixed_values)
        ),
    )
    accumulator = None
    reference = torch.zeros_like(fixed_values)
    for index in range(3):
        source_values = small_complex_vector(
            engine.num_slots, seed=301 + index, scale=0.005, device=device
        )
        source = engine.coefficient_domain_to_ntt_domain(
            engine.encrypt_message(source_values)
        )
        # The same transformed fixed operand participates in every product.
        product = engine.multiply(source, fixed)
        accumulator = (
            product if accumulator is None else engine.add(accumulator, product)
        )
        reference += source_values * fixed_values
    assert accumulator is not None
    output = engine.rescale(engine.relinearize(accumulator))
    return output, reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_args(parser)
    parser.add_argument("--pair-count", type=int, default=3)
    args = parser.parse_args()
    engine = make_engine(args)

    device = torch.device(args.device)
    late, late_reference = late_relinearization(engine, args.pair_count, device)
    reuse, reuse_reference = ntt_reuse(engine, device)
    rows = []
    for name, value, reference in [
        ("late relinearization", late, late_reference),
        ("NTT operand reuse", reuse, reuse_reference),
    ]:
        error = error_stats(
            engine.decrypt_message(value).cpu(),
            reference,
            engine.num_slots,
        )
        rows.append(
            [
                name,
                engine.parameters.chain.level(value.prime_ids),
                _state(value),
                f"{error['max_abs']:.3e}",
            ]
        )
    print_table(["demo", "level", "state", "max abs error"], rows)


if __name__ == "__main__":
    main()

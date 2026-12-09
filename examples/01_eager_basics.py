#!/usr/bin/env python3

"""Encrypted slot arithmetic with Ciphertext operators and with Engine operations."""

from __future__ import annotations

import argparse

import torch
from common import (
    add_engine_args,
    error_stats,
    make_engine,
    print_table,
    small_complex_vector,
)

from fhelium.testing import compare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_args(parser)
    args = parser.parse_args()
    device = torch.device(args.device)
    engine = make_engine(args)
    slots = engine.num_slots
    x = small_complex_vector(slots, seed=1, device=device)
    y = small_complex_vector(slots, seed=2, device=device)
    w = small_complex_vector(slots, seed=3, device=device)

    # One function evaluates on Tensors and on Ciphertexts.
    def model(a, b):
        return ((a * b + w) * 0.5).roll(1) - a.sum()

    print(compare(model, x, y, engine=engine))

    # The same kind of program with each CKKS step written out.
    ct_x = engine.encrypt_message(x)
    ct_y = engine.encrypt_message(y)
    product = engine.relinearize(
        engine.multiply(
            engine.coefficient_domain_to_ntt_domain(ct_x),
            engine.coefficient_domain_to_ntt_domain(ct_y),
        ),
        rescale=True,
    )
    rotated = engine.rotate_with_key(
        product, engine.rotation_key(1, device=device)
    )

    rows = []
    for name, ct, reference in (
        ("multiply, relinearize, rescale", product, x * y),
        ("rotate(+1)", rotated, torch.roll(x * y, 1)),
    ):
        error = error_stats(engine.decrypt_message(ct), reference)
        rows.append(
            [
                name,
                engine.parameters.chain.level(ct.prime_ids),
                f"{ct.scale:.6e}",
                f"{error['max_abs']:.3e}",
            ]
        )
    print_table(["operation", "level", "scale", "max abs error"], rows)


if __name__ == "__main__":
    main()

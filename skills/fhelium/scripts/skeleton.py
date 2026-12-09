#!/usr/bin/env python3

"""Verify a two-level CKKS calculation in Eager and compiled execution.

Compute ``((x + roll(x, 1)) * w) ** 2`` with a periodic public weight,
compare both paths with a Tensor reference, and report their error and cost.
"""

from __future__ import annotations

import argparse
import time

import torch

import fhelium as fh
from fhelium import compile as fc
from fhelium.eager import Engine


def reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return ((x + torch.roll(x, 1)) * w) ** 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="slots8192-scale40-levels7")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    engine = Engine(
        fh.CkksParameters.parse(fh.Preset(args.preset)),
        allow_automatic_key_generation=False,
    )
    secret_key = engine.create_secret_key(device=device)
    public_key = engine.create_public_key(secret_key, device=device)
    rotation_key = engine.create_rotation_key(1, secret_key, device=device)
    relinearization_key = engine.create_relinearization_key(
        secret_key, device=device
    )

    slots = engine.num_slots
    x_clear = torch.linspace(-0.5, 0.5, slots, dtype=torch.float64)
    w_period = torch.linspace(0.1, 0.9, 16, dtype=torch.float64)
    x = engine.encrypt_message(x_clear, public_key, device=device)
    weights = engine.prepare_compressed_plaintext(
        w_period, basis=x.prime_ids, device=device
    )

    def layer(
        value: fh.Ciphertext, plain: fh.CompressedPlaintext
    ) -> fh.Ciphertext:
        # Level L -> L-2: one rescale for the weight product and one for the square.
        rotated = engine.add(value, engine.rotate_with_key(value, rotation_key))
        product = engine.multiply_plaintext(
            engine.coefficient_domain_to_ntt_domain(rotated), plain
        )
        hidden = engine.rescale(
            engine.ntt_domain_to_coefficient_domain(product)
        )
        ntt = engine.coefficient_domain_to_ntt_domain(hidden)
        return engine.relinearize(
            engine.multiply(ntt, ntt), relinearization_key, rescale=True
        )

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    expected = reference(x_clear, w_period.repeat(slots // w_period.numel()))
    eager = layer(x, weights)
    compiled = fc.compile(layer, on_miss="compile")

    synchronize()
    start = time.perf_counter()
    first = compiled(x, weights)
    synchronize()
    first_ms = 1e3 * (time.perf_counter() - start)
    del first
    for _ in range(5):
        result = compiled(x, weights)
        del result
    runs = 10
    synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        result = compiled(x, weights)
        del result
    synchronize()
    steady_ms = 1e3 * (time.perf_counter() - start) / runs
    result = compiled(x, weights)

    print(f"preset {args.preset}, device {device}, slots {slots}")
    print(
        f"level {engine.levels_remaining(x)} -> {engine.levels_remaining(result)}, "
        f"scale {result.scale:.6e}"
    )
    for name, value in (("eager", eager), ("compiled", result)):
        decoded = engine.decrypt_message(value, secret_key, is_real=True).cpu()
        error = (decoded - expected).abs()
        torch.testing.assert_close(decoded, expected, atol=1e-5, rtol=1e-5)
        print(
            f"{name:9s} max abs error {error.max().item():.3e}, "
            f"mean {error.mean().item():.3e}"
        )
    print(
        f"compiled first call {first_ms:.1f} ms, steady mean {steady_ms:.3f} ms"
    )
    if device.type == "cuda":
        print(
            f"peak allocated {torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB, "
            f"peak reserved {torch.cuda.max_memory_reserved(device) / 2**20:.1f} MiB"
        )
    compiled.clear()


if __name__ == "__main__":
    main()

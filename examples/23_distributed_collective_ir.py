#!/usr/bin/env python3

"""Compile a rank-local partial sum that ends in a ciphertext all-reduce.

Every rank adds the rotations of one shared ciphertext by its own subset of steps ``r, r + W, r + 2W, ...`` (rank ``r`` of world size ``W``), then calls ``dist.all_reduce_ciphertext``. Inside ``fc.compile``, the all-reduce is captured as ``fhelium_dist.all_reduce_add_ciphertext`` on the process group, so the compiled program contains the rank-local arithmetic and the collective as one schedule. The collective sums component residues modulo the active Q primes; every rank holds the sum of all rotations, ``\\sum_{s<S} \\mathrm{roll}(x, s)``. Rank 0 holds the secret key and broadcasts the input and each rotation key to the rank that uses it. The example prints rank 0's captured program and the decrypted error of the compiled result against the clear sum and against Eager.

Run it in one process or with one process per GPU::

    python examples/23_distributed_collective_ir.py
    torchrun --standalone --nproc-per-node=2 examples/23_distributed_collective_ir.py
"""

from __future__ import annotations

import argparse

import torch
from common import print_table

from fhelium import CkksParameters, Preset, compile as fc
from fhelium import distributed as dist
from fhelium.eager import Engine
from fhelium.values import Ciphertext


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=4)
    args = parser.parse_args()

    dist.init()
    try:
        device = dist.local_device()
        rank, world_size = dist.get_rank(), dist.get_world_size()
        if world_size > args.size:
            raise ValueError(
                f"world_size={world_size} exceeds size={args.size}"
            )
        parameters = CkksParameters.parse(Preset.slots8192_scale40_levels7)
        engine = Engine(parameters, rng_seed=23)
        # Rank 0 holds the secret key; it creates every rotation key and
        # broadcasts each one, which only the rank owning that step keeps.
        secret_key = (
            engine.create_secret_key(device=device) if rank == 0 else None
        )
        steps = range(rank, args.size, world_size)
        keys = {}
        for step in range(1, args.size):
            key = dist.broadcast_key(
                engine.create_rotation_key(step, secret_key, device=device)
                if secret_key is not None
                else None,
                src=0,
            )
            if step in steps:
                keys[step] = key

        clear_x = torch.linspace(
            -0.5, 0.5, parameters.ring.num_slots, dtype=torch.float64
        )
        encrypted = (
            engine.encrypt_message(
                clear_x,
                engine.create_public_key(secret_key, device=device),
                device=device,
            )
            if secret_key is not None
            else None
        )
        x = dist.broadcast_ciphertext(encrypted, src=0)

        def partial_sum(x: Ciphertext) -> Ciphertext:
            """Sum this rank's rotations of ``x`` and all-reduce across ranks."""

            # The all-reduce updates ``total`` in place, so step 0 adds a copy.
            terms = [
                engine.rotate_with_key(x, keys[step]) if step else x.clone()
                for step in steps
            ]
            total = terms[0]
            for term in terms[1:]:
                total = engine.add(total, term)
            dist.all_reduce_ciphertext(total, engine=engine)
            return total

        if rank == 0:
            print(fc.capture(partial_sum, engine, (x,)).to_text())

        compiled = fc.compile(partial_sum, engine=engine)
        result = compiled(x)
        expected = partial_sum(x)

        if secret_key is not None:
            decoded = engine.decrypt_message(result, secret_key).cpu()
            reference = sum(
                torch.roll(clear_x, step) for step in range(args.size)
            )
            error = float((decoded - reference).abs().max())
            difference = float(
                (decoded - engine.decrypt_message(expected, secret_key).cpu())
                .abs()
                .max()
            )
            print_table(
                ["result", "value"],
                [
                    ["world size", world_size],
                    ["rotations", args.size],
                    ["max abs error", f"{error:.3e}"],
                    ["max difference to Eager", f"{difference:.3e}"],
                ],
            )
    finally:
        dist.shutdown()


if __name__ == "__main__":
    main()

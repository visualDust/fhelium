#!/usr/bin/env python3
"""Limb-parallel arithmetic on one logical ciphertext.

Run on one process or one process per GPU:

    python examples/22_distributed_rns_shards.py

    torchrun --standalone --nproc-per-node=2 \
        examples/22_distributed_rns_shards.py

The program evaluates ``(a + b)^2`` in two limb-local stages:

1. scatter full-chain limb fragments, add locally, and reconstruct ``a + b``;
2. rank 0 prepares NTT form and scatters its limbs; ranks multiply locally;
   rank 0 reconstructs, relinearizes, and rescales the full result.

Use this pattern when one large ciphertext is structurally partitioned across
its RNS limb axis. The application chooses every limb range. Operations that
need the complete basis remain gather points, and no relinearization
key is sent to worker ranks.
"""

from __future__ import annotations

import argparse

import torch

from common import parse_preset

import fhelium as fh
from fhelium.eager import Engine
import fhelium.distributed as dist


def _limb_ranges(limb_count: int) -> list[tuple[int, int]]:
    if dist.get_world_size() > limb_count:
        raise ValueError(
            f"world_size={dist.get_world_size()} exceeds limbs={limb_count}"
        )
    return [
        (
            rank * limb_count // dist.get_world_size(),
            (rank + 1) * limb_count // dist.get_world_size(),
        )
        for rank in range(dist.get_world_size())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        type=parse_preset,
        default=fh.Preset.slots32768_scale40_levels34,
    )
    args = parser.parse_args()
    dist.init()
    try:
        device = dist.local_device()
        engine = Engine(
            args.preset,
            allow_automatic_key_generation=False,
        )

        message_a = torch.linspace(
            -0.008, 0.011, 32, dtype=torch.float64, device=device
        )
        message_b = torch.linspace(
            0.006, -0.004, 32, dtype=torch.float64, device=device
        )
        addition_ranges = _limb_ranges(len(engine.parameters.chain[-1]))

        if dist.get_rank() == 0:
            secret_key = engine.create_secret_key(device=device)
            public_key = engine.create_public_key(secret_key)
            relinearization_key = engine.create_relinearization_key(secret_key)
            ciphertext_a = engine.encrypt_message(message_a, public_key)
            ciphertext_b = engine.encrypt_message(message_b, public_key)
        else:
            secret_key = None
            relinearization_key = None
            ciphertext_a = None
            ciphertext_b = None

        # Stage 1: add is independent for every modulus, so every rank can apply
        # the ordinary operation to its selected contiguous prime interval.
        local_a = dist.scatter_ciphertext_limbs(
            ciphertext_a,
            limb_ranges=addition_ranges if dist.get_rank() == 0 else None,
            src=0,
        )
        local_b = dist.scatter_ciphertext_limbs(
            ciphertext_b,
            limb_ranges=addition_ranges if dist.get_rank() == 0 else None,
            src=0,
        )
        local_sum = engine.add(local_a, local_b)
        full_sum = dist.gather_ciphertext_limbs(local_sum, dst=0)

        # This schedule gathers and prepares NTT form on rank 0. NTT is also
        # row-local, so another schedule could keep these shards distributed.
        multiplication_ranges = _limb_ranges(len(engine.parameters.chain[-1]))
        if dist.get_rank() == 0:
            assert full_sum is not None
            prepared_sum = engine.coefficient_domain_to_ntt_domain(full_sum)
        else:
            prepared_sum = None

        local_operand = dist.scatter_ciphertext_limbs(
            prepared_sum,
            limb_ranges=multiplication_ranges if dist.get_rank() == 0 else None,
            src=0,
        )

        # Matching-state ciphertext multiplication is also limb-local. It returns three components;
        # relinearization runs after reconstruction of the complete limb set.
        local_triplet = engine.multiply(local_operand, local_operand)
        full_triplet = dist.gather_ciphertext_limbs(local_triplet, dst=0)

        add_start, add_stop = addition_ranges[dist.get_rank()]
        mul_start, mul_stop = multiplication_ranges[dist.get_rank()]
        print(
            f"rank={dist.get_rank()} add_limbs=[{add_start},{add_stop}) "
            f"multiply_limbs=[{mul_start},{mul_stop})"
        )

        if dist.get_rank() == 0:
            assert secret_key is not None
            assert relinearization_key is not None
            assert full_triplet is not None
            result = engine.rescale(
                engine.relinearize(full_triplet, relinearization_key)
            )
            decoded = engine.decrypt_message(
                result,
                secret_key=secret_key,
                is_real=True,
            ).cpu()[: message_a.numel()]
            expected = (message_a + message_b).square().cpu()
            max_error = float(torch.max(torch.abs(decoded - expected)))
            torch.testing.assert_close(decoded, expected, atol=3e-6, rtol=0)
            print(
                "limb_parallel_pipeline_ok "
                f"world_size={dist.get_world_size()} "
                f"max_abs_error={max_error:.3e}"
            )

    finally:
        dist.shutdown()


if __name__ == "__main__":
    main()

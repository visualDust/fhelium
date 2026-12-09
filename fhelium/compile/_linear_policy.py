"""Analytical BSGS plans priced by operation prices under a device-memory bound."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, cast

from torch.utils._python_dispatch import _disable_current_modes

from fhelium.values import RotationKey
from ._requirement import Requirement
from fhelium.algorithms.linear._execution import _slot_period


class LinearPolicy:
    """Choose giant-group batches for an automatic BSGS plan.

    A candidate's time sums the estimated seconds of its hoisted rotations, each as lowered and executed alone (:func:`fhelium.compile.mlir._provider.rotation_cost`), and the bandwidth or modular-multiplication bound of its grouped weighted sums over the actual diagonal partition. Its peak counts the union of baby and giant keys, live ciphertexts, encoded diagonals, grouped product outputs and the largest rotation workspace. The policy uses the default baby step and arithmetic. The term-chunk setting of a Triton kernel does not enter the memory choice.
    """

    def __init__(self, engine, like, target, requirement):
        from .cost import CostModel

        self.engine, self.like = engine, like
        self.target, self.requirement = target, requirement or Requirement()
        self.model = CostModel(target) if target is not None else None
        self.selections: list[dict[str, Any]] = []

    def select(self, stages, default, *, engine=None, like=None):
        from .mlir._provider import rotation_cost

        if (
            self.model is None
            or self.requirement.get("numerics", "bounded") == "bitwise"
        ):
            return default
        engine = self.engine if engine is None else engine
        like = self.like if like is None else like
        parameters = engine.parameters
        level = parameters.chain.level(like.prime_ids)
        batch_shape = tuple(like.batch_shape)
        batch = math.prod(batch_shape)
        word = engine.dtype.itemsize
        row = parameters.ring.N * word * batch
        memory = cast(int | float | None, self.requirement.get("device_memory"))
        capacity = self.target.get("memories.device.capacity_bytes")
        budget = (
            capacity * 9 // 10
            if memory is None
            else memory
            if isinstance(memory, int)
            else int(capacity * float(memory))
        )
        model = self.model
        candidates = []
        # Public coefficient arrays are already available to plan(); no
        # ciphertext data is read to enumerate these partitions.
        with (
            _disable_current_modes(),
            engine.capture_hook(lambda *_: NotImplemented),
        ):
            base = replace(default, rotation_schedule="group_major")
            largest = max(len(base._partition(stage)) for stage in stages)
            sizes = sorted(
                {
                    1,
                    largest,
                    default.group_batch_size,
                    *(
                        max(1, math.ceil(largest / divisor))
                        for divisor in (2, 4, 8, 16)
                    ),
                }
            )
            for groups in sizes:
                plan = replace(base, group_batch_size=min(groups, largest))
                seconds, workspace, keys, live = 0.0, 0, {}, []
                for stage_index, stage in enumerate(stages):
                    d = level - stage_index
                    q = parameters.chain[d]
                    key = engine.declare_key(
                        RotationKey, rotation_step=1, source_basis=q
                    )
                    key_bytes = key.data.numel() * word
                    partition = plan._partition(stage)
                    used = sorted(
                        {b for terms in partition.values() for b, _, _ in terms}
                    )
                    rotations = [b for b in used if b]
                    giants = [g for g in partition if g]
                    for step in plan.required_rotation_offsets(stage):
                        keys[(step, d, key.prime_ids, key.digit_prime_ids)] = (
                            key_bytes
                        )
                    for count, domain, uses in (
                        (len(rotations), "ntt", 1),
                        (1, "coefficient", len(giants)),
                    ):
                        if not count or not uses:
                            continue
                        found = rotation_cost(
                            engine,
                            like.device,
                            self.target,
                            basis=q,
                            key=key,
                            batch_shape=batch_shape,
                            output_domain=domain,
                            count=count,
                        )
                        if found is None:
                            return default
                        seconds += found[0] * uses
                        workspace = max(workspace, found[1])
                    ct = 2 * len(q) * row
                    # Periodic encoding stores twice the smallest slot
                    # period, capped at the full ring dimension.
                    plaintext = (
                        sum(
                            min(parameters.ring.N, 2 * _slot_period(diagonal))
                            for diagonal in stage.normalized_diagonals().values()
                        )
                        * len(q)
                        * word
                    )
                    group_count = len(partition)
                    for start in range(0, group_count, plan.group_batch_size):
                        block = list(sorted(partition.items()))[
                            start : start + plan.group_batch_size
                        ]
                        terms = len(
                            {b for _, terms in block for b, _, _ in terms}
                        )
                        g = len(block)
                        reads = (
                            terms * ct
                            + g * terms * len(q) * parameters.ring.N * word
                        )
                        writes = g * ct
                        seconds += (
                            max(
                                (reads + writes)
                                / min(model.dram_read, model.dram_write),
                                2
                                * g
                                * terms
                                * batch
                                * len(q)
                                * parameters.ring.N
                                / (
                                    model.modmul64
                                    if word == 8
                                    else model.modmul32
                                ),
                            )
                            + model.graph_node_seconds
                        )
                    # Capture gives aggregate rotation_sum every giant
                    # product at once. Independent giants rescale while
                    # consuming one product block. Baby results remain live.
                    products = (
                        group_count
                        if plan.giant_step_reduction == "aggregate"
                        else 2 * min(plan.group_batch_size, group_count)
                    )
                    live.append(plaintext + (len(used) + products + 2) * ct)
                peak = sum(keys.values()) + max(live, default=0) + workspace
                candidates.append((plan, seconds, peak))
        feasible = [item for item in candidates if item[2] <= budget]
        if not feasible:
            minimum = min(item[2] for item in candidates)
            raise ValueError(
                f"automatic linear plan needs at least {minimum} estimated device bytes; requirement allows {budget}"
            )
        plan, seconds, peak = min(feasible, key=lambda item: (item[1], item[2]))
        self.selections.append(
            dict(
                baby_step=plan.baby_step,
                group_batch_size=plan.group_batch_size,
                estimated_seconds=seconds,
                estimated_peak_bytes=peak,
                device_memory=budget,
            )
        )
        return plan

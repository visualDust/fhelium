"""Describe the rescale fused into a hybrid key-switch ModDown."""

from __future__ import annotations
from fhelium.config import CkksParameters


def joint_rescale_facts(
    parameters: CkksParameters, q_prime_ids: tuple[int, ...]
) -> dict[str, object]:
    """Describe the rescale from the chain basis ``q_prime_ids`` to the next chain basis, fused into a key-switch ModDown."""

    target = parameters.chain.next(q_prime_ids)
    drop_ids, _ = parameters.basis_transition(q_prime_ids, target)
    return {
        "rescale": True,
        "joint_drop_prime_ids": drop_ids,
        "joint_target_prime_ids": target,
        "joint_drop_count": len(drop_ids),
        "joint_drop_is_prefix": drop_ids == q_prime_ids[: len(drop_ids)],
    }

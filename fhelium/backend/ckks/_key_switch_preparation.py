"""Invocation fields of complete native CKKS key-switch implementations."""

from __future__ import annotations

from collections.abc import Mapping


def key_switch_runtime_attributes(
    facts: Mapping[str, object],
) -> dict[str, object]:
    """Select the native invocation fields from prepared mathematical facts.

    Catalog row identities and stored key layouts describe numerical operands;
    execution consumes their Tensor data with counts and physical digit spans.
    """
    attributes = {
        name: facts[name]
        for name in (
            "q_count",
            "p_count",
            "key_row_start",
            "key_p_row_start",
            "digits",
        )
    }
    if facts.get("key_q_rows"):
        attributes["key_q_rows"] = facts["key_q_rows"]
    attributes.update(
        (name, facts[name])
        for name in (
            "ntt_backend",
            "galois_generator",
            "basis_conversion",
            "joint_drop_count",
            "joint_drop_is_prefix",
            "joint_drop_prime_ids",
            "joint_target_prime_ids",
        )
        if name in facts
    )
    return attributes

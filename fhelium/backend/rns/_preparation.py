"""Describe hybrid RNS tables and native ModDown operand requirements."""

from __future__ import annotations
from typing import cast
from fhelium.config import CkksConfig
from .layout import RnsLayout
from .crt import CRT_OPERANDS
from .tables import (
    MODDOWN_RESCALE_TABLE_NAMES,
    MODDOWN_RESTORE_TABLE_NAMES,
    centered_moddown_rescale_names,
)


def joint_rescale_facts(
    config: CkksConfig, depth: int, q_prime_ids: tuple[int, ...]
) -> dict[str, object]:
    """Describe the rescale from ``depth`` fused into a key-switch ModDown."""

    drop_ids, _ = config.basis_transition(depth, depth + 1)
    return {
        "rescale": True,
        "joint_drop_prime_ids": drop_ids,
        "joint_target_prime_ids": config.q_prime_ids(depth + 1),
        "joint_drop_count": len(drop_ids),
        "joint_drop_is_prefix": drop_ids == q_prime_ids[: len(drop_ids)],
    }


def hybrid_decomposition_facts(
    config: CkksConfig, depth: int
) -> dict[str, object]:
    """Describe the default mathematical hybrid decomposition at one depth."""
    layout = RnsLayout.from_config(config)
    q_ids = layout.prime_ids(depth)
    if q_ids != tuple(range(q_ids[0], q_ids[0] + len(q_ids))):
        raise ValueError(
            f"depth {depth} is not served by the default key layout; "
            "supply a key whose rows cover its Q basis"
        )
    return {
        "digits": tuple(
            (
                s.component_row_ids[0],
                s.component_row_ids[-1] + 1,
                s.key_digit_index,
            )
            for s in layout.digit_specs(depth)
        ),
        "q_count": layout.row_count(depth),
        "p_count": config.num_p_primes,
        "q_prime_ids": layout.prime_ids(depth),
        "p_prime_ids": tuple(
            range(config.num_q_primes, config.total_num_primes)
        ),
        "qp_prime_ids": layout.prime_ids(depth, include_p=True),
        "key_row_start": q_ids[0],
        "key_p_row_start": config.num_q_primes,
        "key_q_rows": (),
    }


def rns_names(
    digits,
    *,
    moddown_rounding: str = "nearest",
    basis_conversion: str = "exact",
    rescale: bool = False,
    restored: bool = False,
    rescale_rounding: str = "nearest",
) -> tuple[str, ...]:
    """List RNS-only preparation tables, independently of an NTT schedule."""
    if basis_conversion not in {"exact", "crt", "normalized_crt"}:
        raise ValueError(
            "basis_conversion must be exact, crt, or normalized_crt"
        )
    names = ["q_parameters", "qp_parameters"]
    names.extend(
        MODDOWN_RESCALE_TABLE_NAMES
        if rescale
        else ("moddown_inverses", "p_inverse")
    )
    if rescale and restored:
        names.extend(MODDOWN_RESTORE_TABLE_NAMES)
    if not rescale and moddown_rounding == "nearest":
        names.append("moddown_half")
    if basis_conversion == "normalized_crt":
        names.extend(
            centered_moddown_rescale_names(rescale_rounding)
            if rescale
            else (f"moddown_crt_{name}" for name in CRT_OPERANDS)
        )
    for i, (start, stop, _) in enumerate(digits):
        if basis_conversion != "exact":
            names.extend(f"digit{i}_crt_{name}" for name in CRT_OPERANDS)
            continue
        if stop - start > 1:
            names.extend(
                (
                    f"digit{i}_normalizers",
                    f"digit{i}_propagation",
                    *(f"digit{i}_reduction{part}" for part in range(4)),
                )
            )
        names.append(f"digit{i}_extension")
    return tuple(names)


def table_description(
    config: CkksConfig, depth: int | None, name: str, facts: dict[str, object]
) -> dict[str, object]:
    """Describe one table by its own mathematical or NTT-layout requirements."""
    q_ids = cast(tuple[int, ...], facts["q_prime_ids"])
    p_ids = cast(tuple[int, ...], facts["p_prime_ids"])
    drop_ids = cast(tuple[int, ...], facts.get("joint_drop_prime_ids", ()))
    target = cast(
        tuple[int, ...],
        facts.get(
            "joint_target_prime_ids",
            tuple(i for i in q_ids if i not in drop_ids),
        ),
    )
    ids = {
        "q": q_ids,
        "p": p_ids,
        "qp": (*q_ids, *p_ids),
        "joint_remaining": target,
        "joint_dropped": (*drop_ids, *p_ids),
        "joint_ordered": (*target, *drop_ids, *p_ids),
        "joint_product": (*q_ids, *p_ids),
    }
    if name.endswith("_parameters") and name.removesuffix("_parameters") in ids:
        return {
            "kind": "rns_parameters",
            "prime_ids": list(ids[name.removesuffix("_parameters")]),
        }
    parts = name.rsplit("_", 2)
    if (
        len(parts) == 3
        and parts[0] in ids
        and parts[1] in {"forward", "inverse"}
    ):
        index = int(parts[2])
        if index == 0:
            return {"kind": "rns_parameters", "prime_ids": list(ids[parts[0]])}
        return {
            "kind": "ntt_table",
            "prime_ids": list(ids[parts[0]]),
            "direction": parts[1],
            "index": index,
            "ntt_backend": facts["ntt_backend"],
        }
    if (
        name in MODDOWN_RESCALE_TABLE_NAMES
        or name in MODDOWN_RESTORE_TABLE_NAMES
        or name.startswith("joint_crt_")
    ):
        return {
            "kind": "joint_quotient_table",
            "name": name,
            "q_prime_ids": list(q_ids),
            "p_prime_ids": list(p_ids),
            "drop_prime_ids": list(drop_ids),
            "target_prime_ids": list(target),
            "moddown_rounding": facts.get("moddown_rounding", "nearest"),
            "rescale_rounding": facts.get("rescale_rounding", "nearest"),
            "basis_conversion": facts.get("basis_conversion", "exact"),
        }
    return {
        "kind": "key_switch_table",
        "moddown_rounding": facts.get("moddown_rounding", "nearest"),
        "basis_conversion": facts.get("basis_conversion", "exact"),
        "rescale": facts.get("rescale", False),
        "rescale_rounding": facts.get("rescale_rounding", "nearest"),
        "output_domain": facts.get("output_domain", "coefficient"),
        "depth": depth,
        "name": name,
        **{
            name: facts[name]
            for name in (
                "key_prime_ids",
                "digit_prime_ids",
                "q_prime_ids",
                "p_prime_ids",
            )
            if name in facts
        },
        "digits": [
            list(span)
            for span in cast(
                tuple[tuple[int, ...], ...], facts.get("digits", ())
            )
        ],
    }

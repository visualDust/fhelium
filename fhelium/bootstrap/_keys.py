"""Derive Bootstrap key consumers and add missing primitive evaluation keys."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

from fhelium.utils.rotation import decompose_signed_power_of_two_rotation
from fhelium.values import (
    EvaluationKeyLayout,
    EvaluationKeyRequirements,
    EvaluationKeySet,
    RotationKey,
    SecretKey,
)

from fhelium.algorithms.linear._evaluators import BsgsPlan, DirectPlan

if TYPE_CHECKING:
    from ._plan import _Bound as FullSlotBootstrap


# Generation level, actual stored prime rows, and actual stored digit supports.
_Layout = tuple[int, tuple[int, ...], tuple[tuple[int, ...], ...]]
_Addition = tuple[int, _Layout]
_Consumer = tuple[int | None, tuple[int, ...], str, tuple[int, ...]]


def _offsets(steps: Iterable[int], ring_dimension: int) -> tuple[int, ...]:
    normalized = {
        RotationKey.normalize_step(step, ring_dimension=ring_dimension)
        for step in steps
    }
    return tuple(sorted(normalized - {0}))


def _stage_rotation_uses(
    evaluator: Any, transform: Any, input_level: int
) -> tuple[tuple[int | None, tuple[int, ...], str], ...]:
    """Describe the level, logical offsets and sharing of each rotation consumer.

    Hoisted babies share decomposition only when their selected direct keys have one stored layout. Aggregate giants require a common layout for their final key switches; composed prefixes remain independent. Unknown custom consumers retain full-basis coverage and one common layout for every primitive.
    """
    ring_dimension = 2 * transform.slots
    if type(evaluator) is DirectPlan:
        return (
            (
                input_level,
                _offsets(
                    evaluator.required_rotation_offsets(transform),
                    ring_dimension,
                ),
                "independent",
            ),
        )
    if type(evaluator) is BsgsPlan:
        groups = evaluator._partition(transform)
        babies = _offsets(
            (baby for terms in groups.values() for baby, _, _ in terms),
            ring_dimension,
        )
        giants = _offsets(groups, ring_dimension)
        uses = (
            (
                input_level,
                babies,
                "hoisted" if evaluator.hoist_baby_rotations else "independent",
            ),
        )
        if giants:
            aggregate = evaluator.giant_step_reduction == "aggregate"
            uses += (
                (
                    input_level if aggregate else input_level - 1,
                    giants,
                    "aggregate" if aggregate else "independent",
                ),
            )
        return uses
    return (
        (
            None,
            _offsets(
                evaluator.required_rotation_offsets(transform), ring_dimension
            ),
            "unknown",
        ),
    )


def _select_rotation_paths(
    engine,
    inventory: EvaluationKeySet,
    level: int | None,
    offsets: Iterable[int],
    kind: str,
    device: torch.device,
    direct_steps: Iterable[int] = (),
) -> dict[int, tuple[RotationKey, ...]] | None:
    """Select ordinary primitive key references for each nonzero logical step.

    Independent paths may change stored layout between primitive rotations. Hoisting prefers one common direct group and otherwise uses independent paths. Aggregate final keys share a stored layout while prefixes may differ. Unknown consumers use full Q coverage and one layout for the complete paths. Steps in ``direct_steps`` cannot be satisfied by composition.
    """
    requested = _offsets(offsets, engine.parameters.ring.N)
    if not requested:
        return {}
    forced = set(_offsets(direct_steps, engine.parameters.ring.N))
    geometry = _geometry(engine, None if kind == "unknown" else level, device)
    from fhelium.eager._engine import _DECLARING_KEYS

    if (
        inventory is engine.keys
        and _DECLARING_KEYS.get() is not None
        and kind in {"aggregate", "unknown"}
        and inventory.select_rotations(requested, **geometry) is None
    ):
        with engine._declaring_keys(default_layout=True):
            return {
                step: (
                    engine._evaluation_key(
                        RotationKey, step, geometry["q_prime_ids"], device
                    ),
                )
                for step in requested
            }
    if inventory is engine.keys and engine.allow_automatic_key_generation:
        # Aggregate finals need a common stored layout. Provision that group
        # when the existing inventory cannot supply one; independent paths
        # continue to reuse any covering key.
        if (
            kind in {"aggregate", "unknown"}
            and inventory.select_rotations(requested, **geometry) is None
        ):
            layout = engine.parameters.key_layout(
                engine.parameters.chain[
                    -1 if level is None or kind == "unknown" else level
                ]
            )
            prime_ids = (*layout.source_ids, *layout.auxiliary_ids)
            missing = tuple(
                EvaluationKeyLayout(
                    "rotation",
                    layout.source_ids,
                    prime_ids,
                    layout.digit_prime_ids,
                    step,
                )
                for step in requested
                if inventory.select_rotations(
                    (step,),
                    **geometry,
                    key_prime_ids=prime_ids,
                    digit_prime_ids=layout.digit_prime_ids,
                )
                is None
            )
            generated = engine.create_keys(
                EvaluationKeyRequirements(layouts=missing), device=device
            )
            for key in generated:
                engine._remember(engine._generated, key)
            inventory.update(generated)
        # The Engine's own set adds direct keys as Eager rotations would.
        for step in requested:
            if inventory.rotation(step, **geometry) is None:
                engine._evaluation_key(
                    RotationKey, step, geometry["q_prime_ids"], device
                )
    cache: dict[tuple[object, int], RotationKey | None] = {}

    def primitive(step, layout=None):
        token = (layout, step)
        if token not in cache:
            constraints = (
                {}
                if layout is None
                else {"key_prime_ids": layout[0], "digit_prime_ids": layout[1]}
            )
            selected = inventory.select_rotations(
                (step,), **geometry, **constraints
            )
            cache[token] = None if selected is None else selected[step]
        return cache[token]

    if kind == "hoisted":
        shared = inventory.select_rotations(requested, **geometry)
        if shared is not None:
            return {step: (shared[step],) for step in requested}

    def paths(layout=None):
        result: dict[int, tuple[RotationKey, ...]] = {}
        for step in requested:
            direct = primitive(step, layout)
            if direct is not None:
                result[step] = (direct,)
                continue
            if step in forced:
                return None
            decomposition = decompose_signed_power_of_two_rotation(
                step, engine.num_slots
            )
            keys = tuple(
                primitive(
                    part,
                    layout
                    if kind == "unknown" or i == len(decomposition) - 1
                    else None,
                )
                for i, part in enumerate(decomposition)
            )
            if any(key is None for key in keys):
                return None
            result[step] = cast(tuple[RotationKey, ...], keys)
        return result

    if kind not in {"aggregate", "unknown"}:
        return paths()
    layouts = dict.fromkeys(
        (key.prime_ids, key.digit_prime_ids) for key in inventory.rotation_keys
    )
    choices = [
        selected
        for layout in layouts
        if (selected := paths(layout)) is not None
    ]
    if not choices:
        return None
    q_ids = set(geometry["q_prime_ids"])

    def rank(selected):
        calls = tuple(key for path in selected.values() for key in path)
        unique = {id(key): key for key in calls}
        return (
            len(calls),
            sum(
                sum(
                    any(i in q_ids for i in rows)
                    for rows in key.digit_prime_ids
                )
                for key in calls
            ),
            sum(key.nbytes for key in unique.values()),
        )

    return min(choices, key=rank)


def _consumers(
    bootstrap: FullSlotBootstrap, strategy: str
) -> tuple[tuple[_Consumer, ...], int, int]:
    consumers: list[_Consumer] = []
    level = bootstrap.plan._raise_level
    reduction_start = reduction_stop = level
    # SubSum rotates the raised value by each step in sequence with direct keys.
    sub_sum = _offsets(bootstrap.sub_sum_steps, 2 * bootstrap.num_slots)
    if sub_sum:
        consumers.append((level, sub_sum, "independent", sub_sum))
    for stages, evaluator, forward in (
        (bootstrap.coeffs_to_slots, bootstrap.coeffs_to_slots_evaluator, True),
        (bootstrap.slots_to_coeffs, bootstrap.slots_to_coeffs_evaluator, False),
    ):
        for transform in stages:
            direct_babies: tuple[int, ...] = ()
            baby_offsets = getattr(evaluator, "baby_rotation_offsets", None)
            if strategy == "signed_power_of_two_with_baby_steps" and callable(
                baby_offsets
            ):
                direct_babies = _offsets(
                    cast(Iterable[int], baby_offsets(transform)),
                    2 * transform.slots,
                )
            for index, (consumer_level, offsets, kind) in enumerate(
                _stage_rotation_uses(evaluator, transform, level)
            ):
                forced = (
                    offsets
                    if strategy == "all_required"
                    else (direct_babies if index == 0 else ())
                )
                consumers.append((consumer_level, offsets, kind, forced))
            level -= evaluator.consumed_levels(transform)
        if forward:
            level -= bootstrap.normalization_levels
            reduction_start = level
            level -= bootstrap.modular_reduction.consumed_levels
            reduction_stop = level
    return tuple(consumers), reduction_start, reduction_stop


def _geometry(
    engine, level: int | None, device: torch.device
) -> dict[str, Any]:
    parameters = engine.parameters
    return {
        "q_prime_ids": parameters.chain[-1 if level is None else level],
        "p_prime_ids": None,
        "ring_dimension": parameters.ring.N,
        "dtype": engine.dtype,
        "device": device,
    }


def _covers(engine, layout: _Layout, level: int | None) -> bool:
    """Whether keys stored in ``layout`` switch values on the chain basis at position ``level``.

    As in :meth:`EvaluationKeySet.select_rotations`, the basis primes must lie in the key's digits in basis order and occupy consecutive stored rows. On a suffix chain this holds for every position at or after the layout's generation position; chains that restore primes at later positions can fail it there.
    """
    basis = engine.parameters.chain[-1 if level is None else level]
    represented = tuple(row for digit in layout[2] for row in digit)
    if tuple(row for row in represented if row in basis) != basis:
        return False
    start = layout[1].index(basis[0])
    return layout[1][start : start + len(basis)] == basis


def _layout(engine, level: int) -> _Layout:
    """Describe the configuration's key layout for consumers at level ``level``."""
    parameters = engine.parameters
    layout = parameters.key_layout(parameters.chain[level])
    return (
        level,
        (*layout.source_ids, *layout.auxiliary_ids),
        layout.digit_prime_ids,
    )


def _rotation_additions(
    bootstrap: FullSlotBootstrap,
    inventory: EvaluationKeySet,
    consumers: Sequence[_Consumer],
    strategy: str,
    device: torch.device,
) -> tuple[_Addition, ...]:
    """Choose missing key specifications using the consumers' actual sharing.

    Independent primitives choose layouts separately. Requested direct hoists that need new material retain one stored layout; already complete mixed paths are reused without generation. Aggregate consumers couple only their final keys, and unknown custom consumers couple every primitive at full level. Candidate cost is the union of newly generated payloads across all active consumers. Equal-storage choices prefer preserving shared direct hoists. Full, active and common-layout starts seed deterministic coordinate improvement without a global-optimality claim.
    """
    engine = bootstrap.engine
    consumers = tuple(
        (
            None if kind == "unknown" else level,
            _offsets(steps, engine.parameters.ring.N),
            kind,
            _offsets(
                steps if strategy == "all_required" else direct,
                engine.parameters.ring.N,
            ),
        )
        for level, steps, kind, direct in consumers
    )
    satisfied = tuple(
        _select_rotation_paths(
            engine, inventory, level, steps, kind, device, direct
        )
        is not None
        for level, steps, kind, direct in consumers
    )
    if all(satisfied):
        return ()

    full = _layout(engine, len(engine.parameters.chain) - 1)
    layouts = {
        full,
        *(
            _layout(engine, level)
            for level, _, _, _ in consumers
            if level is not None
        ),
    }
    basis_level = {
        basis: level for level, basis in enumerate(engine.parameters.chain)
    }
    for key in inventory.rotation_keys:
        stored_q = tuple(row for digit in key.digit_prime_ids for row in digit)
        level = basis_level.get(stored_q)
        if (
            level is not None
            and EvaluationKeySet((key,)).select_rotations(
                (key.rotation_step,), **_geometry(engine, level, device)
            )
            is not None
        ):
            layouts.add((level, key.prime_ids, key.digit_prime_ids))
    ordered_layouts = tuple(
        sorted(layouts, key=lambda item: (-item[0], item[1:]))
    )
    physical = dict.fromkeys(
        (key.prime_ids, key.digit_prime_ids) for key in inventory.rotation_keys
    )
    physical.update({layout[1:]: None for layout in ordered_layouts})
    reproducible = {layout[1:]: layout for layout in ordered_layouts}
    available_cache: dict[tuple[object, object, int], bool] = {}

    def available(level, step, layout=None):
        token = (level, layout, step)
        if token not in available_cache:
            constraints = (
                {}
                if layout is None
                else {"key_prime_ids": layout[0], "digit_prime_ids": layout[1]}
            )
            available_cache[token] = (
                inventory.select_rotations(
                    (step,), **_geometry(engine, level, device), **constraints
                )
                is not None
            )
        return available_cache[token]

    # An independent need is (consumption level, primitive step). Group choices
    # activate only the prefixes needed by that choice of final stored layout.
    independent: set[tuple[int | None, int]] = set()
    groups = []
    group_levels = []
    for (level, steps, kind, forced_steps), ready in zip(
        consumers, satisfied, strict=True
    ):
        if ready:
            continue
        forced = set(forced_steps)
        shared_direct = kind == "hoisted" and set(steps).issubset(forced)
        if kind == "independent" or (kind == "hoisted" and not shared_direct):
            for step in steps:
                if available(level, step):
                    continue
                path = (
                    (step,)
                    if step in forced
                    else tuple(
                        decompose_signed_power_of_two_rotation(
                            step, engine.num_slots
                        )
                    )
                )
                independent.update(
                    (level, part) for part in path if not available(level, part)
                )
            continue
        choices = []
        for stored in physical:
            layout = reproducible.get(stored)
            if layout is not None and not _covers(engine, layout, level):
                continue
            added: set[_Addition] = set()
            prefixes: set[tuple[int | None, int]] = set()
            valid = True
            for step in steps:
                if available(level, step, stored):
                    continue
                path = (
                    (step,)
                    if step in forced
                    else tuple(
                        decompose_signed_power_of_two_rotation(
                            step, engine.num_slots
                        )
                    )
                )
                coupled = path if kind == "unknown" else path[-1:]
                for part in coupled:
                    if not available(level, part, stored):
                        if layout is None:
                            valid = False
                            break
                        added.add((part, layout))
                if not valid:
                    break
                if kind == "aggregate":
                    prefixes.update(
                        (level, part)
                        for part in path[:-1]
                        if not available(level, part)
                    )
            if valid:
                choices.append((layout, frozenset(added), frozenset(prefixes)))
        groups.append(tuple(choices))
        group_levels.append(level)

    needs = independent | {
        need
        for choices in groups
        for _, _, required in choices
        for need in required
    }
    ordered_needs = tuple(
        sorted(
            needs,
            key=lambda item: (
                -len(engine.parameters.chain)
                if item[0] is None
                else -cast(int, item[0]),
                item[1],
            ),
        )
    )
    need_indices = {need: index for index, need in enumerate(ordered_needs)}
    options = [
        *groups,
        *(
            tuple(
                (layout, frozenset(((step, layout),)), frozenset())
                for layout in ordered_layouts
                if _covers(engine, layout, level)
            )
            for level, step in ordered_needs
        ),
    ]
    levels = (*group_levels, *(level for level, _ in ordered_needs))
    bytes_per_element = torch.iinfo(engine.dtype).bits // 8
    hoists = []
    for level, steps, kind, _ in consumers:
        if kind == "hoisted" and steps:
            existing = {
                stored: {
                    step for step in steps if available(level, step, stored)
                }
                for stored in physical
            }
            hoists.append((level, set(steps), existing))

    def additions(assignment):
        active = set(independent)
        added = set()
        for choices, index in zip(
            groups, assignment[: len(groups)], strict=True
        ):
            _, material, required = choices[index]
            added.update(material)
            active.update(required)
        for need in active:
            index = len(groups) + need_indices[need]
            added.update(options[index][assignment[index]][1])
        return frozenset(added)

    def score(assignment):
        unique = additions(assignment)
        payload = sum(
            2
            * engine.parameters.ring.N
            * len(layout[1])
            * len(layout[2])
            * bytes_per_element
            for _, layout in unique
        )
        unshared = 0
        for level, steps, existing in hoists:
            combined = {
                stored: set(present) for stored, present in existing.items()
            }
            for step, layout in unique:
                if _covers(engine, layout, level):
                    combined.setdefault(layout[1:], set()).add(step)
            unshared += not any(
                steps <= present for present in combined.values()
            )
        return (
            payload,
            unshared,
            len(unique),
            tuple(
                sorted(
                    (step, (-layout[0], *layout[1:])) for step, layout in unique
                )
            ),
        )

    active_start = tuple(
        next(
            (
                i
                for i, (layout, _, _) in enumerate(choices)
                if layout
                == _layout(
                    engine,
                    len(engine.parameters.chain) - 1
                    if level is None
                    else level,
                )
            ),
            0,
        )
        for level, choices in zip(levels, options, strict=True)
    )
    # The full layout covers every level of a suffix chain; a level whose
    # basis it does not cover starts from its own layout.
    full_start = tuple(
        next(
            (i for i, (layout, _, _) in enumerate(choices) if layout == full),
            active,
        )
        for choices, active in zip(options, active_start, strict=True)
    )
    starts = {full_start, active_start}
    for common in ordered_layouts:
        starts.add(
            tuple(
                next(
                    (
                        i
                        for i, (layout, _, _) in enumerate(choices)
                        if layout == common
                    ),
                    fallback,
                )
                for choices, fallback in zip(options, full_start, strict=True)
            )
        )
    best = full_start
    for start in sorted(starts):
        current = start
        changed = True
        while changed:
            changed = False
            for index, choices in enumerate(options):
                trial = min(
                    (
                        current[:index] + (choice,) + current[index + 1 :]
                        for choice in range(len(choices))
                    ),
                    key=score,
                )
                if score(trial) < score(current):
                    current, changed = trial, True
        if score(current) < score(best):
            best = current
    return tuple(
        sorted(
            additions(best),
            key=lambda item: (item[0], -item[1][0], item[1][1:]),
        )
    )


def _declared_relinearization_levels(
    bootstrap: FullSlotBootstrap, *, input_level: int
) -> tuple[int, ...] | None:
    """Read declared relinearization consumers; custom undeclared schedules stay unknown."""
    declare = getattr(
        bootstrap.modular_reduction, "relinearization_levels", None
    )
    return (
        cast(tuple[int, ...] | None, declare(input_level=input_level))
        if callable(declare)
        else None
    )


def _create_evaluation_keys(
    bootstrap: FullSlotBootstrap,
    secret_key: SecretKey,
    *,
    into: EvaluationKeySet | None = None,
    rotation_key_strategy: str = "signed_power_of_two",
    device: torch.device | str | None = None,
) -> EvaluationKeySet:
    """Add missing evaluator keys, preserving every existing object reference.

    The secret relation and modulus context of retained entries belong to the caller. This factory consumes the supplied secret only during primitive key generation; the returned ordinary inventory retains no secret or provider.
    """
    if rotation_key_strategy not in {
        "all_required",
        "signed_power_of_two",
        "signed_power_of_two_with_baby_steps",
    }:
        raise ValueError("Unknown rotation_key_strategy")
    inventory = EvaluationKeySet() if into is None else into
    selected_device = (
        secret_key.device if device is None else torch.device(device)
    )
    if selected_device.type == "cuda" and selected_device.index is None:
        selected_device = torch.device("cuda", torch.cuda.current_device())
    elif selected_device.type == "cpu":
        selected_device = torch.device("cpu")
    consumers, reduction_start, reduction_stop = _consumers(
        bootstrap, rotation_key_strategy
    )
    additions = _rotation_additions(
        bootstrap, inventory, consumers, rotation_key_strategy, selected_device
    )
    engine = bootstrap.engine
    for step, (source_level, prime_ids, digits) in additions:
        inventory.add(
            engine.create_rotation_key(
                step,
                secret_key,
                source_basis=engine.parameters.chain[source_level],
                digit_prime_ids=digits,
                p_prime_ids=prime_ids[sum(map(len, digits)) :],
                device=selected_device,
            )
        )

    def add_missing(select, create, levels):
        # Each consumer level without a covering key receives the layout
        # planned for that level; the undeclared consumer uses level 0.
        for level in sorted(
            set(levels),
            key=lambda d: -len(engine.parameters.chain) if d is None else -d,
        ):
            geometry = _geometry(engine, level, selected_device)
            if select(**geometry) is not None:
                continue
            layout = engine.parameters.key_layout(
                engine.parameters.chain[-1 if level is None else level]
            )
            inventory.add(
                create(
                    secret_key,
                    source_basis=layout.source_ids,
                    digit_prime_ids=layout.digit_prime_ids,
                    p_prime_ids=layout.auxiliary_ids,
                    device=selected_device,
                )
            )

    declared_levels = _declared_relinearization_levels(
        bootstrap, input_level=reduction_start
    )
    relin_levels: tuple[int | None, ...] = (
        (None,) if declared_levels is None else declared_levels
    )
    if bootstrap.requires_relinearization:
        add_missing(
            inventory.select_relinearization,
            engine.create_relinearization_key,
            relin_levels,
        )
    add_missing(
        inventory.select_conjugation,
        engine.create_conjugation_key,
        (reduction_start, bootstrap.plan._output_level)
        if bootstrap.message_domain == "real"
        else (reduction_start,),
    )
    return inventory

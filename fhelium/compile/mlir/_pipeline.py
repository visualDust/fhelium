"""Ordered MLIR pass pipelines combining native and Python-defined passes."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from fhelium._mlir import ir, passmanager
from fhelium._mlir.dialects import fhelium_ckks
from fhelium.values import (
    ConjugationKey,
    EncapsulationKey,
    EvaluationKeyRequirements,
    KeySwitchKey,
    RelinearizationKey,
    RotationKey,
)
from fhelium.values.keys import key_coverage_error

from ._capture import CapturedFunction

PythonPass = Callable[[ir.Operation, object], None]

Placement = Literal["managed", "all"]

# Whether a pass can change ciphertext residues relative to its input program
# executed as written, with operators on managed values following the lazy
# rule. A pass that takes `explicit` changes them only with explicit=true.
CHANGES_NUMERICS: dict[str, bool] = {
    "canonicalize": False,
    "cse": False,
    "fhelium-assign-ckks-depths": False,
    "fhelium-assign-ckks-scales": False,
    "fhelium-factor-rotations": True,
    "fhelium-place-ckks-management": False,
    "fhelium-lower-logical-to-ckks": False,
    "fhelium-sink-mod-switch": False,
    "fhelium-outline-preparation": False,
    "fhelium-recover-structured-sums": True,
    "fhelium-group-plaintext-operands": False,
    "fhelium-hoist-rotations": True,
    "fhelium-lower-ckks-to-rns": False,
    "fhelium-fuse-rns": False,
}

_PASS = re.compile(r"^(?:[\w.]+\()*([\w-]+)(\{[^}]*\})?\)*$")


def changes_numerics(entry: str | PythonPass) -> bool | None:
    """Whether the pipeline entry ``entry`` can change ciphertext residues; ``None`` for Python-defined and unlisted passes.

    A textual entry such as ``"func.func(fhelium-place-ckks-management{explicit=true})"`` is looked up by its innermost pass name in :data:`CHANGES_NUMERICS`; ``explicit=true`` makes ``fhelium-place-ckks-management`` change numerics, since it then moves written relinearizations and rescales.
    """

    if not isinstance(entry, str):
        return None
    match = _PASS.match(entry.replace(" ", ""))
    if match is None:
        return None
    name, options = match.group(1), match.group(2) or ""
    if name == "fhelium-place-ckks-management" and "explicit=true" in options:
        return True
    return CHANGES_NUMERICS.get(name)


@dataclass(frozen=True)
class Pipeline:
    """Run passes in order within one MLIR PassManager.

    A string entry is a textual pipeline element anchored at
    ``builtin.module``, for example ``"func.func(cse)"``. A callable entry
    ``run(op, pass_)``, a function or an object with ``__call__``, is a
    Python-defined pass on the module; it may call
    ``pass_.signal_pass_failure()``. Python passes must not keep operation
    handles after they return, since later native passes may erase those
    operations.
    """

    passes: tuple[str | PythonPass, ...]
    verify: bool = True

    def numerics(self) -> tuple[tuple[str | PythonPass, bool | None], ...]:
        """Each entry with :func:`changes_numerics` of it."""

        return tuple((entry, changes_numerics(entry)) for entry in self.passes)

    def run(
        self, captured: CapturedFunction, *, timing: bool = False
    ) -> CapturedFunction:
        with captured.context:
            manager = passmanager.PassManager("builtin.module")
            manager.enable_verifier(self.verify)
            if timing:
                manager.enable_timing()
            for entry in self.passes:
                if isinstance(entry, str):
                    manager.add(entry)
                else:
                    manager.add(
                        entry,
                        name=getattr(entry, "__name__", type(entry).__name__),
                    )
            manager.run(captured.module.operation)
        return captured


def default_pipeline(
    *, entry_depth: int | None = None, placement: Placement = "managed"
) -> Pipeline:
    """The CKKS pipeline that precedes preparation outlining.

    In order: ``fhelium-assign-ckks-depths`` gives arguments of unassigned depth ``entry_depth`` and aligns written joins, ``fhelium-assign-ckks-scales`` assigns actual scales, ``canonicalize`` folds identities that keep every residue and removes unused operations, ``fhelium-factor-rotations`` rotates sums of equally rotated managed values once, ``fhelium-place-ckks-management`` places relinearization, rescaling and alignment of managed values by the lazy rule, ``fhelium-lower-logical-to-ckks`` lowers ``fhelium_logical`` operations one to one, ``fhelium-sink-mod-switch`` moves row selections toward their producers, and ``canonicalize`` and ``cse`` clean up. ``placement="all"`` also lets the factoring and placement passes rewrite written ``fhelium_ckks`` rotations, relinearizations and rescales. :meth:`Pipeline.numerics` reports which passes can change ciphertext residues.
    """

    depth = "" if entry_depth is None else f"{{entry-depth={entry_depth}}}"
    written = "{explicit=true}" if placement == "all" else ""
    return Pipeline(
        (
            f"func.func(fhelium-assign-ckks-depths{depth})",
            "func.func(fhelium-assign-ckks-scales)",
            "func.func(canonicalize)",
            f"func.func(fhelium-factor-rotations{written})",
            f"func.func(fhelium-place-ckks-management{written})",
            "func.func(fhelium-lower-logical-to-ckks)",
            "func.func(fhelium-sink-mod-switch)",
            "func.func(canonicalize)",
            "func.func(cse)",
        )
    )


# Symbols of the key materials that placement introduces for Ciphertext
# operators, before keys are bound to them.
KEY_SYMBOL = re.compile(
    r"(relinearization_key|conjugation_key|rotation_key_(-?\d+))"
)


def key_uses(captured: CapturedFunction) -> dict[str, frozenset[int]]:
    """The depths at which the operations of ``captured``'s module use each key material, by material symbol.

    A use is an operation with the material's ``!fhelium_ckks.key`` value as an operand; its depth is that of the operation's first ciphertext operand, the input of the key switch. Uses inside ``fhelium_rns.fused`` regions are those of the region's operations, and callee functions of the module, such as bootstrapping algorithms, are included.
    """
    found: dict[str, set[int]] = {}
    for symbol, depth in fhelium_ckks.key_uses(captured.module.operation):
        found.setdefault(symbol, set()).add(depth)
    return {symbol: frozenset(depths) for symbol, depths in found.items()}


def required_keys(
    captured: CapturedFunction,
    uses: Mapping[str, frozenset[int]] | None = None,
) -> EvaluationKeyRequirements:
    """The evaluation keys that the key materials of ``captured`` stand for, with the depths of their uses (:func:`key_uses`, or ``uses``).

    Each material's role, and the step of a rotation key, is that of the key bound to its symbol in ``captured.materials``, which may be declared without data, or for a key material of a Ciphertext operator not yet bound, that of its symbol. Encapsulation keys of bootstrapping are reported under ``other`` as ``encapsulation:<direction>`` and other key-switching keys as ``key_switch``. Read after placement, which binds the keys of Ciphertext operators, and preferably after lowering, so the depths are those of the key switches that run.
    """

    rotations: dict[int, frozenset[int]] = {}
    relinearization: frozenset[int] = frozenset()
    conjugation: frozenset[int] = frozenset()
    other: dict[str, frozenset[int]] = {}
    for symbol, depths in (
        key_uses(captured) if uses is None else uses
    ).items():
        key = captured.materials.get(symbol)
        placed = None if key is not None else KEY_SYMBOL.fullmatch(symbol)
        if isinstance(key, RotationKey) or (placed and placed.group(2)):
            step = (
                key.rotation_step
                if isinstance(key, RotationKey)
                else int(placed.group(2))  # type: ignore[union-attr]
            )
            rotations[step] = rotations.get(step, frozenset()) | depths
        elif isinstance(key, RelinearizationKey) or (
            placed and placed.group(1) == "relinearization_key"
        ):
            relinearization |= depths
        elif isinstance(key, ConjugationKey) or placed:
            conjugation |= depths
        else:
            role = (
                f"encapsulation:{key.direction}"
                if isinstance(key, EncapsulationKey)
                else "key_switch"
            )
            other[role] = other.get(role, frozenset()) | depths
    return EvaluationKeyRequirements(
        rotations=rotations,
        relinearization=relinearization,
        conjugation=conjugation,
        other=other,
    )


def check_key_coverage(
    captured: CapturedFunction, uses: Mapping[str, frozenset[int]]
) -> None:
    """Raise :class:`ValueError` when a key material's layout does not cover the Q rows of a depth at which it is used (:meth:`fhelium.values.KeySwitchKey.covers`)."""

    for symbol, depths in uses.items():
        key = captured.materials.get(symbol)
        if not isinstance(key, KeySwitchKey) or isinstance(
            key, EncapsulationKey
        ):
            continue
        for depth in sorted(depths):
            rows = captured.config.q_bases[depth]
            if not key.covers(rows):
                raise ValueError(key_coverage_error(key, depth, rows))

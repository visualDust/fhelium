"""Ordered MLIR pass pipelines combining native and Python-defined passes."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .._requirement import Requirement
from ..target import Target
from ._ir import attribute

from fhelium._mlir import ir, passmanager
from fhelium._mlir.dialects import fhelium_ckks
from fhelium.values import (
    ConjugationKey,
    EncapsulationKey,
    EvaluationKeyLayout,
    EvaluationKeyRequirements,
    KeySwitchKey,
    RelinearizationKey,
    RotationKey,
)
from fhelium.values.keys import key_coverage_error

from ._capture import CapturedFunction


@dataclass(frozen=True)
class PassContext:
    """Target and application requirements of a Python-defined compiler pass.

    ``signal_pass_failure()`` reports failure to the native PassManager.
    """

    target: Target | None
    requirement: Requirement
    _pass: Any

    def signal_pass_failure(self) -> None:
        self._pass.signal_pass_failure()


PythonPass = Callable[[ir.Operation, PassContext], None]

Placement = Literal["managed", "all"]

# Whether a pass can change ciphertext residues relative to its input program
# executed as written, with operators on managed values following the lazy
# rule. A pass that takes `explicit` changes them only with explicit=true.
CHANGES_NUMERICS: dict[str, bool] = {
    "canonicalize": False,
    "cse": False,
    "fhelium-cse": False,
    "fhelium-assign-ckks-bases": False,
    "fhelium-assign-ckks-scales": False,
    "fhelium-factor-rotations": True,
    "fhelium-place-ckks-management": False,
    "fhelium-lower-logical-to-ckks": False,
    "fhelium-sink-mod-switch": False,
    "fhelium-outline-preparation": False,
    "fhelium-recover-structured-sums": True,
    "fhelium-group-plaintext-operands": False,
    "fhelium-hoist-rotations": True,
    "fhelium-select-key-layouts": True,
    "fhelium-lower-ckks-to-rns": False,
    "fhelium-fuse-rns": False,
}

_PASS = re.compile(r"^(?:[\w.]+\()*([\w-]+)(\{[^}]*\})?\)*$")


def pass_name(entry: str | PythonPass) -> str | None:
    """The innermost pass name of a textual pipeline entry; ``None`` for a Python-defined pass."""
    if not isinstance(entry, str):
        return None
    match = _PASS.match(entry.replace(" ", ""))
    return None if match is None else match.group(1)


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
    ``builtin.module``, for example ``"func.func(fhelium-cse)"``. A callable entry
    ``run(op, pass_)``, a function or an object with ``__call__``, is a
    Python-defined pass on the module. ``pass_.target`` and ``pass_.requirement`` supply the machine model and application fields; it may call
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
        self,
        captured: CapturedFunction,
        *,
        timing: bool = False,
        target: Target | str | None = None,
        requirement: Requirement | None = None,
    ) -> CapturedFunction:
        if isinstance(target, str):
            target = Target.parse(target)
        requirements = Requirement() if requirement is None else requirement
        with captured.context:
            captured.module.operation.attributes["fhelium.requirement"] = (
                attribute(dict(requirements))
            )
            manager = passmanager.PassManager("builtin.module")
            manager.enable_verifier(self.verify)
            if timing:
                manager.enable_timing()
            for entry in self.passes:
                if isinstance(entry, str):
                    manager.add(entry)
                else:

                    def run(op, pass_, callback=entry):
                        callback(op, PassContext(target, requirements, pass_))

                    manager.add(
                        run,
                        name=getattr(entry, "__name__", type(entry).__name__),
                    )
            if all(isinstance(entry, str) for entry in self.passes):
                # Native passes run without the GIL, so other Python threads
                # proceed during compilation; the pricing callbacks of the
                # cost provider acquire it.
                fhelium_ckks.run_pass_manager(
                    manager, captured.module.operation
                )
            else:
                manager.run(captured.module.operation)
        return captured


def default_pipeline(
    *,
    entry_basis: Sequence[int] | None = None,
    placement: Placement = "managed",
) -> Pipeline:
    """The CKKS pipeline that precedes preparation outlining.

    In order: ``fhelium-assign-ckks-bases`` gives arguments without a basis the Q basis ``entry_basis`` (prime ids; default the first chain basis) and aligns written joins, ``fhelium-assign-ckks-scales`` assigns actual scales, ``canonicalize`` folds identities that keep every residue and removes unused operations, ``fhelium-factor-rotations`` rotates sums of equally rotated managed values once, ``fhelium-place-ckks-management`` places relinearization, rescaling and alignment of managed values by the lazy rule, ``fhelium-lower-logical-to-ckks`` lowers ``fhelium_logical`` operations one to one, ``fhelium-sink-mod-switch`` moves row selections toward their producers, ``canonicalize`` and ``fhelium-cse`` (MLIR ``cse`` whose kept operations take the fused locations of the operations they replace) clean up, and ``fhelium-select-key-layouts`` selects admitted key layouts and conversions from cached prices. ``placement="all"`` also lets the factoring and placement passes rewrite written ``fhelium_ckks`` rotations, relinearizations and rescales. :meth:`Pipeline.numerics` reports which passes can change ciphertext residues.
    """

    entry = (
        ""
        if entry_basis is None
        else f"{{entry-basis={','.join(map(str, entry_basis))}}}"
    )
    written = "{explicit=true}" if placement == "all" else ""
    return Pipeline(
        (
            f"func.func(fhelium-assign-ckks-bases{entry})",
            "func.func(fhelium-assign-ckks-scales)",
            "func.func(canonicalize)",
            f"func.func(fhelium-factor-rotations{written})",
            f"func.func(fhelium-place-ckks-management{written})",
            "func.func(fhelium-lower-logical-to-ckks)",
            "func.func(fhelium-sink-mod-switch)",
            "func.func(canonicalize)",
            "func.func(fhelium-cse)",
            "fhelium-select-key-layouts",
        )
    )


# Symbols of the key materials that placement introduces for Ciphertext
# operators, before keys are bound to them.
KEY_SYMBOL = re.compile(
    r"(relinearization_key|conjugation_key|rotation_key_(-?\d+))"
)


def key_uses(
    captured: CapturedFunction,
) -> dict[str, frozenset[tuple[int, ...]]]:
    """The Q bases on which the operations of ``captured``'s module use each key material, by material symbol.

    A use is an operation with the material's ``!fhelium_ckks.key`` value as an operand; its basis is that of the operation's first ciphertext operand, the input of the key switch. Uses inside ``fhelium_rns.fused`` regions are those of the region's operations, and callee functions of the module, such as bootstrapping algorithms, are included.
    """
    found: dict[str, set[tuple[int, ...]]] = {}
    for symbol, basis in fhelium_ckks.key_uses(captured.module.operation):
        found.setdefault(symbol, set()).add(tuple(basis))
    return {symbol: frozenset(bases) for symbol, bases in found.items()}


def required_keys(
    captured: CapturedFunction,
    uses: Mapping[str, frozenset[tuple[int, ...]]] | None = None,
) -> EvaluationKeyRequirements:
    """The evaluation keys that the key materials of ``captured`` stand for, with the Q bases of their uses (:func:`key_uses`, or ``uses``).

    Each material's role, and the step of a rotation key, is that of the key bound to its symbol in ``captured.materials``, which may be declared without data, or for a key material of a Ciphertext operator not yet bound, that of its symbol. Encapsulation keys of bootstrapping are reported under ``other`` as ``encapsulation:<direction>`` and other key-switching keys as ``key_switch``. Read after placement, which binds the keys of Ciphertext operators, and preferably after lowering, so the bases are those of the key switches that run.
    """

    from ._key_policy import _IMPLICIT_SYMBOLS

    attributes = captured.module.operation.attributes
    implicit = (
        {
            ir.StringAttr(item).value
            for item in ir.ArrayAttr(attributes[_IMPLICIT_SYMBOLS])
        }
        if _IMPLICIT_SYMBOLS in attributes
        else set()
    )
    layouts = []
    rotations: dict[int, frozenset[tuple[int, ...]]] = {}
    relinearization: frozenset[tuple[int, ...]] = frozenset()
    conjugation: frozenset[tuple[int, ...]] = frozenset()
    other: dict[str, frozenset[tuple[int, ...]]] = {}
    for symbol, bases in (key_uses(captured) if uses is None else uses).items():
        key = captured.materials.get(symbol)
        if symbol in implicit and isinstance(
            key, (RotationKey, RelinearizationKey, ConjugationKey)
        ):
            role = (
                "rotation"
                if isinstance(key, RotationKey)
                else "relinearization"
                if isinstance(key, RelinearizationKey)
                else "conjugation"
                if isinstance(key, ConjugationKey)
                else "key_switch"
            )
            # Layouts describe the source basis of stored key data, which can
            # cover several shallower consumers without duplicating a key.
            source_q = tuple(i for rows in key.digit_prime_ids for i in rows)
            layouts.append(
                EvaluationKeyLayout(
                    role,
                    source_q,
                    key.prime_ids,
                    key.digit_prime_ids,
                    getattr(key, "rotation_step", None),
                )
            )
        placed = None if key is not None else KEY_SYMBOL.fullmatch(symbol)
        if isinstance(key, RotationKey) or (placed and placed.group(2)):
            step = (
                key.rotation_step
                if isinstance(key, RotationKey)
                else int(placed.group(2))  # type: ignore[union-attr]
            )
            rotations[step] = rotations.get(step, frozenset()) | bases
        elif isinstance(key, RelinearizationKey) or (
            placed and placed.group(1) == "relinearization_key"
        ):
            relinearization |= bases
        elif isinstance(key, ConjugationKey) or placed:
            conjugation |= bases
        else:
            role = (
                f"encapsulation:{key.direction}"
                if isinstance(key, EncapsulationKey)
                else "key_switch"
            )
            other[role] = other.get(role, frozenset()) | bases
    return EvaluationKeyRequirements(
        rotations=rotations,
        relinearization=relinearization,
        conjugation=conjugation,
        other=other,
        layouts=tuple(dict.fromkeys(layouts)),
    )


def check_key_coverage(
    captured: CapturedFunction, uses: Mapping[str, frozenset[tuple[int, ...]]]
) -> None:
    """Raise :class:`ValueError` when a key material's layout does not cover a Q basis on which it is used (:meth:`fhelium.values.KeySwitchKey.covers`)."""

    for symbol, bases in uses.items():
        key = captured.materials.get(symbol)
        if not isinstance(key, KeySwitchKey) or isinstance(
            key, EncapsulationKey
        ):
            continue
        for rows in sorted(bases):
            if not key.covers(rows):
                raise ValueError(key_coverage_error(key, rows))

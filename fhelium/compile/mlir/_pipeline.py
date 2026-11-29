"""Ordered MLIR pass pipelines combining native and Python-defined passes."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from fhelium._mlir import ir, passmanager
from fhelium._mlir.dialects import fhelium_ckks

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


def required_keys(captured: CapturedFunction) -> dict[str, object]:
    """The evaluation keys the operations of ``captured``'s module use, from the IR alone.

    ``"relinearization"`` and ``"conjugation"`` are booleans, ``"rotation_steps"`` lists the rotation steps normalized to $[-S/2, S/2)$ for $S$ slots in ascending order, and ``"other_roles"`` the roles of other key operands, such as the switching keys of bootstrapping. Logical products and rotations count before they are lowered; a ``sum`` needs the steps $1, 2, \\ldots, S/2$. Callee functions of the module, such as bootstrapping algorithms, are included.
    """

    found = fhelium_ckks.required_keys(captured.module.operation)
    return {
        "relinearization": "relinearization" in found,
        "conjugation": "conjugation" in found,
        "rotation_steps": [
            int(item.removeprefix("rotation:"))
            for item in found
            if item.startswith("rotation:")
        ],
        "other_roles": [
            item.removeprefix("role:")
            for item in found
            if item.startswith("role:")
        ],
    }

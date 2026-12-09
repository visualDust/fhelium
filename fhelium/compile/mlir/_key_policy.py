"""Implicit-key marking, selected-key bindings and decision records of key-switch layout selection (``fhelium-select-key-layouts``)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import torch

from fhelium._mlir import ir
from fhelium._mlir.dialects import fhelium_ckks
from fhelium.values import (
    KeySwitchKey,
    RotationKey,
    RelinearizationKey,
    ConjugationKey,
    EvaluationKeyLayout,
)
from fhelium.compile._requirement import Requirement
from ._ir import value_state, key_type, attribute as _attr

_CHOICES = "fhelium.strategy.key_choices"
_SELECTED = "fhelium.strategy.key_layout"
_SOURCE = "fhelium.strategy.key_source"
_IMPLICIT = "fhelium.implicit_key"
_IMPLICIT_SYMBOLS = "fhelium.implicit_keys"
_ROLES = {
    RotationKey: "rotation",
    RelinearizationKey: "relinearization",
    ConjugationKey: "conjugation",
}


def _operations(module):
    result = []
    module.operation.walk(
        lambda op: (result.append(op), ir.WalkResult.ADVANCE)[1]
    )
    return result


def _materials(module):
    """The ``fhelium_ckks.material`` operations of ``module``, found by a native walk."""
    return fhelium_ckks.operations(module.operation, "fhelium_ckks.material")


def _rows(attribute):
    return tuple(ir.IntegerAttr(item).value for item in ir.ArrayAttr(attribute))


@contextmanager
def key_planning(engine, requirement):
    """Capture implicit keys with the Engine's provisioning model."""
    automatic = engine.allow_automatic_key_generation
    with engine._declaring_keys(
        default_layout=automatic
        and (requirement or Requirement()).get("numerics", "bounded")
        != "bitwise"
    ) as declarations:
        yield declarations if automatic else {}


def _record_implicit_symbols(captured):
    with captured.context:
        captured.module.operation.attributes[_IMPLICIT_SYMBOLS] = _attr(
            [
                ir.StringAttr(op.attributes["symbol"]).value
                for op in _materials(captured.module)
                if _IMPLICIT in op.attributes
            ]
        )


def mark_implicit_keys(captured, declarations):
    """Mark materials returned by the Engine's implicit selection during this capture."""
    with captured.context:
        for op in _materials(captured.module):
            symbol = ir.StringAttr(op.attributes["symbol"]).value
            key = captured.materials.get(symbol)
            if (
                type(key) in _ROLES
                and id(key) in declarations
                and symbol not in captured.sources
            ):
                op.attributes[_IMPLICIT] = ir.UnitAttr.get()
    _record_implicit_symbols(captured)


def bind_selected_keys(captured, engine, device):
    """Bind selected material layouts to matching inventory keys or data-free declarations."""
    for op in _materials(captured.module):
        if _IMPLICIT not in op.attributes:
            continue
        symbol = ir.StringAttr(op.attributes["symbol"]).value
        selected = (
            ir.DictAttr(op.attributes[_SELECTED])
            if _SELECTED in op.attributes
            else None
        )
        source_symbol = (
            ir.StringAttr(op.attributes[_SOURCE]).value
            if selected is not None
            else symbol
        )
        source = captured.materials.get(
            symbol, captured.materials.get(source_symbol)
        )
        if selected is None:
            if symbol in captured.sources:
                continue
            if type(source) not in _ROLES or not source.data.is_meta:
                continue
            prime_ids, digits = source.prime_ids, source.digit_prime_ids
        else:
            prime_ids = _rows(selected["prime_ids"])
            offsets, ids = (
                _rows(selected["digit_offsets"]),
                _rows(selected["digit_ids"]),
            )
            digits = tuple(ids[a:b] for a, b in zip(offsets, offsets[1:]))
        layout = EvaluationKeyLayout(
            _ROLES[type(source)],
            tuple(i for digit in digits for i in digit),
            prime_ids,
            digits,
            getattr(source, "rotation_step", None),
        )
        key = (
            source
            if not source.data.is_meta
            and (source.prime_ids, source.digit_prime_ids)
            == (prime_ids, digits)
            else engine.select_key_layout(layout, device=device)
        )
        if key is None:
            key = replace(
                source,
                prime_ids=prime_ids,
                digit_prime_ids=digits,
                seed=None,
                seed_spec=None,
                data=torch.empty(
                    (len(digits), 2, len(prime_ids), engine.parameters.ring.N),
                    dtype=source.data.dtype,
                    device="meta",
                ),
            )
        captured.materials[symbol] = key
        # The selected material is resolved by its inventory layout, not by
        # the location of the original declaration.
        captured.sources.pop(symbol, None)
    present = {
        ir.StringAttr(op.attributes["symbol"]).value
        for op in _materials(captured.module)
    }
    for symbol, value in list(captured.materials.items()):
        if isinstance(value, KeySwitchKey) and symbol not in present:
            del captured.materials[symbol]
            captured.sources.pop(symbol, None)
    _record_implicit_symbols(captured)


def record_key_decisions(captured):
    """Record layout and conversion choices before lowering key switches to RNS."""
    from fhelium import knobs

    operations = _operations(captured.module)
    with captured.context:
        memory = (
            ir.DictAttr(
                captured.module.operation.attributes[
                    "fhelium.strategy.key_memory"
                ]
            )
            if "fhelium.strategy.key_memory"
            in captured.module.operation.attributes
            else None
        )
        if memory is not None and ir.BoolAttr(memory["over_limit"]).value:
            logger = knobs.logger("compile")
            if logger is not None:
                logger.warning(
                    "estimated key/workspace memory %d bytes exceeds the planned limit %d bytes; selected the minimum-memory layout combination",
                    ir.IntegerAttr(memory["estimated_bytes"]).value,
                    ir.IntegerAttr(memory["limit_bytes"]).value,
                )
        reports = []
        for op in operations:
            if (
                "fhelium.strategy.key_choice" in op.attributes
                and _CHOICES in op.attributes
            ):
                reports.append(
                    ir.DictAttr.get(
                        {
                            "operation": ir.StringAttr.get(op.name),
                            "prime_ids": _attr(
                                list(value_state(op.operands[0].type).prime_ids)
                            ),
                            "selected": op.attributes[
                                "fhelium.strategy.key_choice"
                            ],
                            "candidates": op.attributes[_CHOICES],
                        }
                    )
                )
        if reports:
            captured.module.operation.attributes[
                "fhelium.strategy.key_decisions"
            ] = ir.ArrayAttr.get(reports)


def check_key_layouts(captured, materials):
    """Check the declared rows and digit partition against each linked key."""
    with captured.context:
        for op in _materials(captured.module):
            symbol = ir.StringAttr(op.attributes["symbol"]).value
            key = materials.get(symbol)
            if not isinstance(key, KeySwitchKey):
                continue
            expected = key_type(
                captured.context,
                _ROLES.get(type(key), "key_switch"),
                key.prime_ids,
                key.digit_prime_ids,
            )
            if op.results[0].type != expected:
                raise ValueError(
                    f"key {symbol!r} does not match the declared prime rows and digit layout"
                )

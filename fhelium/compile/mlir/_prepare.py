"""Preparation functions of captured programs and their material guard.

``fhelium-outline-preparation`` moves the operations of a captured function
``@f`` that do not depend on its ciphertext arguments, such as public Tensor
work and plaintext encoding, into ``@f_prepare``. ``@f`` reads the results
through the materials ``prepared_<i>``. :class:`Preparation` runs
``@f_prepare`` on a material table to bind those results, so replacing a
public input reruns only the preparation function.

:class:`MaterialGuard` locates the materials of a captured function in the
call arguments, the source function's closure, defaults, globals and bound
objects, and the Engine's key inventory. A later call reuses the compiled
function when every located material still has its bound layout; materials
whose objects were replaced are rebound. The guard refers to bound materials
weakly, so it does not extend their lifetime; a material whose object was
released reads as replaced by the object the next call reaches.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import types
from typing import Any, cast
import weakref

import torch

from fhelium.eager import Engine
from fhelium.values import Ciphertext, CompressedPlaintext, Plaintext
from fhelium.values.keys import (
    ConjugationKey,
    EvaluationKeyLayout,
    KeySwitchKey,
    RelinearizationKey,
    RotationKey,
)

from ._capture import CapturedFunction, Path
from ._interpret import run_function


class Preparation:
    """The preparation function of an outlined captured function.

    ``symbols`` names the materials that bind its results in order;
    ``inputs`` the materials it reads.
    """

    def __init__(self, captured: CapturedFunction, function) -> None:
        # The module owns ``function``; the captured materials are not retained.
        self._owner = (captured.context, captured.module)
        self.function = function
        self.symbols = tuple(
            f"prepared_{index}" for index in range(len(function.type.results))
        )
        block = function.regions[0].blocks[0]
        self.inputs = frozenset(
            op.attributes["symbol"].value
            for op in block.operations
            if op.name == "fhelium_ckks.material"
        )

    @classmethod
    def of(cls, captured: CapturedFunction) -> Preparation | None:
        function = captured.preparation
        return None if function is None else cls(captured, function)

    def bound(self, materials: Mapping[str, object]) -> bool:
        return all(symbol in materials for symbol in self.symbols)

    def run(
        self,
        engine: Engine,
        materials: Mapping[str, object],
        *,
        check_types: bool = False,
    ) -> dict[str, object]:
        """Return the prepared materials computed from ``materials``.

        Plaintext encoding rounds from the Engine's random stream, in the
        order of the captured calls.
        """

        results = run_function(
            self.function, engine, (), materials, check_types=check_types
        )
        return dict(zip(self.symbols, results, strict=True))

    def rebind(
        self,
        engine: Engine,
        materials: dict[str, object],
        changed: Mapping[str, object],
    ) -> dict[str, object]:
        """Update ``materials`` with ``changed`` and rerun preparation when it reads them."""

        materials.update(changed)
        if not self.bound(materials) or not self.inputs.isdisjoint(changed):
            materials.update(self.run(engine, materials))
        return materials


# --------------------------------------------------------------------------
# Material guard
# --------------------------------------------------------------------------


def _tensor_layout(
    tensor: torch.Tensor, device: torch.device | None = None
) -> tuple:
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        device
        if device is not None and tensor.device.type == "meta"
        else tensor.device,
        tensor.storage_offset(),
        tensor.is_conj(),
        tensor.is_neg(),
    )


def _plaintext_state(value: Any) -> tuple:
    return (
        value.scale,
        value.polynomial_domain,
        value.residue_representation,
        value.modulus_basis,
        value.representation,
        value.prime_ids,
    )


def _ciphertext_state(value: Any) -> tuple:
    return (
        value.scale,
        value.polynomial_domain,
        value.residue_representation,
        value.modulus_basis,
        None,
        value.prime_ids,
    )


# The state fields of _layout read directly for the value types themselves.
_STATES: dict[type, Callable[[Any], tuple]] = {
    Plaintext: _plaintext_state,
    CompressedPlaintext: _plaintext_state,
    Ciphertext: _ciphertext_state,
}


def _layout(value: object, device: torch.device | None = None) -> object:
    """The properties of a material that a compiled function depends on.

    With ``device``, the data of a declared key, on the ``meta`` device, has the layout of key data on ``device``.
    """

    kind = type(value)
    if kind is torch.Tensor:
        return _tensor_layout(cast(torch.Tensor, value))
    state = _STATES.get(kind)
    if state is not None:
        data = getattr(value, "data", None)
        implicit = getattr(value, "implicit_data", None)
        return (
            kind,
            state(value),
            (
                None if data is None else _tensor_layout(data),
                None if implicit is None else _tensor_layout(implicit),
            ),
        )
    if isinstance(value, KeySwitchKey):
        return (
            type(value),
            value.prime_ids,
            value.digit_prime_ids,
            getattr(value, "rotation_step", None),
            _tensor_layout(value.data, device),
        )
    if isinstance(value, (Ciphertext, Plaintext, CompressedPlaintext)):
        fields = (
            "scale",
            "polynomial_domain",
            "residue_representation",
            "modulus_basis",
            "representation",
            "prime_ids",
        )
        state = tuple(getattr(value, name, None) for name in fields)
        tensors = tuple(
            None if tensor is None else _tensor_layout(tensor)
            for tensor in (
                getattr(value, "data", None),
                getattr(value, "implicit_data", None),
            )
        )
        return (type(value), state, tensors)
    return (type(value), id(value))


_ROLES = {
    "rotation": RotationKey,
    "relinearization": RelinearizationKey,
    "conjugation": ConjugationKey,
}


def _engine_key(engine: Engine, key: object) -> tuple | None:
    """The role, rotation step and Q basis under which ``engine`` selected ``key`` from ``engine.keys``, or None."""

    names = {role: name for name, role in _ROLES.items()}
    for (
        role,
        step,
        rows,
        _,
        rescale,
    ), selected in engine._selected.items():
        if selected is key:
            return (names[role], step, rows, rescale)
    return None


def _step(value: Any, step: tuple) -> Any:
    kind = step[0]
    argument: Any = step[1] if len(step) > 1 else None
    if kind in ("index", "key"):
        return value[argument]
    if kind == "attr":
        return vars(value)[argument]
    if kind == "closure":
        names = value.__code__.co_freevars
        return value.__closure__[names.index(argument)].cell_contents
    if kind == "global":
        return value.__globals__[argument]
    if kind == "default":
        return value.__defaults__[argument]
    if kind == "self":
        return value.__self__
    if kind == "function":
        return value.__func__
    if kind == "engine_key_layout":
        engine, device = value
        role, source, prime_ids, digits, rotation_step = argument
        layout = EvaluationKeyLayout(
            role,
            tuple(source),
            tuple(prime_ids),
            tuple(tuple(rows) for rows in digits),
            rotation_step,
        )
        key = engine.select_key_layout(layout, device=device)
        if key is None:
            raise KeyError(f"no key matching declared layout {layout}")
        return key
    if kind == "engine_key":
        # The engine root pairs the Engine with the execution device.
        engine, device = value
        role, rotation_step, rows, rescale = argument
        return engine._evaluation_key(
            _ROLES[role],
            rotation_step,
            tuple(rows),
            device,
            rescale=rescale,
        )
    raise KeyError(kind)


def _resolve(root: object, path: Sequence[tuple]) -> object:
    value = root
    for step in path:
        value = _step(value, step)
    return value


_OPAQUE = (
    torch.Tensor,
    Engine,
    types.ModuleType,
    type,
    str,
    bytes,
    int,
    float,
    complex,
    bool,
    type(None),
)


def _scan(
    function: Callable[..., object], wanted: set[int], limit: int = 20000
) -> dict[int, list[tuple]]:
    """Find paths from ``function`` to the objects whose ids are ``wanted``.

    The walk is breadth-first over at most ``limit`` containers and paths of at most 8 steps. Visited containers are kept in flat lists with the index of their parent and the step from it, so the walk allocates no per-child records; a path is rebuilt from those lists once it is found.
    """

    found: dict[int, tuple[int, object, object]] = {}
    seen: set[int] = set()
    # Per visited node: the object, its parent's index, its step kind and step key, and its path length.
    nodes: list[object] = [function]
    parents: list[int] = [-1]
    kinds: list[object] = [None]
    keys: list[object] = [None]
    lengths: list[int] = [0]
    position = 0
    visited = 0

    def visit(kind: object, key: object, child: object) -> None:
        identity = id(child)
        if identity in wanted:
            if identity not in found:
                found[identity] = (position, kind, key)
        elif (
            length < 8
            and identity not in seen
            and not isinstance(child, _OPAQUE)
        ):
            nodes.append(child)
            parents.append(position)
            kinds.append(kind)
            keys.append(key)
            lengths.append(length + 1)

    while (
        position < len(nodes) and visited < limit and len(found) < len(wanted)
    ):
        value = nodes[position]
        length = lengths[position]
        if id(value) in seen:
            position += 1
            continue
        seen.add(id(value))
        visited += 1
        if isinstance(value, types.MethodType):
            visit("self", None, value.__self__)
            visit("function", None, value.__func__)
        elif isinstance(value, types.FunctionType):
            code = value.__code__
            for name, cell in zip(code.co_freevars, value.__closure__ or ()):
                try:
                    contents = cell.cell_contents
                except ValueError:
                    continue
                visit("closure", name, contents)
            for index, default in enumerate(value.__defaults__ or ()):
                visit("default", index, default)
            names = set(code.co_names)
            for constant in code.co_consts:
                if isinstance(constant, types.CodeType):
                    names.update(constant.co_names)
            globals_ = value.__globals__
            for name in sorted(names):
                if name in globals_:
                    visit("global", name, globals_[name])
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                visit("index", index, item)
        elif isinstance(value, dict):
            for key, item in value.items():
                visit("key", key, item)
        elif isinstance(attributes := getattr(value, "__dict__", None), dict):
            for name, item in attributes.items():
                visit("attr", name, item)
        position += 1

    def path(index: int, kind: object, key: object) -> list[tuple]:
        steps = [_scan_step(kind, key)]
        while index > 0:
            steps.append(_scan_step(kinds[index], keys[index]))
            index = parents[index]
        return steps[::-1]

    return {identity: path(*location) for identity, location in found.items()}


def _scan_step(kind: object, key: object) -> tuple:
    return (kind,) if kind in ("self", "function") else (kind, key)


class MaterialGuard:
    """Check that a call reaches materials of the bound layouts.

    Materials in ``captured.sources`` are read from the call arguments;
    other materials are located from ``function`` or, for evaluation keys
    that ``engine`` selected from ``engine.keys``, as the key it selects for
    the same role, rotation step and Q basis on ``device``. Materials that are not located stay bound as captured. A
    declared key matches keys of its layout on ``device``, the execution
    device.

    The guard holds weak references to the bound objects and compares them by
    identity: a call that reaches the bound object skips rebinding, and a call
    that reaches another object, including after the bound object was
    released, rebinds it when its layout matches.
    """

    def __init__(
        self,
        captured: CapturedFunction,
        function: Callable[..., object] | None = None,
        engine: Engine | None = None,
        device: torch.device | None = None,
    ) -> None:
        self._entries: list[tuple[str, str, list[tuple], object]] = []
        self._bound: dict[str, weakref.ref] = {}
        self._device = device
        unlocated = {}
        selected = {}

        from fhelium._mlir import ir

        from ._key_policy import _IMPLICIT, _materials

        for op in _materials(captured.module):
            if _IMPLICIT not in op.attributes:
                continue
            symbol = ir.StringAttr(op.attributes["symbol"]).value
            key = cast(KeySwitchKey, captured.materials[symbol])
            role = next(
                (name for name, cls in _ROLES.items() if type(key) is cls),
                None,
            )
            if role is not None:
                q = tuple(i for rows in key.digit_prime_ids for i in rows)
                selected[symbol] = (
                    role,
                    q,
                    key.prime_ids,
                    key.digit_prime_ids,
                    getattr(key, "rotation_step", None),
                )
        for symbol, value in captured.materials.items():
            if symbol in selected:
                self._add(
                    symbol,
                    "engine",
                    [("engine_key_layout", selected[symbol])],
                    value,
                )
                continue
            path = captured.sources.get(symbol)
            if path is not None:
                self._add(symbol, "arguments", list(path), value)
                continue
            key = None if engine is None else _engine_key(engine, value)
            if key is not None:
                self._add(symbol, "engine", [("engine_key", key)], value)
            else:
                unlocated[id(value)] = symbol
        found = (
            {}
            if function is None or not unlocated
            else _scan(function, set(unlocated))
        )
        for identity, path in found.items():
            symbol = unlocated.pop(identity)
            self._add(symbol, "function", path, captured.materials[symbol])
        self.unlocated = tuple(unlocated.values())
        self._roots = {"function": function, "engine": (engine, device)}

    @classmethod
    def at(
        cls,
        locations: Mapping[str, tuple[str, list[tuple]]],
        materials: Mapping[str, object],
        function: Callable[..., object] | None,
        engine: Engine | None,
        device: torch.device | None = None,
    ) -> MaterialGuard:
        """A guard of ``materials`` at known ``locations`` (symbol to root and path), as :attr:`locations` reports them."""

        guard = cls.__new__(cls)
        guard._entries = []
        guard._bound = {}
        guard._device = None
        for symbol, (root, path) in locations.items():
            guard._add(symbol, root, list(path), materials[symbol])
        guard.unlocated = ()
        guard._roots = {"function": function, "engine": (engine, device)}
        return guard

    @property
    def locations(self) -> dict[str, tuple[str, list[tuple]]]:
        """The root (``"arguments"``, ``"function"`` or ``"engine"``) and path of each located material."""

        return {symbol: (root, path) for symbol, root, path, _ in self._entries}

    def resolve(self, arguments: Sequence[object]) -> dict[str, object]:
        """The materials at the guarded locations for a call with ``arguments``."""

        roots = {**self._roots, "arguments": arguments}
        return {
            symbol: _resolve(roots[root], path)
            for symbol, root, path, _ in self._entries
        }

    def _add(self, symbol: str, root: str, path: list[tuple], value: object):
        self._entries.append((symbol, root, path, _layout(value, self._device)))
        self._bound[symbol] = weakref.ref(value)

    @property
    def located(self) -> int:
        return len(self._entries)

    def check(self, arguments: Sequence[object]) -> dict[str, object] | None:
        """Return the replaced materials by symbol, or None when a located material changed layout.

        An empty result means the call reaches every bound material.
        """

        roots = {**self._roots, "arguments": arguments}
        changed: dict[str, object] = {}
        for symbol, root, path, layout in self._entries:
            try:
                value = _resolve(roots[root], path)
            except (
                AttributeError,
                IndexError,
                KeyError,
                TypeError,
                ValueError,
            ):
                return None
            if value is self._bound[symbol]():
                continue
            if _layout(value, self._device) != layout:
                return None
            changed[symbol] = value
        for symbol, value in changed.items():
            self._bound[symbol] = weakref.ref(value)
        return changed


__all__ = ["MaterialGuard", "Path", "Preparation"]

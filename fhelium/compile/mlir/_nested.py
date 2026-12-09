"""Calls of separately compiled functions from a captured function.

A compiled callable that another compiled function calls during capture is recorded as one ``fhelium_ckks.call`` of its own specialization (:class:`NestedCall`), from the facts that the specialization's pass pipeline determines (:class:`Planned`). Linking turns the call into an ``exec.call`` of a declared function whose Runner is the specialization's own planned schedule (:class:`ExternalCallee`): the caller passes the Ciphertext payloads and the constants that vary between call sites, which the specialization's linked recipes identify (:class:`CalleeAbi`), and the Runner supplies the other constants as bound when the specialization was prepared.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from fhelium._mlir import ir

from ._prepare import Preparation

Layout = tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.device]
"""Shape, strides, dtype and device of a Tensor."""


@contextlib.contextmanager
def suspended(engine: Any) -> Generator[None, None, None]:
    """Run ``engine``'s operations and Tensor calls eagerly while a capture of ``engine`` is active on this thread."""
    from torch.utils._python_dispatch import _disable_current_modes

    hooks = engine._capture_hooks
    handler = hooks.handler
    hooks.handler = None
    try:
        with _disable_current_modes():
            yield
    finally:
        hooks.handler = handler


def dependencies(preparation: Preparation) -> dict[str, frozenset[str]]:
    """The material symbols from which each prepared material of ``preparation`` is computed."""
    found: dict[Any, frozenset[str]] = {}
    block = preparation.function.regions[0].blocks[0]
    for op in block.operations:
        if op.name == "func.return":
            return dict(
                zip(
                    preparation.symbols,
                    (found.get(value, frozenset()) for value in op.operands),
                    strict=True,
                )
            )
        sources = (
            frozenset({ir.StringAttr(op.attributes["symbol"]).value})
            if op.name == "fhelium_ckks.material"
            else frozenset().union(
                *(found.get(value, frozenset()) for value in op.operands)
            )
        )
        for result in op.results:
            found[result] = sources
    return {}


def layout(tensor: torch.Tensor) -> Layout:
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


@functools.cache
def _buffer(storage: str, item: Layout) -> str:
    from fhelium.backend.lowering import buffer_type

    shape, stride, dtype, device = item
    with FakeTensorMode():
        sample = torch.empty_strided(shape, stride, dtype=dtype, device=device)
    return buffer_type(storage, sample)


def sample(item: Layout) -> torch.Tensor:
    """A Tensor of layout ``item`` without data, for tracing the fragments that read it."""
    shape, stride, dtype, device = item
    if device.type == "cpu":
        return torch.empty_strided(shape, stride, dtype=dtype)
    with FakeTensorMode():
        return torch.empty_strided(shape, stride, dtype=dtype, device=device)


def _ungraphed(specialization: Any) -> Any:
    """The schedule function of ``specialization`` without CUDA Graph segments."""
    from fhelium.backend.runner import ArtifactFunction

    compiled = specialization.compiled
    if compiled is not None and compiled.schedule is not None:
        return compiled.schedule
    function = specialization.function
    if isinstance(function, ArtifactFunction):
        return ArtifactFunction(function.loaded, function.name)
    return function


def _capture_safe(specialization: Any, function: Any) -> bool:
    module = getattr(function, "_module", None)
    if module is not None:
        return bool(module.native.capture_safe(function._key[0]))
    return bool(getattr(specialization, "capture_safe", False))


class ExternalCallee:
    """The function through which schedules call one specialization.

    ``function`` is the specialization's planned schedule function without Graph segments, whose Tensor inputs are the Ciphertext payloads followed by the constants. ``fixed`` holds the input positions and Tensors of the constants that every call reads; a call passes the other Tensor inputs in order. Callers with a shared arena call one Runner on that Arena (:meth:`shared_runner`), which the native Runner places above the callers' arena buffers; other callers call a Runner with a private arena (:meth:`runner`).
    """

    def __init__(
        self,
        specialization: Any,
        function: Any,
        fixed: Sequence[tuple[int, int]],
        capture_safe: bool,
    ) -> None:
        self.specialization = specialization
        self.function = function
        # (input position, constant index)
        self.fixed = tuple(fixed)
        self.capture_safe = capture_safe
        self._runner: Any = None
        self._shared: dict[int, Any] = {}

    @property
    def schedule(self) -> Any:
        return self.function.schedule

    @property
    def plan(self) -> Any:
        return self.function.plan

    def _schedule(self) -> Any:
        return self.function._schedule()

    def fixed_tensors(self) -> list[torch.Tensor]:
        constants = self.specialization.constants
        return [cast(torch.Tensor, constants[j]) for _, j in self.fixed]

    def _fixed(self, runner: Any) -> Any:
        tensors = self.fixed_tensors()
        if any(tensor.device.type == "meta" for tensor in tensors):
            raise ValueError(
                "a called specialization reads declared keys without data; prepare it with keys of the same layouts first"
            )
        runner.fix_inputs([p for p, _ in self.fixed], tensors)
        return runner

    def runner(self, *, private: bool = True) -> Any:
        if self._runner is None:
            self._runner = self._fixed(self.function.runner(private=True))
        return self._runner

    def shared_runner(self, arena: Any) -> Any:
        """The Runner that callers whose Runners use the shared Arena ``arena`` call."""
        from fhelium.backend.runner import (
            PROFILE_SEGMENTS,
            ArtifactFunction,
            _realize,
        )

        found = self._shared.get(id(arena))
        if found is None or found[0] is not arena:
            function = self.function
            if isinstance(function, ArtifactFunction):
                runner = function.loaded.artifact.runner(
                    function.name, arena, "off", PROFILE_SEGMENTS
                )
            else:
                runner = _realize(
                    function._schedule(),
                    function.materials,
                    function.resources,
                    arena,
                )
            found = self._shared[id(arena)] = (arena, self._fixed(runner))
        return found[1]


def external_callee(
    specialization: Any, varying: Sequence[int]
) -> ExternalCallee:
    """The :class:`ExternalCallee` of ``specialization`` whose callers pass the constants at indices ``varying``; one per specialization and varying set."""
    found = specialization.__dict__.setdefault("_callees", {})
    key = tuple(varying)
    passed = set(key)
    callee = found.get(key)
    if callee is None:
        function = _ungraphed(specialization)
        offset = len(specialization.positions)
        fixed = [
            (offset + j, j)
            for j in range(len(specialization.recipes))
            if j not in passed
        ]
        callee = found[key] = ExternalCallee(
            specialization,
            function,
            fixed,
            _capture_safe(specialization, function),
        )
    return callee


@dataclass(eq=False)
class Planned:
    """The facts of a called specialization that capturing a call of it reads, known after its pass pipeline and before its lowering and link.

    ``positions`` are the call-argument positions of its Ciphertext arguments and ``results`` its result states and output structure. ``located`` maps its materials found in the call arguments to their paths and ``reads`` lists the materials that its schedule reads outside the preparation function. ``preparation`` and ``materials`` are its preparation function and the materials bound when it was captured, from which a call site prepares its own derived materials. ``future`` completes with the resident :class:`~._compile.Specialization` once it is lowered and linked, or with the error of that compilation.
    """

    positions: tuple[int, ...]
    results: Any
    located: dict[str, Any]
    reads: frozenset[str]
    preparation: Preparation | None
    materials: Mapping[str, object]
    future: Future = field(default_factory=Future)

    @functools.cached_property
    def derived(self) -> dict[str, frozenset[str]]:
        """The prepared materials computed from located materials, with those sources."""
        if self.preparation is None:
            return {}
        return {
            output: sources & self.located.keys()
            for output, sources in dependencies(self.preparation).items()
            if not sources.isdisjoint(self.located)
        }

    @functools.cached_property
    def sited(self) -> tuple[str, ...]:
        """The materials that a call site passes: the located materials that the schedule reads, then the derived prepared materials."""
        return (
            *sorted(self.reads & self.located.keys()),
            *sorted(self.derived),
        )

    @property
    def specialization(self) -> Any:
        """The resident specialization, waiting for its compilation."""
        return self.future.result()


@dataclass(frozen=True)
class CalleeAbi:
    """How the linked schedule of a called specialization reads its inputs.

    ``recipes`` are its constant recipes (:attr:`._link.LinkedFunction.constant_sources`), whose order is the order of its constant inputs after the Ciphertext payloads; ``states`` its result states and ``capture_safe`` whether every instruction of its schedule may run in a captured Graph segment. ``digest`` identifies these facts in the trace keys of callers.
    """

    recipes: tuple[tuple[str, object, int], ...]
    states: tuple[Any, ...]
    capture_safe: bool
    digest: str

    @classmethod
    def of(cls, specialization: Any) -> CalleeAbi:
        recipes = tuple(specialization.recipes)
        states = tuple(state for _, state in specialization.results.outputs)
        text = json.dumps(
            [recipes, [repr(state) for state in states]],
            sort_keys=True,
            default=str,
        )
        return cls(
            recipes,
            states,
            _capture_safe(specialization, _ungraphed(specialization)),
            hashlib.sha256(text.encode()).hexdigest(),
        )


@dataclass(frozen=True)
class _Declared:
    """The callee of a schedule linked without the called specialization's Runner, which the loading process binds by name (``extern:<symbol>``)."""

    capture_safe: bool

    def fixed_tensors(self) -> list[torch.Tensor]:
        return []


@dataclass(eq=False)
class NestedCall:
    """One specialization called from a captured function.

    ``symbol`` names the ``fhelium_ckks.call`` callee and the declared ``exec`` function, and ``name`` identifies the called function in messages. The call operands are ``ciphertexts`` Ciphertext values followed by the call site's values of the specialization's ``materials`` (:attr:`Planned.sited`). ``arguments`` and ``results`` are the layouts of the Ciphertext payloads and results, and ``types`` the MLIR types of the Ciphertext operands that the specialization was compiled for. ``planned`` holds the called specialization in the process that captured the call; a compile process receives its ABI as ``declared_abi`` instead.

    Linking resolves the constants that vary between call sites from the ABI (:attr:`varying`): a material of the specialization is read from its operand, and a plaintext table with a varying member is built from the call site's members (:meth:`held` binds the others).
    """

    symbol: str
    name: str
    ciphertexts: int
    materials: tuple[str, ...]
    arguments: tuple[Layout, ...]
    results: tuple[Layout, ...]
    types: tuple[str, ...]
    planned: Planned | None = None
    declared_abi: CalleeAbi | None = None

    @functools.cached_property
    def abi(self) -> CalleeAbi:
        if self.declared_abi is not None:
            return self.declared_abi
        return CalleeAbi.of(self.specialization)

    @property
    def specialization(self) -> Any:
        return cast(Planned, self.planned).specialization

    @functools.cached_property
    def varying(self) -> tuple[int, ...]:
        """The indices of the recipes that each call site passes."""
        sited = set(self.materials)
        return tuple(
            j
            for j, (kind, item, _) in enumerate(self.abi.recipes)
            if (kind == "material" and item in sited)
            or (
                kind == "plaintexts"
                and not sited.isdisjoint(cast(Any, item)["members"])
            )
        )

    @functools.cached_property
    def callee(self) -> Any:
        if self.planned is None:
            return _Declared(self.abi.capture_safe)
        return external_callee(self.specialization, self.varying)

    def detached(self) -> NestedCall:
        """This call with the called specialization's ABI in place of the specialization, for a compile process."""
        return NestedCall(
            self.symbol,
            self.name,
            self.ciphertexts,
            self.materials,
            self.arguments,
            self.results,
            self.types,
            declared_abi=self.abi,
        )

    def held(self) -> dict[str, object]:
        """The members of varying plaintext tables that the specialization binds itself, as the caller's materials ``<symbol>/<member>``."""
        sited = set(self.materials)
        found: dict[str, object] = {}
        for j in self.varying:
            kind, item, _ = self.abi.recipes[j]
            if kind != "plaintexts":
                continue
            for member in cast(Any, item)["members"]:
                if member not in sited:
                    found[f"{self.symbol}/{member}"] = (
                        self.specialization.materials[member]
                    )
        return found

    @property
    def kernel_provenance(self) -> dict[str, Any]:
        if self.planned is None:
            return {}
        return self.specialization.kernel_provenance

    def runner(self) -> Any:
        """The callee Runner that the caller's Runner calls: on the shared Arena of a CUDA device, otherwise with a private arena."""
        from fhelium.backend.runner import shared_arena

        device = self.arguments[0][3] if self.arguments else None
        if device is not None and device.type == "cuda":
            return self.callee.shared_runner(shared_arena(device.index or 0))
        return self.callee.runner()

    def function(self, *inputs: object) -> tuple[object, ...]:
        """Run the specialization on the call's inputs: Ciphertext payloads followed by the varying constants."""
        from fhelium.backend.runner import _index_value

        count = self.ciphertexts
        constants = list(self.specialization.constants)
        for index, value in zip(self.varying, inputs[count:], strict=True):
            constants[index] = value
        function = self.callee.function
        payloads = (*inputs[:count], *constants)
        # The callee's Runner, which schedules call, holds its results until
        # its next call, so they are copied.
        outputs = self.runner().run(
            [payloads[i] for i in function._tensors],
            [_index_value(payloads[i]) for i in function._ints],
            [float(cast(float, payloads[i])) for i in function._floats],
        )
        return tuple(
            outputs[cast(int, item)].clone()
            if kind == "buffer"
            else payloads[cast(int, item)]
            if kind == "input"
            else item
            for kind, item in function.schedule.outputs
        )

    def declaration(self, constants: Sequence[Layout]) -> str:
        """The declaration of the called function whose varying constants have the layouts ``constants``."""
        arguments = ", ".join(
            _buffer("input", item) for item in (*self.arguments, *constants)
        )
        results = ", ".join(_buffer("output", item) for item in self.results)
        safe = (
            " attributes {exec.capture_safe}" if self.abi.capture_safe else ""
        )
        return f"func.func private @{self.symbol}({arguments}) -> ({results}){safe}"


@dataclass(eq=False)
class Derived:
    """Prepared materials of a called specialization that one call site derives from its arguments.

    ``sources`` maps the specialization's material symbols located in the call arguments to the caller's material symbols bound at the call site, and ``outputs`` maps the specialization's prepared materials to the caller's material symbols that hold them for this call site.
    """

    preparation: Preparation
    materials: Mapping[str, object]
    sources: dict[str, str]
    outputs: dict[str, str]

    def run(
        self, engine: Any, materials: Mapping[str, object]
    ) -> dict[str, object]:
        """The caller's derived materials, computed from its bound ``materials``."""
        fresh = self.preparation.run(
            engine,
            {
                **self.materials,
                **{
                    inner: materials[outer]
                    for inner, outer in self.sources.items()
                },
            },
        )
        return {outer: fresh[inner] for inner, outer in self.outputs.items()}


__all__ = [
    "CalleeAbi",
    "Derived",
    "ExternalCallee",
    "NestedCall",
    "Planned",
    "dependencies",
    "external_callee",
    "layout",
    "sample",
    "suspended",
]

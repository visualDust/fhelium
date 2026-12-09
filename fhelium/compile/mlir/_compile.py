"""Compile a Python function over Eager values into a linked Backend program.

:func:`compile_function` captures the function, runs the CKKS pipeline and preparation outlining, executes the preparation function, lowers the entry and its bootstrap callees to RNS/NTT operations, forms fusion regions and links it on the call arguments. Each stage's host time is recorded in :attr:`CompiledFunction.timings`.

:func:`specialize` produces the :class:`Specialization` of one call signature: from the disk cache entry its source key names (without capture), from the entry of its captured module's trace key, or by compiling and storing it (:mod:`._cache`). A specialization runs the planned schedule of the linked function; :meth:`Specialization.update` binds replaced materials and reruns the preparation function when its inputs were replaced or modified.
"""

from __future__ import annotations

import functools
from concurrent.futures import Future
import json
import pickle
import re
import shutil
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from fhelium import knobs
from fhelium._mlir import ir
from fhelium._mlir.dialects import fhelium_ckks
from fhelium.backend.assembly import create_builtin_operation_registry
from fhelium.backend.lowering import mlir_float
from fhelium.backend.implementation import (
    FusionImplementation,
    OperationImplementationRegistry,
)
from fhelium.compile._specialization import CallSignature
from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    ConjugationKey,
    EvaluationKeyRequirements,
    RelinearizationKey,
    RotationKey,
)

from . import _cache
from ._capture import CapturedFunction, capture
from ._ir import ValueState, create_context, key_type
from ._nested import Derived, Planned
from ._link import (
    LinkedFunction,
    _payload,
    _wrap,
    constant_tensors,
    first_call,
    link,
    plaintext_words,
    register_backend,
)
from ._pipeline import (
    KEY_SYMBOL,
    Pipeline,
    check_key_coverage,
    default_pipeline,
    key_uses,
    required_keys,
)
from ._prepare import MaterialGuard, Preparation, _layout, _resolve
from .._requirement import Requirement
from ..target import Target


def default_lowering(
    call: CallSignature | Sequence[object],
    registry: OperationImplementationRegistry | None = None,
    *,
    target: Target | str | None = None,
    requirement: Requirement | None = None,
) -> Pipeline:
    """The lowering stage that :func:`compile_function` and :func:`fhelium.compile.compile` run on the entry and its callees after preparation outlining, for the call ``call`` (a :class:`~fhelium.compile.CallSignature` or the call arguments), the operation implementations ``registry``, the machine model ``target`` and the application requirement ``requirement``.

    ``fhelium-recover-structured-sums`` turns addition trees of plaintext products and of rotations written term by term into ``sum_plaintext_products`` and ``rotation_sum`` operations; lowering omits it when the capture recorded no such terms. ``fhelium-hoist-rotations`` groups rotations of one ciphertext into hoisted ``rotate_many`` operations; its ``residue-bytes`` is the residue size of the Ciphertext arguments and it reads ``device_memory`` from the module's ``fhelium.requirement`` dictionary, using 90% of the Target's device-memory capacity when absent. Without ``target``, the limit applies when the Ciphertext arguments lie on one CUDA device, whose :meth:`~fhelium.compile.target.Target.local` model is the Target, so the limit depends on the device rather than on its allocations at compile time. ``fhelium-lower-ckks-to-rns`` lowers CKKS operations, including key switches, to RNS/NTT operations, ``fhelium-cse`` merges equal RNS operations and tables, and ``fhelium-fuse-rns`` groups those along dataflow into generated-kernel regions within its ``sites`` pass option, which defaults to 72 Montgomery sites per generated kernel. The stage contains ``fhelium-fuse-rns`` only when ``registry`` holds a ``fhelium_rns.fused`` implementation whose ``device_types`` include the type of a Ciphertext argument's device; ``None`` selects the built-in implementations, which fuse with Triton on CUDA devices.
    """
    if isinstance(target, str):
        target = Target.parse(target)
    if isinstance(call, CallSignature):
        found = [
            dict(argument.properties)
            for argument in call.arguments
            if argument.kind == "Ciphertext"
        ]
        dtypes = {
            getattr(torch, str(item["dtype"]).removeprefix("torch."))
            for item in found
        }
        devices = {torch.device(str(item["device"])) for item in found}
    else:
        payloads = [a.data for a in call if isinstance(a, Ciphertext)]
        dtypes = {data.dtype for data in payloads}
        devices = {data.device for data in payloads}
    residue_bytes = torch.empty(
        (), dtype=max(dtypes, key=lambda d: d.itemsize)
    ).element_size()
    options = f"residue-bytes={residue_bytes}"
    if target is None and len(devices) == 1:
        target = local_target(next(iter(devices)))
    if target is not None:
        # Native hoisting and key selection consume this Target field.
        # Record the dependency before a source-cache lookup.
        target.get("memories.device.capacity_bytes")
    if registry is None:
        registry = _builtin_registry()
    # Without a fusion implementation for these devices, link would lower
    # every fused region again operation by operation.
    fused_devices = {
        device_type
        for implementation in registry.implementations
        if "fhelium_rns.fused" in implementation.operations
        for device_type in cast(
            FusionImplementation, implementation
        ).device_types
    }
    fuse = any(device.type in fused_devices for device in devices)
    return Pipeline(
        (
            _RECOVER,
            _GROUP,
            f"func.func(fhelium-hoist-rotations{{{options}}})",
            "func.func(fhelium-lower-ckks-to-rns{key-switches=true})",
            "func.func(fhelium-cse)",
            *(("func.func(fhelium-fuse-rns)",) if fuse else ()),
        )
    )


def local_target(device: torch.device) -> Target | None:
    """The :meth:`~fhelium.compile.target.Target.local` model of a CUDA ``device``, or None for other devices."""
    if device.type != "cuda":
        return None
    index = (
        torch.cuda.current_device() if device.index is None else device.index
    )
    from fhelium import knobs

    return _local_target(index, knobs.calibration, knobs.cache_dir)


@functools.cache
def _local_target(index: int, calibration: Any, cache_dir: Any) -> Target:
    return Target.local(index)


def resolve_target(options: Options, device: torch.device) -> Target | None:
    """The Target of a compilation on ``device``, recording in ``options.extra["target"]`` the values of all its fields and the identity of the cost data it prices with (:func:`fhelium.compile.cost.cost_identity`), which the cache keys digest."""
    target = options.target or local_target(device)
    if "target" not in options.extra:
        if target is None:
            options.extra["target"] = None
        else:
            # The cost package builds on compiled callables.
            from ..cost import cost_identity
            from ..cost._tables import calibration_status, warn_uncalibrated

            warn_uncalibrated(target, device)
            options.extra["calibration"] = calibration_status(target)
            options.extra["target"] = {
                "fields": sorted(
                    (path, value) for path, (value, _) in target.flat().items()
                ),
                "cost": cost_identity(target),
            }
    return target


def _system_spec(target: Target, context: ir.Context) -> ir.Attribute:
    """``target`` as the dictionary of the ``dlti.target_system_spec`` module attribute: one entry per node (``identity``, devices, memories and links) mapping field names to values; fields without a value are omitted."""

    def value(item: object) -> str:
        if isinstance(item, bool):
            return "true" if item else "false"
        if isinstance(item, int):
            return f"{item} : i64"
        if isinstance(item, float):
            return mlir_float(item)
        if isinstance(item, (list, tuple)):
            return "[" + ", ".join(value(entry) for entry in item) + "]"
        return json.dumps(str(item))

    nodes = ", ".join(
        f"{json.dumps(node)} = {{"
        + ", ".join(
            f"{json.dumps(name)} = {value(item)}"
            for name, item in fields.items()
            if item is not None
        )
        + "}"
        for node, fields in target.system_spec().items()
    )
    return ir.Attribute.parse(f"{{{nodes}}}", context)


@functools.cache
def _builtin_registry() -> OperationImplementationRegistry:
    return create_builtin_operation_registry()


_RECOVER = "func.func(fhelium-recover-structured-sums)"
_GROUP = "func.func(fhelium-group-plaintext-operands)"


def _lower(
    captured: CapturedFunction,
    lowering: Pipeline,
    target: Target | None = None,
    *,
    engine: Engine | None = None,
    device: torch.device | None = None,
    requirement: Requirement | None = None,
) -> None:
    """Run ``lowering`` on the module without its preparation function, which the Eager interpreter runs at the CKKS level.

    A capture without term-wise sums skips ``fhelium-recover-structured-sums``, and one that also has no weighted sum of several plaintexts skips ``fhelium-group-plaintext-operands``. ``target`` is written to the module's ``dlti.target_system_spec`` attribute before the passes run.
    """
    if target is not None:
        with captured.context:
            captured.module.operation.attributes["dlti.target_system_spec"] = (
                _system_spec(target, captured.context)
            )
    omitted = set()
    if not captured.termwise:
        omitted.add(_RECOVER)
        if not captured.plaintext_sums:
            omitted.add(_GROUP)
    if not omitted.isdisjoint(lowering.passes):
        lowering = replace(
            lowering,
            passes=tuple(
                entry for entry in lowering.passes if entry not in omitted
            ),
        )
    preparation = captured.preparation
    if preparation is not None:
        preparation.operation.detach_from_parent()
    from ._provider import provider, providing

    try:
        register_backend(captured.context)
        found = (
            provider(captured, engine, device, target)
            if engine is not None and device is not None
            else None
        )
        with providing(captured.context, found):
            Pipeline(lowering.passes, verify=lowering.verify).run(
                captured, target=target, requirement=requirement
            )
    finally:
        if preparation is not None:
            captured.module.body.append(preparation.operation)


@dataclass
class CompiledFunction:
    """A captured function linked to Backend fragments.

    ``materials`` binds the entry's material symbols, including the prepared materials; ``timings`` holds the host seconds of each compilation stage.
    """

    captured: CapturedFunction
    linked: LinkedFunction
    materials: dict[str, object]
    timings: dict[str, float] = field(default_factory=dict)
    schedule: Any = None

    def __call__(self, *arguments: object) -> Any:
        return self.linked(*arguments)


def compile_function(
    function: Callable[..., object],
    engine: Engine,
    arguments: Sequence[object],
    *,
    pipeline: Pipeline | None = None,
    schedule: bool = False,
    lowering: Pipeline | None = None,
    registry: Any = None,
    names: Mapping[int, str] | None = None,
) -> tuple[CompiledFunction, Any]:
    """Compile ``function`` for ``arguments`` and return it with the outputs of its first execution.

    ``pipeline`` replaces the CKKS pipeline that precedes preparation outlining (:func:`default_pipeline`) and ``lowering`` the pipeline that follows it on the entry and its callees (:func:`default_lowering` of ``arguments``). With ``schedule``, the linked program is also instantiated as one ``exec`` function and translated to a Runner schedule. ``registry`` selects the operation implementations (the Engine Backend's by default) and ``names`` gives material symbols by object id.
    """

    start = time.perf_counter()
    captured = capture(function, engine, arguments, names=names)
    timings = {"capture": time.perf_counter() - start}
    return _compile_captured(
        captured,
        engine,
        arguments,
        timings,
        pipeline=pipeline,
        schedule=schedule,
        lowering=lowering,
        registry=registry,
    )


def _run_pipeline(
    captured: CapturedFunction,
    pipeline: Pipeline | None,
    engine: Engine | None = None,
    device: torch.device | None = None,
    target: Target | None = None,
    requirement: Requirement | None = None,
) -> None:
    from ._key_policy import (
        key_planning,
        mark_implicit_keys,
        bind_selected_keys,
        record_key_decisions,
    )
    from ._pipeline import pass_name
    from ._provider import provider, providing

    if target is not None:
        with captured.context:
            captured.module.operation.attributes["dlti.target_system_spec"] = (
                _system_spec(target, captured.context)
            )
    pipeline = pipeline or default_pipeline()
    start = 0
    for index, entry in enumerate(pipeline.passes):
        if pass_name(entry) != "fhelium-select-key-layouts":
            continue
        Pipeline(pipeline.passes[start:index], verify=pipeline.verify).run(
            captured, target=target, requirement=requirement
        )
        found = None
        if engine is not None and device is not None:
            with key_planning(engine, requirement) as declarations:
                _bind_keys(captured, engine, device)
            mark_implicit_keys(captured, declarations)
            found = provider(captured, engine, device, target)
        with providing(captured.context, found):
            Pipeline((entry,), verify=pipeline.verify).run(
                captured, target=target, requirement=requirement
            )
        if engine is not None and device is not None:
            bind_selected_keys(captured, engine, device)
            record_key_decisions(captured)
        start = index + 1
    Pipeline(
        (*pipeline.passes[start:], "fhelium-outline-preparation"),
        verify=pipeline.verify,
    ).run(captured, target=target, requirement=requirement)
    if engine is not None and device is not None:
        with key_planning(engine, requirement) as declarations:
            _bind_keys(captured, engine, device)
        mark_implicit_keys(captured, declarations)
        bind_selected_keys(captured, engine, device)


_ROLES = {
    RelinearizationKey: "relinearization",
    ConjugationKey: "conjugation",
    RotationKey: "rotation",
}


def _bind_keys(
    captured: CapturedFunction, engine: Engine, device: torch.device
) -> None:
    """Bind the key materials that placement introduced for Ciphertext operators to keys selected from ``engine.keys``.

    Placement names them ``relinearization_key``, ``conjugation_key`` and
    ``rotation_key_<step>`` and types them by role alone; each receives the
    key that an Eager operation on ``device`` selects on the earliest chain
    basis among the material's uses (:func:`key_uses`), generated into ``engine.keys``
    when the Engine generates keys, so the source cache locates it among the
    Engine's selected keys. The material then takes the row and digit layout
    of that key, which key-switch lowering requires.
    """

    materials = captured.materials
    placed: dict[str, list[Any]] = {}

    for op in fhelium_ckks.operations(
        captured.module.operation, "fhelium_ckks.material"
    ):
        symbol = ir.StringAttr(op.attributes["symbol"]).value
        if symbol not in materials and KEY_SYMBOL.fullmatch(symbol):
            placed.setdefault(symbol, []).append(op)
    if not placed:
        return
    uses = key_uses(captured)
    for symbol, ops in placed.items():
        found = cast(re.Match, KEY_SYMBOL.fullmatch(symbol))
        role, step = (
            (RotationKey, int(found.group(2)))
            if found.group(2) is not None
            else (
                RelinearizationKey
                if found.group(1)[0] == "r"
                else ConjugationKey,
                None,
            )
        )
        chain = engine.parameters.chain
        rows = max(uses.get(symbol, (chain[-1],)), key=chain.level)
        key = engine._evaluation_key(role, step, rows, device)
        materials[symbol] = key
        type_ = key_type(
            captured.context, _ROLES[role], key.prime_ids, key.digit_prime_ids
        )
        for op in ops:
            op.results[0].set_type(type_)


def _prepared_materials(
    captured: CapturedFunction, engine: Engine
) -> tuple[dict[str, object], Preparation | None]:
    materials = dict(captured.materials)
    preparation = Preparation.of(captured)
    if preparation is not None:
        materials.update(preparation.run(engine, materials))
    return materials, preparation


def _ciphertexts(arguments: Sequence[object]) -> tuple[int, ...]:
    return tuple(
        i for i, a in enumerate(arguments) if isinstance(a, Ciphertext)
    )


def _compile_captured(
    captured: CapturedFunction,
    engine: Engine,
    arguments: Sequence[object],
    timings: dict[str, float],
    *,
    pipeline: Pipeline | None,
    schedule: bool,
    lowering: Pipeline | None,
    registry: Any = None,
    pipelined: list[bytes] | None = None,
    execute: bool = True,
    graph: bool | str = False,
    placed: bool = False,
    lowered: bool = False,
    target: Target | None = None,
    requirement: Requirement | None = None,
    materials: dict[str, object] | None = None,
) -> tuple[CompiledFunction, Any]:
    start = time.perf_counter()
    if not placed:
        _run_pipeline(
            captured,
            pipeline,
            engine,
            next(
                (a.data.device for a in arguments if isinstance(a, Ciphertext)),
                None,
            ),
            target=target,
            requirement=requirement,
        )
        timings["pipeline"] = time.perf_counter() - start
    if pipelined is not None and not pipelined:
        pipelined.append(_cache.bytecode(captured.module))

    if materials is None:
        start = time.perf_counter()
        materials, _ = _prepared_materials(captured, engine)
        timings["prepare"] = time.perf_counter() - start

    start = time.perf_counter()
    if not lowered:
        if lowering is None:
            device = next(
                a.data.device for a in arguments if isinstance(a, Ciphertext)
            )
            target = target or local_target(device)
            lowering = default_lowering(
                arguments,
                registry or engine._dispatcher_for(device).backend.registry,
                target=target,
            )
        _lower(
            captured,
            lowering,
            target,
            engine=engine,
            device=next(
                a.data.device for a in arguments if isinstance(a, Ciphertext)
            ),
            requirement=requirement,
        )
        materials.update(captured.materials)
    if execute and _declared(
        [t for value in materials.values() for t in _payload(value)]
    ):
        raise ValueError(
            "a call cannot run on declared keys; obtain required_keys(), generate or select those layouts, then prepare the call"
        )
    check_key_coverage(captured, key_uses(captured))
    timings["lower"] = time.perf_counter() - start

    start = time.perf_counter()
    ciphertexts = [arguments[i] for i in _ciphertexts(arguments)]
    linked, outputs = link(
        captured,
        engine,
        ciphertexts,
        materials=materials,
        registry=registry,
        execute=execute,
        graph=graph,
    )
    timings["link"] = time.perf_counter() - start
    statistics = linked.statistics
    parts = {
        "link.plan": statistics.plan,
        "link.roots": statistics.roots_time,
        "link.content": statistics.content,
        "link.lower": statistics.lower,
        "link.kernels": statistics.kernels,
        "link.execute": statistics.execute,
    }
    timings.update(parts)
    timings["link.other"] = timings["link"] - sum(parts.values())
    timings["link.tables"] = statistics.tables
    if execute:
        timings["first.build"] = statistics.build
        timings["first.run"] = statistics.run
    compiled = CompiledFunction(captured, linked, materials, timings)
    if schedule:
        start = time.perf_counter()
        compiled.schedule = linked.schedule(captured.context)
        timings["schedule"] = time.perf_counter() - start
    return compiled, None if outputs is None else _separate(outputs)


# --------------------------------------------------------------------------
# Specializations
# --------------------------------------------------------------------------


@dataclass
class _Results:
    """What :func:`._link._wrap` reads to rebuild the output structure."""

    parameters: Any
    outputs: list[tuple[int, ValueState]]
    structure: Any


def _separate(outputs: Any) -> Any:
    """Return the output structure ``outputs`` with each Ciphertext whose storage an earlier output already holds replaced by a copy, so returned values never share storage."""
    seen: set[int] = set()

    def own(item: Any) -> Any:
        if isinstance(item, Ciphertext):
            pointer = item.data.untyped_storage().data_ptr()
            if pointer in seen:
                return item.clone()
            seen.add(pointer)
            return item
        if isinstance(item, (tuple, list)):
            return type(item)(own(entry) for entry in item)
        return item

    return own(outputs)


def _returned(results: _Results, data: Sequence[object]) -> Any:
    """Rebuild the returned structure from the result payloads ``data``."""
    return _separate(_wrap(results, list(data)))  # type: ignore[arg-type]


def _version(tensor: object) -> int | None:
    # Inference Tensors have no version counter; their in-place updates
    # are not observed.
    try:
        return cast(torch.Tensor, tensor)._version
    except (AttributeError, RuntimeError):
        return None


def _copy_into(old: object, new: object, shared: set[int]) -> bool:
    """Write the payload of ``new`` into the storage of ``old`` when both have one layout and ``old`` owns its storage."""
    if type(old) is not type(new) or _layout(old) != _layout(new):
        return False
    olds, news = _payload(old), _payload(new)
    if any(
        not isinstance(o, torch.Tensor)
        or not isinstance(n, torch.Tensor)
        or o.untyped_storage().data_ptr() in shared
        for o, n in zip(olds, news, strict=True)
    ):
        return False
    for o, n in zip(olds, news, strict=True):
        cast(torch.Tensor, o).copy_(cast(torch.Tensor, n))
    return True


def _device_words(words: torch.Tensor, device: torch.device) -> torch.Tensor:
    """``words`` copied to ``device`` on its default stream while the host waits, so the copy is complete for every stream, including one that captures a CUDA Graph."""
    with torch.cuda.stream(torch.cuda.default_stream(device)):
        table = words.to(device)
    return table


def _expired(
    owner: weakref.ref, symbols: dict[int, str], reference: weakref.ref
) -> None:
    symbol = symbols.pop(id(reference), None)
    specialization = owner()
    if symbol is not None and specialization is not None:
        specialization._release(symbol)


class Specialization:
    """One compiled call signature.

    ``function`` is the schedule function that runs; it reads the payloads of the Ciphertext arguments at ``positions`` followed by ``constants``, which ``recipes`` derive from the Backend resources and ``materials``. ``path`` records how it was obtained: ``"compiled"``, ``"trace"`` (disk entry found by trace key) or ``"source"`` (disk entry found by source key, without capture). ``guard`` checks that a call reaches the bound materials and ``compiled`` holds the captured and linked function when the call compiled it. ``timings`` holds the host seconds of its stages; ``calls``, ``rebinds`` and ``refreshes`` count executions, material rebindings and preparation reruns.

    Materials that the guard locates in the call arguments are held through weak references, so the specialization does not extend their lifetime. When such a material is released, the specialization drops its payloads from ``constants`` and, when the preparation function reads it, the prepared materials, which the specialization owns; the next call rebinds the material it passes and reruns preparation before the schedule executes. Materials read from the function's closure, defaults, globals or bound objects, keys selected from the Engine, materials that are not located and prepared materials stay held until they are rebound or the specialization is released.
    """

    def __init__(
        self,
        function: Any,
        constants: Sequence[object],
        recipes: tuple[tuple[str, object, int], ...],
        materials: Mapping[str, Any],
        preparation: Preparation | None,
        guard: MaterialGuard,
        results: _Results,
        path: str,
        positions: tuple[int, ...],
        timings: dict[str, float],
        derived: Sequence[Derived] = (),
        compiled: CompiledFunction | None = None,
        kernel_provenance: dict[str, Any] | None = None,
    ) -> None:
        self.function = function
        self.calibration: dict[str, Any] | None = None
        # Mutable so that releasing or rebinding a material replaces only its
        # own entries.
        self.constants = list(constants)
        self.recipes = recipes
        # The constant indices of each material symbol and plaintext table.
        self._indices: dict[str, list[int]] = {}
        # The plaintext tables by symbol (:func:`._link.plaintext_group`),
        # which keep their addresses when their members are rebound.
        self._groups: dict[str, Mapping[str, Any]] = {}
        self._tables: dict[str, torch.Tensor] = {}
        # The device tables of each plaintext table by their words
        # (:func:`._link.plaintext_words`), one per binding of its members.
        self._bound_tables: dict[str, dict[bytes, torch.Tensor]] = {}
        for index, (kind, item, _) in enumerate(recipes):
            if kind == "material":
                self._indices.setdefault(cast(str, item), []).append(index)
            elif kind == "plaintexts":
                group = cast(Mapping[str, Any], item)
                self._indices.setdefault(group["symbol"], []).append(index)
                self._groups[group["symbol"]] = group
                self._tables[group["symbol"]] = cast(
                    torch.Tensor, self.constants[index]
                )
                self._bound_tables[group["symbol"]] = {}
        self.preparation = preparation
        self.guard = guard
        self.results = results
        self.path = path
        self.positions = positions
        self.timings = timings
        self.calls = 0
        self.rebinds = 0
        self.refreshes = 0
        # Where a compiled specialization was lowered and linked:
        # "subprocess", "background" or "foreground"; None for a cache load.
        self.compiled_in: str | None = None
        # Why a specialization compiled aside did not compile in the compile
        # process.
        self.fallback_reason: str | None = None
        # The facts that a capture of a call of this specialization reads.
        self.planned: Planned | None = None
        arguments = frozenset(
            symbol
            for symbol, (root, _) in guard.locations.items()
            if root == "arguments"
        )
        self._arguments = arguments
        # The symbols of the argument material references by reference
        # identity, read by their one shared release callback.
        self._symbols: dict[int, str] = {}
        self._expired = functools.partial(
            _expired, weakref.ref(self), self._symbols
        )
        self._held = {
            symbol: value
            for symbol, value in materials.items()
            if symbol not in arguments
        }
        self._weak = {
            symbol: self._reference(symbol, materials[symbol])
            for symbol in arguments
        }
        # The captured and linked function when the call compiled it. Its
        # bindings follow the specialization's, so it holds argument
        # materials no longer than the specialization does.
        self.compiled = compiled
        self._kernel_provenance = kernel_provenance
        if compiled is not None:
            # The linked function's constants are the schedule's constant
            # arguments in slot order.
            self._slots = sorted(compiled.linked.initial)
            compiled.linked.constants = self.constants
            compiled.materials = self._held
            for symbol in arguments:
                compiled.captured.materials.pop(symbol, None)
        # Prepared materials of called specializations that call sites derive from their arguments; the specialization owns them like its own prepared materials.
        self.derived = tuple(derived)
        # Whether every instruction of the schedule may run in a captured Graph segment, for a specialization loaded from the cache.
        self.capture_safe = False
        read = set() if preparation is None else set(preparation.inputs)
        for item in self.derived:
            read.update(item.sources.values())
        self._inputs = tuple(sorted(read & materials.keys()))
        self._versions = self._input_versions()
        self._declared = _declared(constants)

    @property
    def kernel_provenance(self) -> dict[str, Any]:
        """Source operations and direct device launches of this specialization.

        ``entries`` lists program entries in execution order, each with its
        operation and ordered members (operation name and the MLIR
        locations of its source operations).
        ``kernels`` maps a device kernel symbol to all its ``entry`` and
        ``launch`` indices. Entry indices are local to this specialization;
        launch indices count the entry's direct kernel launches. Native
        operators retain their source entries; a profiler observes their
        internal kernels. The table also survives disk-cache loads.
        """
        if self._kernel_provenance is None:
            self._kernel_provenance = cast(
                CompiledFunction, self.compiled
            ).linked.kernel_provenance
        return self._kernel_provenance

    @property
    def materials(self) -> dict[str, Any]:
        """The bound materials by symbol, including the prepared materials."""
        return {
            **self._held,
            **{symbol: ref() for symbol, ref in self._weak.items()},
        }

    def _reference(self, symbol: str, value: object) -> weakref.ref:
        reference = weakref.ref(value, self._expired)
        self._symbols[id(reference)] = symbol
        return reference

    def _input_versions(self) -> tuple[int | None, ...]:
        held, weak = self._held, self._weak
        return tuple(
            _version(tensor)
            for symbol in self._inputs
            for tensor in _payload(
                held[symbol] if symbol in held else weak[symbol]()
            )
        )

    def _release(self, symbol: str) -> None:
        """Drop the payloads of the released argument material ``symbol`` and the prepared materials derived from it."""
        del self._weak[symbol]
        released = {symbol}
        preparation = self.preparation
        if preparation is not None and symbol in preparation.inputs:
            released.update(preparation.symbols)
        for item in self.derived:
            if symbol in item.sources.values():
                released.update(item.outputs.values())
        # Tables that list released materials hold their freed addresses.
        released.update(
            name
            for name, group in self._groups.items()
            if not released.isdisjoint(group["members"])
        )
        for item in released:
            self._held.pop(item, None)
            self._bound_tables.get(item, {}).clear()
        if self.compiled is not None:
            for item in released:
                self.compiled.captured.materials.pop(item, None)
        self._assign({item: None for item in released})
        if self._declared:
            self._declared = _declared(self.constants)

    def _assign(
        self, payloads: Mapping[str, tuple[object, ...] | None]
    ) -> None:
        """Set the constants of each material in ``payloads`` to its payload Tensors, or to None.

        The cost is proportional to the constants of these materials, so a layer that releases or rebinds its materials one by one does not rewrite the constants of the others.
        """
        constants, recipes = self.constants, self.recipes
        initial = (
            None if self.compiled is None else self.compiled.linked.initial
        )
        for symbol, payload in payloads.items():
            for index in self._indices.get(symbol, ()):
                value = None if payload is None else payload[recipes[index][2]]
                constants[index] = value
                if initial is not None:
                    initial[self._slots[index]] = value

    def update(
        self,
        engine: Engine,
        changed: Mapping[str, object] = {},
        *,
        force: bool = False,
    ) -> None:
        """Bind the replaced materials ``changed`` and rerun preparation when it reads a replaced or modified material, or with ``force``.

        Prepared results of the previous layouts are written into the storage of the bound prepared materials, so the schedule reads them at unchanged addresses; prepared materials that share storage with input materials, and prepared materials released with their inputs, are rebound instead.
        """
        held, weak, symbols = self._held, self._weak, self._symbols
        previous: list[object] = []
        touched = set(changed)
        if changed:
            self.rebinds += 1
            for symbol, value in changed.items():
                if symbol in self._arguments:
                    old = weak.get(symbol)
                    if old is not None:
                        symbols.pop(id(old), None)
                        previous.append(old())
                    weak[symbol] = self._reference(symbol, value)
                else:
                    previous.append(held.get(symbol))
                    held[symbol] = value
            if self.compiled is not None:
                # The captured bindings report the bound materials, so replaced ones are released.
                captured = self.compiled.captured.materials
                captured.update(
                    (symbol, value)
                    for symbol, value in changed.items()
                    if symbol in captured
                )
        preparation = self.preparation
        versions = self._input_versions()
        if self.derived and (versions != self._versions or force):
            rerun = self.derived
        else:
            rerun = tuple(
                item
                for item in self.derived
                if not touched.isdisjoint(item.sources.values())
            )
        if rerun:
            materials = self.materials
        for item in rerun:
            fresh = item.run(engine, materials)
            shared = _storages(previous) | {
                tensor.untyped_storage().data_ptr()
                for symbol in item.sources.values()
                for tensor in _payload(materials[symbol])
                if isinstance(tensor, torch.Tensor)
            }
            for symbol, value in fresh.items():
                old = held.get(symbol)
                if old is None or not _copy_into(old, value, shared):
                    held[symbol] = value
                    materials[symbol] = value
                    touched.add(symbol)
        if rerun:
            self.refreshes += 1
        if preparation is None:
            self._versions = versions
        else:
            if (
                force
                or versions != self._versions
                or not preparation.inputs.isdisjoint(changed)
            ):
                materials = self.materials
                fresh = preparation.run(engine, materials)
                shared = _storages(previous) | {
                    tensor.untyped_storage().data_ptr()
                    for symbol, value in materials.items()
                    if symbol not in fresh
                    for tensor in _payload(value)
                    if isinstance(tensor, torch.Tensor)
                }
                for symbol, value in fresh.items():
                    old = held.get(symbol)
                    if old is None or not _copy_into(old, value, shared):
                        held[symbol] = value
                        touched.add(symbol)
                self.refreshes += 1
            self._versions = versions
        if self._groups:
            # Tables of rebound members, or released with one, are rewritten
            # at their addresses, which captured Graphs keep reading, by a
            # device copy from the table of the binding.
            constants, indices = self.constants, self._indices
            materials = self.materials
            for name, group in self._groups.items():
                if touched.isdisjoint(group["members"]) and (
                    constants[indices[name][0]] is not None
                ):
                    continue
                table = self._tables[name]
                words = plaintext_words(group, materials)
                bound = self._bound_tables[name]
                key = words.numpy().tobytes()
                found = bound.get(key)
                if found is None:
                    found = bound[key] = _device_words(words, table.device)
                found.record_stream(torch.cuda.current_stream(table.device))
                table.copy_(found)
                touched.add(name)
        if touched:
            tables = self._tables
            self._assign(
                {
                    symbol: (tables[symbol],)
                    if symbol in tables
                    else _payload(
                        held[symbol] if symbol in held else self._weak[symbol]()
                    )
                    for symbol in touched
                    if symbol in self._indices
                }
            )
            self._declared = _declared(self.constants)

    def run(self, arguments: Sequence[object]) -> Any:
        if self._declared:
            raise ValueError(
                "the specialization reads declared keys without data; bind keys of the same layouts in the call first"
            )
        payloads = [cast(Ciphertext, arguments[i]).data for i in self.positions]
        data = self.function(*payloads, *self.constants)
        self.calls += 1
        return _returned(self.results, data)


def ready_categories(timings: Mapping[str, float]) -> dict[str, float]:
    """Split the preparation seconds of a specialization into ready-time categories.

    ``ready`` sums the top-level stages of ``timings``. ``remote`` measures the compile-process call; its child stages use the ``remote.`` prefix. ``data`` is the preparation program that derives prepared materials (``prepare``), the operation tables of the local or remote link (``link.tables`` and ``remote.link.tables``) and the binding of stored constants (``constants``); ``environment`` constructs the Runner of the first call (``first.build``); ``compute`` is its execution (``first.run``); ``guard`` constructs the MaterialGuard. ``compile`` holds the remaining stages: source identification, capture, cache lookup and store, the pass pipeline, lowering, the rest of the link, schedule translation and planning.
    """
    ready = sum(v for k, v in timings.items() if "." not in k)
    parts = {
        "data": timings.get("prepare", 0.0)
        + timings.get("link.tables", 0.0)
        + timings.get("remote.link.tables", 0.0)
        + timings.get("constants", 0.0),
        "environment": timings.get("first.build", 0.0),
        "compute": timings.get("first.run", 0.0),
        "guard": timings.get("guard", 0.0),
    }
    return {"ready": ready, "compile": ready - sum(parts.values()), **parts}


def _storages(values: Sequence[object]) -> set[int]:
    """The storage addresses of the payloads of ``values``, which prepared views such as batch items may share."""
    return {
        tensor.untyped_storage().data_ptr()
        for value in values
        if value is not None
        for tensor in _payload(value)
        if isinstance(tensor, torch.Tensor)
    }


def _declared(constants: Sequence[object]) -> bool:
    """Whether a constant is the ``meta`` data of a declared key."""
    return any(
        isinstance(tensor, torch.Tensor) and tensor.device.type == "meta"
        for tensor in constants
    )


def _locations(
    guard: MaterialGuard, materials: Mapping[str, object], device: torch.device
) -> dict[str, tuple[str, list]] | None:
    """Material locations with their layouts, relative to execution device ``device`` (:func:`._cache.relative`), for the source-key path, or None when a material is not located or a path is not JSON."""
    if guard.unlocated:
        return None
    locations = {
        symbol: (
            root,
            [
                *path,
                (
                    "layout",
                    _cache.relative(repr(_layout(materials[symbol])), device),
                ),
            ],
        )
        for symbol, (root, path) in guard.locations.items()
    }
    try:
        json.dumps(locations)
    except TypeError:
        return None
    return locations


@dataclass
class Options:
    """The compilation options of a specialization.

    ``key`` holds the options that the cache keys digest, with ``extra`` entries such as the identity of ``registry``, which selects the operation implementations, and the pipelines with Python passes replaced by their source identities; ``names`` gives material symbols by object id and ``root`` is the object from which the material guard locates materials.
    """

    pipeline: Pipeline | None
    graph: bool | str
    registry: Any
    names: Mapping[int, str]
    root: object
    cache: _cache.DiskCache | None
    lowering: Pipeline | None = None
    target: Target | None = None
    requirement: Requirement | None = None
    provision_keys: Callable[[CapturedFunction, torch.device], None] | None = (
        None
    )
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def key(self) -> dict[str, object]:
        return {
            "pipeline": None
            if self.pipeline is None
            else [
                entry if isinstance(entry, str) else None
                for entry in self.pipeline.passes
            ],
            "lowering": None
            if self.lowering is None
            else [
                entry if isinstance(entry, str) else None
                for entry in self.lowering.passes
            ],
            **self.extra,
            "graph": self.graph,
            "requirement": dict(self.requirement or Requirement()),
            "names": sorted(self.names.values()),
        }


def _graphed(function: Any, graph: bool | str, device: torch.device) -> Any:
    if not graph or device.type != "cuda":
        return function
    return function.graphed(None, adaptive=graph == "auto")


@dataclass
class Lowered:
    """A call's program after the pass pipeline and lowering, before linking.

    ``program`` is the bytecode of the module after placement, which :func:`specialize` compares with that of a later call; ``requirements`` are the evaluation keys of its key switches (:func:`required_keys`) and ``timings`` the host seconds of its stages.
    """

    captured: CapturedFunction
    program: bytes
    requirements: EvaluationKeyRequirements
    timings: dict[str, float]


def _capture_planned(
    function, engine, arguments, options, target, *, nested=True
):
    """Capture with the compilation's automatic linear planning policy."""
    from fhelium.algorithms.linear._planning import planning

    from .._linear_policy import LinearPolicy
    from ._key_policy import key_planning, mark_implicit_keys

    like = next(a for a in arguments if isinstance(a, Ciphertext))
    policy = LinearPolicy(engine, like, target, options.requirement)
    with (
        planning(policy),
        key_planning(engine, options.requirement) as declarations,
    ):
        captured = capture(
            function, engine, arguments, names=options.names, nested=nested
        )
    mark_implicit_keys(captured, declarations)
    if policy.selections:
        from ._ir import attribute as _attr

        with captured.context:
            captured.module.operation.attributes[
                "fhelium.strategy.linear_plans"
            ] = _attr(policy.selections)
    return captured


def lower(
    function: Callable[..., object],
    engine: Engine,
    arguments: Sequence[object],
    options: Options,
    *,
    nested: bool = True,
) -> Lowered:
    """Capture ``function`` for ``arguments``, run the pass pipeline and the lowering of :func:`specialize` and read the evaluation keys of the lowered program.

    With ``nested=False`` the compiled callables that ``function`` calls are captured inline (:func:`capture`), so their key switches are part of the lowered program.

    Keys missing from ``engine.keys`` are declared without data for the Q basis of the operation that selects them (:meth:`fhelium.eager.Engine.declare_key`), the layout that :meth:`fhelium.eager.Engine.create_keys` generates for that basis; nothing is generated or executed.
    """
    timings: dict[str, float] = {}
    device = next(a.data.device for a in arguments if isinstance(a, Ciphertext))
    target = resolve_target(options, device)
    with engine._declaring_keys():
        start = time.perf_counter()
        captured = _capture_planned(
            function, engine, arguments, options, target, nested=nested
        )
        timings["capture"] = time.perf_counter() - start
        start = time.perf_counter()
        _run_pipeline(
            captured,
            options.pipeline,
            engine,
            device,
            target,
            options.requirement,
        )
        program = _cache.bytecode(captured.module)
        timings["pipeline"] = time.perf_counter() - start
    start = time.perf_counter()
    target = resolve_target(options, device)
    _lower(
        captured,
        options.lowering
        or default_lowering(
            arguments,
            options.registry or engine._dispatcher_for(device).backend.registry,
            target=target,
            requirement=options.requirement,
        ),
        target,
        engine=engine,
        device=device,
        requirement=options.requirement,
    )
    timings["lower"] = time.perf_counter() - start
    start = time.perf_counter()
    requirements = required_keys(captured)
    timings["requirements"] = time.perf_counter() - start
    # The lowered module is reused by a later compilation, which binds its own materials.
    captured.materials.clear()
    return Lowered(captured, program, requirements, timings)


def specialize(
    function: Callable[..., object],
    engine: Engine,
    arguments: Sequence[object],
    options: Options,
    *,
    source: str | None = None,
    execute: bool = True,
    lowered: Lowered | None = None,
) -> tuple[Specialization, Any]:
    """Return the specialization of ``function`` for ``arguments`` and, with ``execute``, the outputs of its first execution (otherwise None).

    ``source`` is the source key of the call (:func:`._cache.source_key`), or None when the source is not identified before capture. Keys declared without data (:meth:`fhelium.eager.Engine.declare_key`) compile only without ``execute``; a later call binds keys of their layouts. ``lowered`` is a lowering of an earlier call (:func:`lower`); when this call's program after placement equals the one it lowered, its lowered module replaces the lowering stage.
    """
    found, rest = begin_specialize(
        function,
        engine,
        arguments,
        options,
        source=source,
        execute=execute,
        lowered=lowered,
    )
    return found if rest is None else rest()[1]()


def begin_specialize(
    function: Callable[..., object],
    engine: Engine,
    arguments: Sequence[object],
    options: Options,
    *,
    source: str | None = None,
    execute: bool = True,
    lowered: Lowered | None = None,
) -> tuple[Any, Callable[..., tuple[Planned, Callable[..., Any]]] | None]:
    """Run the stages of :func:`specialize` that execute the source function: return its result when the source key finds a cached specialization, and otherwise None with a function that compiles the captured program as :func:`specialize` does.

    The returned function runs the pass pipeline and returns the :class:`~._nested.Planned` facts of the specialization with the function that finishes it (:func:`_specialize_captured`). Neither runs Python code of ``function``, and both may run on another thread; they read the Torch execution modes and the CUDA stream of the thread that calls them. Called with ``remote=True``, the finishing function lowers and links the program in the compile process (:mod:`._process`) when the specialization qualifies (:func:`_remote_request`).
    """
    timings: dict[str, float] = {}
    positions = _ciphertexts(arguments)
    device = cast(Ciphertext, arguments[positions[0]]).data.device
    resources = engine._dispatcher_for(device).device_resources
    cache = options.cache
    if cache is not None and source is not None:
        found = _from_source(
            source,
            engine,
            arguments,
            positions,
            device,
            resources,
            options,
            timings,
            execute,
        )
        if found is not None:
            return found, None

    start = time.perf_counter()
    target = resolve_target(options, device)
    captured = _capture_planned(function, engine, arguments, options, target)
    timings["capture"] = time.perf_counter() - start
    return None, functools.partial(
        _specialize_captured,
        captured,
        engine,
        arguments,
        options,
        timings,
        positions,
        device,
        resources,
        source,
        execute,
        lowered,
    )


def _planned(
    captured: CapturedFunction,
    positions: tuple[int, ...],
    located: Mapping[str, Any],
) -> Planned:
    """The :class:`~._nested.Planned` facts of ``captured`` after its pass pipeline, whose materials ``located`` are found in the call arguments."""
    from ._ir import value_state

    function = captured.function
    states = [
        value_state(t)
        for t in ir.FunctionType(
            ir.TypeAttr(function.attributes["function_type"]).value
        ).results
    ]
    preparation = Preparation.of(captured)
    skipped = (
        None
        if preparation is None
        else ir.StringAttr(preparation.function.attributes["sym_name"]).value
    )
    reads: set[str] = set()

    for function in captured.module.body.operations:
        if ir.StringAttr(function.attributes["sym_name"]).value != skipped:
            reads.update(
                ir.StringAttr(op.attributes["symbol"]).value
                for op in fhelium_ckks.operations(
                    function.operation, "fhelium_ckks.material"
                )
            )
    return Planned(
        positions,
        _Results(
            captured.parameters, list(enumerate(states)), captured.outputs
        ),
        {s: p for s, p in located.items() if s in captured.materials},
        frozenset(reads),
        preparation,
        captured.materials,
    )


def _specialize_captured(
    captured: CapturedFunction,
    engine: Engine,
    arguments: Sequence[object],
    options: Options,
    timings: dict[str, float],
    positions: tuple[int, ...],
    device: torch.device,
    resources: Any,
    source: str | None,
    execute: bool,
    lowered: Lowered | None,
    *,
    remote: bool = False,
) -> tuple[Planned, Callable[..., tuple[Specialization, Any]]]:
    """Run the pass pipeline of ``captured`` and return its :class:`~._nested.Planned` facts with the function that finishes the specialization: it loads the entry of the trace key or lowers, links and stores the program, in the compile process with ``remote``.

    The finishing function first waits for the specializations that ``captured`` calls. With ``copy=True`` it compiles a copy of the module in a new MLIR context, so a capture may run the preparation function of the Planned facts on another thread meanwhile.
    """
    if remote and device.type == "cuda":
        from . import _process

        # The compile process starts while the pass pipeline runs.
        _process.start()
    reused = False
    target = resolve_target(options, device)
    lowering = options.lowering or default_lowering(
        arguments,
        options.registry or engine._dispatcher_for(device).backend.registry,
        target=target,
        requirement=options.requirement,
    )
    # The trace key and the Planned facts read the module after placement,
    # whose key materials carry the layouts of the keys bound to them.
    start = time.perf_counter()
    _run_pipeline(
        captured,
        options.pipeline,
        engine,
        device,
        target,
        options.requirement,
    )
    program = _cache.bytecode(captured.module)
    timings["pipeline"] = time.perf_counter() - start
    planned = _planned(captured, positions, captured.sources)
    if lowered is not None and lowered.program == program:
        # Equal programs bind materials of equal symbols and layouts.
        captured.context = lowered.captured.context
        captured.module = lowered.captured.module
        from ._key_policy import bind_selected_keys

        bind_selected_keys(captured, engine, device)
        reused = True
    if options.provision_keys is not None:
        start = time.perf_counter()
        options.provision_keys(captured, device)
        from ._key_policy import bind_selected_keys

        bind_selected_keys(captured, engine, device)
        timings["keys"] = time.perf_counter() - start

    def finish(*, copy: bool = False) -> tuple[Specialization, Any]:
        work = captured
        if copy:
            context = create_context()
            with context:
                module = ir.Module.parse(_cache.bytecode(captured.module))
            work = replace(
                captured,
                context=context,
                module=module,
                materials=dict(captured.materials),
            )
        try:
            result = _finish_specialization(
                work,
                engine,
                arguments,
                options,
                timings,
                positions,
                device,
                resources,
                source,
                execute,
                lowered,
                reused,
                program,
                lowering,
                target,
                remote,
            )
        except BaseException as error:
            planned.future.set_exception(error)
            raise
        result[0].planned = planned
        planned.future.set_result(result[0])
        return result

    return planned, finish


def _finish_specialization(
    captured: CapturedFunction,
    engine: Engine,
    arguments: Sequence[object],
    options: Options,
    timings: dict[str, float],
    positions: tuple[int, ...],
    device: torch.device,
    resources: Any,
    source: str | None,
    execute: bool,
    lowered: Lowered | None,
    reused: bool,
    program: bytes,
    lowering: Pipeline,
    target: Target | None,
    remote: bool,
) -> tuple[Specialization, Any]:
    cache = options.cache
    trace_key = None
    key = {
        **options.key,
        # The lowering, including the hoisting memory limit, and the Target and Requirement fields it reads select the entry.
        "lowering": [
            entry if isinstance(entry, str) else None
            for entry in lowering.passes
        ],
    }
    if captured.calls:
        start = time.perf_counter()
        for call in captured.calls.values():
            call.planned.future.result()
        timings["callees"] = time.perf_counter() - start
        for call in captured.calls.values():
            captured.materials.update(call.held())
        # The schedule reads the constants of the called schedules by their
        # recipes, so the entry is selected with them.
        key["callees"] = {
            symbol: call.abi.digest for symbol, call in captured.calls.items()
        }
    if cache is not None:
        start = time.perf_counter()
        trace_key = _cache.trace_key(
            program, arguments, captured.materials, key, device
        )
        entry = cache.load(
            trace_key, device, graphs=_graph_mode(options, device)
        )
        timings["cache_load"] = time.perf_counter() - start
        if entry is not None:
            start = time.perf_counter()
            materials, preparation = _prepared_materials(captured, engine)
            timings["prepare"] = time.perf_counter() - start
            guard = _guard(captured, options, engine, device, timings)
            if (
                source is not None
                and not guard.unlocated
                and not captured.calls
            ):
                cache.alias(source, trace_key)
            return _loaded(
                entry,
                engine,
                materials,
                preparation,
                guard,
                resources,
                arguments,
                positions,
                timings,
                "trace",
                execute,
                captured,
            )

    reason = None
    if remote:
        found = _compile_remote(
            captured,
            engine,
            arguments,
            options,
            timings,
            positions,
            device,
            resources,
            source,
            trace_key,
            program,
            lowering,
            target,
            lowered,
        )
        if not isinstance(found, str):
            found[0].compiled_in = "subprocess"
            return found
        reason = found
        logger = knobs.logger("compile")
        if logger is not None:
            logger.info(
                "%s compiles in this process: %s", captured.name, reason
            )
    compiled, outputs = _compile_captured(
        captured,
        engine,
        arguments,
        timings,
        pipeline=options.pipeline,
        schedule=True,
        lowering=lowering,
        registry=options.registry,
        execute=execute,
        graph=_graph_mode(options, device),
        placed=True,
        lowered=reused,
        target=target,
        requirement=options.requirement,
    )
    linked = compiled.linked
    # Later schedules read only the layouts of the first call's arguments.
    linked.samples = _layouts(linked.samples)
    scheduled = _graphed(compiled.schedule, options.graph, device)
    guard = _guard(compiled.captured, options, engine, device, timings)
    materials = compiled.materials
    specialization = Specialization(
        scheduled,
        linked.constants,
        linked.constant_sources,
        materials,
        Preparation.of(compiled.captured),
        guard,
        _Results(linked.parameters, list(linked.outputs), linked.structure),
        "compiled",
        positions,
        timings,
        derived=compiled.captured.derived,
        compiled=compiled,
    )
    specialization.compiled_in = "background" if remote else "foreground"
    specialization.fallback_reason = reason
    if cache is not None and trace_key is not None:
        start = time.perf_counter()
        locations = _locations(guard, materials, device)
        cache.store(
            trace_key,
            scheduled,
            device=device,
            program=program,
            recipes=linked.constant_sources,
            states=[state for _, state in linked.outputs],
            structure=linked.structure,
            locations=locations,
            kernel_provenance=specialization.kernel_provenance,
        )
        # A caller of other compiled functions is found by its trace key, so
        # their specializations are selected and bound on each load.
        if (
            source is not None
            and locations is not None
            and not compiled.captured.calls
        ):
            cache.alias(source, trace_key)
        timings["store"] = time.perf_counter() - start
    return specialization, outputs


def _compile_remote(
    captured: CapturedFunction,
    engine: Engine,
    arguments: Sequence[object],
    options: Options,
    timings: dict[str, float],
    positions: tuple[int, ...],
    device: torch.device,
    resources: Any,
    source: str | None,
    trace_key: str | None,
    program: bytes,
    lowering: Pipeline,
    target: Target | None,
    lowered: Lowered | None,
) -> tuple[Specialization, Any] | str:
    """Lower, link and store the placed program of ``captured`` in the compile process and load the stored entry, or return why the specialization compiles in this process: it runs on a CPU device, reuses an earlier lowering or selects an operation-implementation registry, its request does not pickle (:func:`_remote_request`), its schedule cannot be stored or the compile process exited. Preparation and key binding read this process's Engine, so materials are prepared here and only their layouts are sent; a call of another specialization is sent with that specialization's ABI (:meth:`~._nested.NestedCall.detached`), whose Runner the loaded entry calls."""
    from . import _process

    if device.type != "cuda":
        return "it runs on a CPU device"
    if lowered is not None:
        return "it reuses an earlier lowering"
    if options.registry is not None:
        return "it selects an operation-implementation registry"
    start = time.perf_counter()
    materials, preparation = _prepared_materials(captured, engine)
    timings["prepare"] = time.perf_counter() - start
    guard = _guard(captured, options, engine, device, timings)
    locations = _locations(guard, materials, device)
    cache = options.cache
    directory = (
        tempfile.mkdtemp(prefix="fhelium-compile-")
        if cache is None
        else str(cache.directory)
    )
    key = trace_key or uuid.uuid4().hex
    request = _remote_request(
        captured,
        engine,
        arguments,
        options,
        device,
        program,
        lowering,
        target,
        materials,
        locations,
        directory,
        key,
    )
    try:
        if isinstance(request, str):
            return request
        start = time.perf_counter()
        try:
            reply = _process.compile(request)
        except _process.ProcessExit as error:
            return str(error)
        timings.update(
            {
                f"remote.{name}": value
                for name, value in reply["timings"].items()
            }
        )
        timings["remote"] = time.perf_counter() - start
        if not reply["stored"]:
            return "its schedule cannot be stored"
        start = time.perf_counter()
        entry = _cache.DiskCache(directory).load(
            key, device, graphs=_graph_mode(options, device)
        )
        timings["cache_load"] = time.perf_counter() - start
    finally:
        if cache is None:
            shutil.rmtree(directory, ignore_errors=True)
    if (
        cache is not None
        and source is not None
        and locations is not None
        and not captured.calls
    ):
        cache.alias(source, key)
    return _loaded(
        cast(_cache.Entry, entry),
        engine,
        materials,
        preparation,
        guard,
        resources,
        arguments,
        positions,
        timings,
        "compiled",
        False,
        captured,
    )


def _remote_request(
    captured: CapturedFunction,
    engine: Engine,
    arguments: Sequence[object],
    options: Options,
    device: torch.device,
    program: bytes,
    lowering: Pipeline,
    target: Target | None,
    materials: dict[str, object],
    locations: Any,
    directory: str,
    key: str,
) -> bytes | str:
    """The pickled request of :func:`compile_request` for ``captured``, or why it does not pickle, such as a Python pass defined in a function or a process-group resource."""
    from ._process import layouts

    try:
        # One conversion, so that a material in both dictionaries becomes one
        # meta value and pickles once.
        captured_materials, ciphertexts, prepared = layouts(
            (
                captured.materials,
                [arguments[i] for i in _ciphertexts(arguments)],
                materials,
            )
        )
        return pickle.dumps(
            {
                "device": str(device),
                "knobs": {
                    name: getattr(knobs, name)
                    for name in (
                        "cache_dir",
                        "calibration",
                        "compile_workers",
                        "compile_priority",
                    )
                },
                "engine": {
                    "parameters": engine.parameters,
                    "ntt_backend": engine._ntt_backend,
                    "rns_dtype": engine.dtype,
                    "expand_keys": engine._expand_keys,
                },
                "program": program,
                "captured": {
                    "parameters": captured.parameters,
                    "materials": captured_materials,
                    "outputs": captured.outputs,
                    "name": captured.name,
                    "arguments": captured.arguments,
                    "sources": captured.sources,
                    "units": captured.units,
                    "termwise": captured.termwise,
                    "plaintext_sums": captured.plaintext_sums,
                    "calls": {
                        symbol: call.detached()
                        for symbol, call in captured.calls.items()
                    },
                },
                "arguments": ciphertexts,
                "materials": prepared,
                "lowering": lowering,
                "target": None if target is None else target.dumps(),
                "requirement": options.requirement,
                "graph": _graph_mode(options, device),
                "locations": locations,
                "directory": directory,
                "key": key,
            }
        )
    except Exception as error:
        return f"its options or materials do not pickle ({error})"


def compile_request(request: bytes) -> dict[str, Any]:
    """Lower, link and store one specialization in the compile process (:mod:`._process`) and return its stage timings and whether the entry was stored.

    ``request`` is pickled by :func:`_remote_request`: the placed program, the materials and Ciphertext arguments as layouts on the ``meta`` device, and the options. Linking reads only the layouts of the materials, as for declared keys, and of the arguments, which become uninitialized Tensors on the execution device.
    """
    fields = pickle.loads(request)
    # Callers whose programs agree send requests of one trace key; the later
    # ones wait for the first to store the entry.
    entry = (fields["directory"], fields["key"])
    with _requests_lock:
        first = entry not in _requests
        future = _requests.setdefault(entry, Future())
    if not first:
        return {"timings": {}, "stored": future.result()}
    try:
        reply = _compile_request(fields)
    except BaseException as error:
        future.set_exception(error)
        raise
    finally:
        with _requests_lock:
            del _requests[entry]
    future.set_result(reply["stored"])
    return reply


# The requests in progress in the compile process, by cache directory and
# trace key.
_requests: dict[tuple[str, str], Future] = {}
_requests_lock = threading.Lock()


def _compile_request(fields: dict[str, Any]) -> dict[str, Any]:
    from ._process import engine_for, on_device

    device = torch.device(fields["device"])
    torch.cuda.set_device(device)
    for name, value in fields["knobs"].items():
        setattr(knobs, name, value)
    engine = engine_for(fields["engine"])
    context = create_context()
    with context:
        module = ir.Module.parse(fields["program"])
    captured = CapturedFunction(context, module, **fields["captured"])
    timings: dict[str, float] = {}
    graph = fields["graph"]
    compiled, _ = _compile_captured(
        captured,
        engine,
        on_device(fields["arguments"], device),
        timings,
        pipeline=None,
        schedule=True,
        lowering=fields["lowering"],
        execute=False,
        graph=graph,
        placed=True,
        target=None
        if fields["target"] is None
        else Target.parse(fields["target"]),
        requirement=fields["requirement"],
        materials=fields["materials"],
    )
    linked = compiled.linked
    start = time.perf_counter()
    cache = _cache.DiskCache(fields["directory"])
    cache.store(
        fields["key"],
        _graphed(compiled.schedule, graph, device),
        device=device,
        program=fields["program"],
        recipes=linked.constant_sources,
        states=[state for _, state in linked.outputs],
        structure=linked.structure,
        locations=fields["locations"],
        kernel_provenance=linked.kernel_provenance,
    )
    timings["store"] = time.perf_counter() - start
    return {
        "timings": timings,
        "stored": cache._entry_path(fields["key"]).is_file(),
    }


def _layouts(tensors: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Fake Tensors with the layouts and devices of ``tensors``, which hold no storage."""
    with FakeTensorMode():
        return tuple(
            torch.empty_strided(
                tuple(tensor.shape),
                tuple(tensor.stride()),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            for tensor in tensors
        )


def _graph_mode(options: Options, device: torch.device) -> bool | str:
    return options.graph if device.type == "cuda" else False


def _guard(
    captured: CapturedFunction,
    options: Options,
    engine: Engine,
    device: torch.device,
    timings: dict[str, float],
) -> MaterialGuard:
    start = time.perf_counter()
    guard = MaterialGuard(captured, cast(Any, options.root), engine, device)
    timings["guard"] = time.perf_counter() - start
    return guard


def _loaded(
    entry: _cache.Entry,
    engine: Engine,
    materials: dict[str, object],
    preparation: Preparation | None,
    guard: MaterialGuard,
    resources: Any,
    arguments: Sequence[object],
    positions: tuple[int, ...],
    timings: dict[str, float],
    path: str,
    execute: bool = True,
    captured: CapturedFunction | None = None,
) -> tuple[Specialization, Any]:
    start = time.perf_counter()
    constants = constant_tensors(
        entry.recipes,
        resources,
        materials,
        lambda device: engine._dispatcher_for(device).device_resources,
    )
    timings["constants"] = time.perf_counter() - start
    from fhelium.backend.runner import group_name

    loaded = entry.function.loaded
    for symbol in {
        group["symbol"]
        for record in loaded.manifest["entries"].values()
        for group in record.get("groups", ())
    }:
        # The captured group material; None binds the default group.
        loaded.bind_group(symbol, group_name(materials.get(symbol)))
    calls = {} if captured is None else captured.calls
    provenance = entry.kernel_provenance
    for call in calls.values():
        # The entry calls the called specializations by their declared names.
        loaded.artifact.bind_callee(f"extern:{call.symbol}", call.runner())
        provenance["callees"][call.symbol] = call.kernel_provenance
    specialization = Specialization(
        entry.function,
        constants,
        entry.recipes,
        materials,
        preparation,
        guard,
        _Results(
            engine.parameters,
            [(index, state) for index, state in enumerate(entry.states)],
            entry.structure,
        ),
        path,
        positions,
        timings,
        () if captured is None else captured.derived,
        kernel_provenance=provenance,
    )
    specialization.capture_safe = entry.capture_safe
    if captured is not None:
        # The Planned facts share the captured materials; as for a compiled
        # specialization, they hold no argument materials.
        for symbol in specialization._arguments:
            captured.materials.pop(symbol, None)
    if not execute:
        return specialization, None
    start = time.perf_counter()
    outputs, timings["first.build"], timings["first.run"] = first_call(
        specialization.function,
        lambda: specialization.run(arguments),
        cast(Ciphertext, arguments[positions[0]]).data.device,
    )
    timings["first"] = time.perf_counter() - start
    return specialization, outputs


def _relocate(
    operation: ir.Operation, source: torch.device, target: torch.device
) -> None:
    """Rewrite the device literals ``source`` of the Tensor calls and transfers nested in ``operation`` as ``target``."""
    literal = json.dumps({"device": str(source)})
    replacement = json.dumps({"device": str(target)})
    for region in operation.regions:
        for block in region.blocks:
            for op in block.operations:
                name = op.operation.name
                if name == "fhelium_ckks.tensor_call":
                    descriptor = ir.StringAttr(
                        op.attributes["descriptor"]
                    ).value
                    if literal in descriptor:
                        op.attributes["descriptor"] = ir.StringAttr.get(
                            descriptor.replace(literal, replacement)
                        )
                elif name == "fhelium_memory.transfer":
                    if ir.StringAttr(op.attributes["device"]).value == str(
                        source
                    ):
                        op.attributes["device"] = ir.StringAttr.get(str(target))
                _relocate(op.operation, source, target)


def _from_source(
    source: str,
    engine: Engine,
    arguments: Sequence[object],
    positions: tuple[int, ...],
    device: torch.device,
    resources: Any,
    options: Options,
    timings: dict[str, float],
    execute: bool = True,
) -> tuple[Specialization, Any] | None:
    """Load the entry that the source key ``source`` names and bind its materials at their stored locations, or return None."""
    cache = cast(_cache.DiskCache, options.cache)
    start = time.perf_counter()
    trace_key = cache.resolve(source)
    entry = (
        None
        if trace_key is None
        else cache.load(trace_key, device, graphs=_graph_mode(options, device))
    )
    timings["cache_load"] = time.perf_counter() - start
    if entry is None or entry.locations is None:
        return None
    start = time.perf_counter()
    roots = {
        "arguments": arguments,
        "function": options.root,
        "engine": (engine, device),
    }
    located: dict[str, tuple[str, list[tuple]]] = {}
    materials: dict[str, object] = {}
    try:
        for symbol, (root, path) in entry.locations.items():
            *steps, (_, layout) = path
            value = _resolve(roots[root], steps)
            if _cache.relative(repr(_layout(value)), device) != layout:
                return None
            materials[symbol] = value
            located[symbol] = (root, steps)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    context = create_context()
    with context:
        module = ir.Module.parse(entry.program(), context)
        if entry.execution != device:
            _relocate(module.operation, entry.execution, device)
    captured = CapturedFunction(
        context, module, engine.parameters, dict(materials), entry.structure
    )
    timings["locate"] = time.perf_counter() - start
    start = time.perf_counter()
    materials, preparation = _prepared_materials(captured, engine)
    timings["prepare"] = time.perf_counter() - start
    guard = MaterialGuard.at(
        located, captured.materials, cast(Any, options.root), engine, device
    )
    planned = _planned(
        captured,
        positions,
        {s: path for s, (root, path) in located.items() if root == "arguments"},
    )
    result = _loaded(
        entry,
        engine,
        materials,
        preparation,
        guard,
        resources,
        arguments,
        positions,
        timings,
        "source",
        execute,
        captured,
    )
    result[0].planned = planned
    planned.future.set_result(result[0])
    return result


__all__ = [
    "CompiledFunction",
    "Lowered",
    "Options",
    "Specialization",
    "compile_function",
    "lower",
    "ready_categories",
    "specialize",
]

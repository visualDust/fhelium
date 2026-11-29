"""Compile a Python function over Eager values into a linked Backend program.

:func:`compile_function` captures the function, runs the CKKS pipeline and preparation outlining, executes the preparation function, lowers the entry and its bootstrap callees to RNS/NTT operations, forms fusion regions and links it on the call arguments. Each stage's host time is recorded in :attr:`CompiledFunction.timings`.

:func:`specialize` produces the :class:`Specialization` of one call signature: from the disk cache entry its source key names (without capture), from the entry of its captured module's trace key, or by compiling and storing it (:mod:`._cache`). A specialization runs the planned schedule of the linked function; :meth:`Specialization.update` binds replaced materials and reruns the preparation function when its inputs were replaced or modified.
"""

from __future__ import annotations

import functools
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from fhelium._mlir import ir
from fhelium.backend.assembly import create_builtin_operation_registry
from fhelium.backend.implementation import (
    FusionImplementation,
    OperationImplementationRegistry,
)
from fhelium.compile._specialization import CallSignature
from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    ConjugationKey,
    KeySwitchKey,
    RelinearizationKey,
    RotationKey,
)

from . import _cache
from ._capture import CapturedFunction, capture
from ._ir import ValueState, create_context, key_type
from ._link import (
    LinkedFunction,
    _payload,
    _wrap,
    constant_tensors,
    first_call,
    link,
    register_backend,
)
from ._pipeline import Pipeline, Placement, default_pipeline
from ._prepare import MaterialGuard, Preparation, _layout, _resolve


def default_lowering(
    call: CallSignature | Sequence[object],
    registry: OperationImplementationRegistry | None = None,
) -> Pipeline:
    """The lowering stage that :func:`compile_function` and :func:`fhelium.compile.compile` run on the entry and its callees after preparation outlining, for the call ``call`` (a :class:`~fhelium.compile.CallSignature` or the call arguments) and the operation implementations ``registry``.

    ``fhelium-hoist-rotations`` groups rotations of one ciphertext into hoisted ``rotate_many`` operations; its ``residue-bytes`` is the residue size of the Ciphertext arguments and, when they lie on one CUDA device, its ``memory-limit`` is 90% of that device's total memory, so the limit depends on the device rather than on its allocations at compile time. ``fhelium-lower-ckks-to-rns`` lowers CKKS operations, including key switches, to RNS/NTT operations, ``cse`` merges equal RNS operations and tables, and ``fhelium-fuse-rns`` groups those into generated-kernel regions. The stage contains ``fhelium-fuse-rns`` only when ``registry`` holds a ``fhelium_rns.fused`` implementation whose ``device_types`` include the type of a Ciphertext argument's device; ``None`` selects the built-in implementations, which fuse with Triton on CUDA devices.
    """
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
    options = f"residue-bytes={torch.empty((), dtype=max(dtypes, key=lambda d: d.itemsize)).element_size()}"
    if len(devices) == 1 and (device := next(iter(devices))).type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        options += f" memory-limit={total * 9 // 10}"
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
            f"func.func(fhelium-hoist-rotations{{{options}}})",
            "func.func(fhelium-lower-ckks-to-rns{key-switches=true})",
            "func.func(cse)",
            *(("func.func(fhelium-fuse-rns)",) if fuse else ()),
        )
    )


@functools.cache
def _builtin_registry() -> OperationImplementationRegistry:
    return create_builtin_operation_registry()


def _lower(captured: CapturedFunction, lowering: Pipeline) -> None:
    """Run ``lowering`` on the module without its preparation function, which the Eager interpreter runs at the CKKS level."""
    preparation = captured.preparation
    if preparation is not None:
        preparation.operation.detach_from_parent()
    try:
        register_backend(captured.context)
        lowering.run(captured)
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
    placement: Placement = "managed",
) -> tuple[CompiledFunction, Any]:
    """Compile ``function`` for ``arguments`` and return it with the outputs of its first execution.

    ``pipeline`` replaces the CKKS pipeline that precedes preparation outlining (:func:`default_pipeline` with ``placement``) and ``lowering`` the pipeline that follows it on the entry and its callees (:func:`default_lowering` of ``arguments``). With ``schedule``, the linked program is also instantiated as one ``exec`` function and translated to a Runner schedule. ``registry`` selects the operation implementations (the Engine Backend's by default) and ``names`` gives material symbols by object id.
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
        placement=placement,
    )


def _run_pipeline(
    captured: CapturedFunction,
    pipeline: Pipeline | None,
    placement: Placement = "managed",
    engine: Engine | None = None,
    device: torch.device | None = None,
) -> None:
    Pipeline(
        (
            *(pipeline or default_pipeline(placement=placement)).passes,
            "fhelium-outline-preparation",
        )
    ).run(captured)
    if engine is not None and device is not None:
        _bind_keys(captured, engine, device)


_KEY_SYMBOL = re.compile(
    r"(relinearization_key|conjugation_key|rotation_key_(-?\d+))"
)


_ROLES = {
    RelinearizationKey: "relinearization",
    ConjugationKey: "conjugation",
    RotationKey: "rotation",
}


def _bind_keys(
    captured: CapturedFunction, engine: Engine, device: torch.device
) -> None:
    """Bind the key materials that placement introduced for Ciphertext operators to ``engine.keys``.

    Placement names them ``relinearization_key``, ``conjugation_key`` and
    ``rotation_key_<step>`` and types them by role alone; each receives the
    key an Eager operation at depth 0 on ``device`` selects, generated into
    ``engine.keys`` when the Engine generates keys, so the source cache
    locates it among the Engine's selected keys. The material then takes the
    row and digit layout of that key, which key-switch lowering requires.
    """

    rows = engine.config.q_bases[0]
    materials = captured.materials
    placed: set[str] = set()

    def visit(op: Any) -> None:
        for region in op.regions:
            for block in region.blocks:
                for inner in block.operations:
                    if inner.operation.name == "fhelium_ckks.material":
                        symbol = ir.StringAttr(inner.attributes["symbol"]).value
                        found = _KEY_SYMBOL.fullmatch(symbol)
                        if found is not None and (
                            symbol not in materials or symbol in placed
                        ):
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
                            key = (
                                cast(KeySwitchKey, materials[symbol])
                                if symbol in placed
                                else engine._evaluation_key(
                                    role, step, rows, device
                                )
                            )
                            materials[symbol] = key
                            placed.add(symbol)
                            inner.results[0].set_type(
                                key_type(
                                    captured.context,
                                    _ROLES[role],
                                    key.prime_ids,
                                    key.digit_prime_ids,
                                )
                            )
                    visit(inner.operation)

    visit(captured.module.operation)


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
    placement: Placement = "managed",
    placed: bool = False,
) -> tuple[CompiledFunction, Any]:
    start = time.perf_counter()
    if not placed:
        _run_pipeline(
            captured,
            pipeline,
            placement,
            engine,
            next(
                (a.data.device for a in arguments if isinstance(a, Ciphertext)),
                None,
            ),
        )
        timings["pipeline"] = time.perf_counter() - start
    if pipelined is not None:
        pipelined.append(_cache.bytecode(captured.module))

    start = time.perf_counter()
    materials, _ = _prepared_materials(captured, engine)
    timings["prepare"] = time.perf_counter() - start

    start = time.perf_counter()
    if lowering is None:
        device = next(
            a.data.device for a in arguments if isinstance(a, Ciphertext)
        )
        lowering = default_lowering(
            arguments,
            registry or engine._dispatcher_for(device).backend.registry,
        )
    _lower(captured, lowering)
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

    config: Any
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


class Specialization:
    """One compiled call signature.

    ``function`` is the schedule function that runs; it reads the payloads of the Ciphertext arguments at ``positions`` followed by ``constants``, which ``recipes`` derive from the Backend resources and ``materials``. ``path`` records how it was obtained: ``"compiled"``, ``"trace"`` (disk entry found by trace key) or ``"source"`` (disk entry found by source key, without capture). ``guard`` checks that a call reaches the bound materials and ``compiled`` holds the captured and linked function when the call compiled it. ``timings`` holds the host seconds of its stages; ``calls``, ``rebinds`` and ``refreshes`` count executions, material rebindings and preparation reruns.
    """

    def __init__(
        self,
        function: Any,
        constants: tuple[object, ...],
        recipes: tuple[tuple[str, object, int], ...],
        materials: dict[str, Any],
        preparation: Preparation | None,
        guard: MaterialGuard,
        results: _Results,
        path: str,
        positions: tuple[int, ...],
        timings: dict[str, float],
    ) -> None:
        self.function = function
        self.constants = constants
        self.recipes = recipes
        self.materials = materials
        self.preparation = preparation
        self.guard = guard
        self.results = results
        self.path = path
        self.positions = positions
        self.timings = timings
        self.calls = 0
        self.rebinds = 0
        self.refreshes = 0
        # The captured and linked function when the call compiled it.
        self.compiled: CompiledFunction | None = None
        self._inputs = (
            ()
            if preparation is None
            else tuple(sorted(preparation.inputs & materials.keys()))
        )
        self._versions = self._input_versions()
        self._declared = _declared(constants)

    def _input_versions(self) -> tuple[int | None, ...]:
        materials = self.materials
        return tuple(
            _version(tensor)
            for symbol in self._inputs
            for tensor in _payload(materials[symbol])
        )

    def update(
        self,
        engine: Engine,
        changed: Mapping[str, object] = {},
        *,
        force: bool = False,
    ) -> None:
        """Bind the replaced materials ``changed`` and rerun preparation when it reads a replaced or modified material, or with ``force``.

        Prepared results of the previous layouts are written into the storage of the bound prepared materials, so the schedule reads them at unchanged addresses; prepared materials that share storage with input materials are rebound instead.
        """
        materials = self.materials
        materials.update(changed)
        touched = set(changed)
        if changed:
            self.rebinds += 1
            if self.compiled is not None:
                # The captured bindings report the bound materials, so replaced ones are released.
                captured = self.compiled.captured.materials
                captured.update(
                    (symbol, value)
                    for symbol, value in changed.items()
                    if symbol in captured
                )
        preparation = self.preparation
        if preparation is not None:
            versions = self._input_versions()
            if (
                force
                or versions != self._versions
                or not preparation.inputs.isdisjoint(changed)
            ):
                fresh = preparation.run(engine, materials)
                shared = {
                    tensor.untyped_storage().data_ptr()
                    for symbol, value in materials.items()
                    if symbol not in fresh
                    for tensor in _payload(value)
                    if isinstance(tensor, torch.Tensor)
                }
                for symbol, value in fresh.items():
                    old = materials.get(symbol)
                    if old is None or not _copy_into(old, value, shared):
                        materials[symbol] = value
                        touched.add(symbol)
                self.refreshes += 1
            self._versions = versions
        if touched:
            constants = list(self.constants)
            found: dict[str, tuple[object, ...]] = {}
            for index, (kind, item, position) in enumerate(self.recipes):
                if kind == "material" and item in touched:
                    symbol = cast(str, item)
                    if symbol not in found:
                        found[symbol] = _payload(materials[symbol])
                    constants[index] = found[symbol][position]
            self.constants = tuple(constants)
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

    ``ready`` sums the top-level stages of ``timings``. ``data`` is the preparation program that derives prepared materials (``prepare``), the operation tables of the link (``link.tables``) and the binding of stored constants (``constants``); ``environment`` constructs the Runner of the first call (``first.build``); ``compute`` is its execution (``first.run``); ``guard`` constructs the MaterialGuard. ``compile`` holds the remaining stages: source identification, capture, cache lookup and store, the pass pipeline, lowering, the rest of the link, schedule translation and planning.
    """
    ready = sum(v for k, v in timings.items() if "." not in k)
    parts = {
        "data": timings.get("prepare", 0.0)
        + timings.get("link.tables", 0.0)
        + timings.get("constants", 0.0),
        "environment": timings.get("first.build", 0.0),
        "compute": timings.get("first.run", 0.0),
        "guard": timings.get("guard", 0.0),
    }
    return {"ready": ready, "compile": ready - sum(parts.values()), **parts}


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
    extra: dict[str, object] = field(default_factory=dict)
    placement: Placement = "managed"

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
            "placement": self.placement,
            "graph": self.graph,
            "names": sorted(self.names.values()),
        }


def _graphed(function: Any, graph: bool | str, device: torch.device) -> Any:
    if not graph or device.type != "cuda":
        return function
    return function.graphed(None, adaptive=graph == "auto")


def specialize(
    function: Callable[..., object],
    engine: Engine,
    arguments: Sequence[object],
    options: Options,
    *,
    source: str | None = None,
    execute: bool = True,
) -> tuple[Specialization, Any]:
    """Return the specialization of ``function`` for ``arguments`` and, with ``execute``, the outputs of its first execution (otherwise None).

    ``source`` is the source key of the call (:func:`._cache.source_key`), or None when the source is not identified before capture. Keys declared without data (:meth:`fhelium.eager.Engine.declare_key`) compile only without ``execute``; a later call binds keys of their layouts.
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
            return found

    start = time.perf_counter()
    captured = capture(function, engine, arguments, names=options.names)
    timings["capture"] = time.perf_counter() - start
    if execute and _declared(
        [t for value in captured.materials.values() for t in _payload(value)]
    ):
        raise ValueError(
            "a call cannot run on declared keys; prepare or export it, then bind keys of the same layouts"
        )
    trace_key = None
    placed = False
    lowering = options.lowering or default_lowering(
        arguments,
        options.registry or engine._dispatcher_for(device).backend.registry,
    )
    if cache is not None:
        # The trace key reads the module after placement, whose key materials
        # carry the layouts of the keys bound to them.
        start = time.perf_counter()
        _run_pipeline(
            captured, options.pipeline, options.placement, engine, device
        )
        placed = True
        timings["pipeline"] = time.perf_counter() - start
        start = time.perf_counter()
        trace_key = _cache.trace_key(
            _cache.bytecode(captured.module),
            arguments,
            captured.materials,
            # The lowering, including the default hoisting memory limit of the device, selects the entry.
            {
                **options.key,
                "lowering": [
                    entry if isinstance(entry, str) else None
                    for entry in lowering.passes
                ],
            },
            device,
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
            if source is not None and not guard.unlocated:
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
            )

    pipelined: list[bytes] = []
    compiled, outputs = _compile_captured(
        captured,
        engine,
        arguments,
        timings,
        pipeline=options.pipeline,
        placement=options.placement,
        schedule=True,
        lowering=lowering,
        registry=options.registry,
        pipelined=pipelined,
        execute=execute,
        graph=_graph_mode(options, device),
        placed=placed,
    )
    linked = compiled.linked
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
        _Results(linked.config, list(linked.outputs), linked.structure),
        "compiled",
        positions,
        timings,
    )
    specialization.compiled = compiled
    if cache is not None and trace_key is not None:
        start = time.perf_counter()
        locations = _locations(guard, materials, device)
        cache.store(
            trace_key,
            scheduled,
            device=device,
            program=pipelined[0],
            recipes=linked.constant_sources,
            states=[state for _, state in linked.outputs],
            structure=linked.structure,
            locations=locations,
        )
        if source is not None and locations is not None:
            cache.alias(source, trace_key)
        timings["store"] = time.perf_counter() - start
    return specialization, outputs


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
    specialization = Specialization(
        entry.function,
        constants,
        entry.recipes,
        materials,
        preparation,
        guard,
        _Results(
            engine.config,
            [(index, state) for index, state in enumerate(entry.states)],
            entry.structure,
        ),
        path,
        positions,
        timings,
    )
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
        context, module, engine.config, dict(materials), entry.structure
    )
    timings["locate"] = time.perf_counter() - start
    start = time.perf_counter()
    materials, preparation = _prepared_materials(captured, engine)
    timings["prepare"] = time.perf_counter() - start
    guard = MaterialGuard.at(
        located, captured.materials, cast(Any, options.root), engine, device
    )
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
        "source",
        execute,
    )


__all__ = [
    "CompiledFunction",
    "Options",
    "Specialization",
    "compile_function",
    "ready_categories",
    "specialize",
]

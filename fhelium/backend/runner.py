"""Build exec schedules into libfhelium Runners and execute them.

A :class:`Schedule` is the Runner construction of one exec block: its buffers with storage classes and layouts, its host integer and float registers, and the ordered builder calls that append operations and structured control flow, held natively. Translating a block resolves operator arguments, kernel launch parameters, loop-carried values and results once; realizing the schedule encodes the builder calls as an artifact entry does, and libfhelium decodes them and builds a ``torch.classes.fhelium.Runner`` with the kernels, called Runners and process groups they name and the materials, link-time constants and mutable resource state bound to their buffers. Execution passes the Tensor, integer and float inputs to the Runner and returns its output buffers. Python implementations run between Runner instructions: an execution pauses at each ``exec.python_call``, the driver calls the function with the instruction's operands and resumes the execution with its results.
"""

from __future__ import annotations

import atexit
import collections
import weakref

import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from .lowering import resolve_operator

BUFFER = 1
BUFFER_LIST = 2
INT_REGISTER = 3
FLOAT_REGISTER = 4
CONSTANT = 0
EMPTY_LIST = 5
"""Argument kinds of ``Runner.call_op``, ``Runner.launch`` and their values.

An empty list argument has its own kind because PyTorch cannot infer the element type of an empty ``Any`` list; the Runner takes the type from the schema.
"""


# Bound buffer descriptions ------------------------------------------------------


@dataclass(frozen=True)
class Material:
    """A buffer bound to the material of ``symbol``."""

    symbol: str


@dataclass(frozen=True)
class Constant:
    """A buffer bound to a link-time constant Tensor."""

    tensor: torch.Tensor

    def __reduce__(self):
        buffer = io.BytesIO()
        torch.save(self.tensor.detach().cpu(), buffer)
        return (_constant, (buffer.getvalue(), str(self.tensor.device)))


def _constant(data: bytes, device: str) -> Constant:
    return Constant(torch.load(io.BytesIO(data)).to(device))


@dataclass(frozen=True)
class Resources:
    """Linked resources selected by requirement position."""

    indices: tuple[int, ...]
    single: bool = False
    value: bool = False
    """Select the resource's live value instead of the BoundResource."""


@dataclass(frozen=True)
class State:
    """A buffer bound to the Tensor ``field`` of a live resource.

    ``resource`` is a :class:`Resources` selection or the resource object itself.
    """

    resource: object
    field: str


@dataclass(frozen=True)
class Group:
    """A process group of a schedule: its resource symbol, the group size the schedule was lowered for, and the bound resource whose group the Runner uses."""

    symbol: str
    size: int
    resource: object = field(compare=False)


def group_name(resource: object) -> str:
    """Return the c10d registry name of a bound process-group resource."""
    group = getattr(getattr(resource, "value", resource), "group", None)
    if group is None:
        group = torch.distributed.group.WORLD
    return cast(Any, group).group_name


_GROUP_HOLDERS: weakref.WeakKeyDictionary[Any, frozenset[str]] = (
    weakref.WeakKeyDictionary()
)
"""Schedule functions and artifacts whose Runners are bound to process groups, with the c10d names of those groups."""


def release_groups(name: str | None = None) -> None:
    """Release the process groups held by compiled schedules.

    Each Runner bound to the group registered as ``name``, or to any group for ``None``, drops its captured graphs and group references; a released schedule function binds its groups again at its next execution. A process group whose collectives a live graph captured cannot be destroyed, so :func:`fhelium.distributed.shutdown` and interpreter exit call this first.
    """
    for holder, names in list(_GROUP_HOLDERS.items()):
        if name is None or name in names:
            holder.release_groups()
            _GROUP_HOLDERS.pop(holder, None)


atexit.register(release_groups)


# Schedule ---------------------------------------------------------------------


@dataclass(frozen=True)
class PythonCallee:
    """Python function of one ``exec.python_call`` and its operand order.

    ``kinds`` lists the operand kinds in call order (``BUFFER``, ``INT_REGISTER`` or ``FLOAT_REGISTER``); the Runner passes each kind as a separate list.
    """

    function: Callable[..., Sequence[torch.Tensor]]
    kinds: tuple[int, ...]


@dataclass(frozen=True)
class CalledSchedule:
    """Callee of ``exec.call``: the function ``name`` of a translated ``exec`` module, in destination form for ``destinations``.

    ``module`` returns the schedule function of a function name and destination positions; the destination form writes the results at those positions into storage the caller passes as trailing Tensor arguments.
    """

    module: Any
    name: str
    destinations: tuple[int, ...] = ()

    @property
    def function(self) -> ScheduleFunction:
        return self.module.function(self.name, self.destinations)

    @property
    def schedule(self) -> Schedule:
        return self.function.schedule

    def runner(self, arena: Any = None) -> Any:
        """The Runner that the caller's Runner calls; ``arena`` is the caller's shared Arena, or None for a caller with a private arena.

        A separately compiled function (one with ``shared_runner``) shares the caller's Arena, above the caller's buffers, which stay live across the call; other callees keep their temporaries in a private arena.
        """
        function = self.function
        shared = getattr(function, "shared_runner", None)
        if arena is not None and shared is not None:
            return shared(arena)
        return function.runner(private=True)


@dataclass(frozen=True)
class Schedule:
    """Runner construction of one exec block.

    ``code`` is the native construction (``fhelium._mlir._mlir_libs._fhelium_schedule.Code``): buffers with storage classes and optional layouts, and builder calls in block order whose kernels, called schedules and Python callees are indices of ``objects``. ``inputs`` lists the kind and buffer or register of each argument, ``outputs`` the result of each schedule result (``("buffer", position)`` among the Runner outputs, ``("input", index)`` or ``("value", object)``), and ``bindings`` the bound value of material and state buffers.
    """

    code: Any
    int_registers: int
    float_registers: int
    inputs: tuple[tuple[str, int], ...]
    output_buffers: tuple[int, ...]
    outputs: tuple[tuple[str, object], ...]
    bindings: tuple[tuple[int, object], ...]
    objects: tuple[Any, ...]
    graphs: bool = False
    """Capture and replay the schedule's ``begin_segment``/``end_segment`` regions as CUDA Graphs."""
    groups: tuple[Group, ...] = ()
    """Process groups by Runner group identifier."""
    fixed_rank: bool = False
    """The structured control flow of the schedule, or of a schedule it calls, was expanded for the process rank it was lowered on."""
    read_in_place: tuple[int, ...] = ()
    """Input buffers whose contents stay at their address across calls, such as keys and plaintexts; Graph segments read them in place rather than through staging storage."""
    _construction: list[Any] = field(
        default_factory=list, compare=False, repr=False
    )
    """The ``torch.classes.fhelium.ScheduleCode`` with its kernels and called objects once encoded."""

    @property
    def python_calls(self) -> bool:
        return self.code is not None and self.code.python_calls


# Realization --------------------------------------------------------------------


def _classes() -> Any:
    """Return the libfhelium classes registered with PyTorch."""
    # Importing the wrapper loads libfhelium_torch, which registers the classes.
    import fhelium.native.wrapper  # noqa: F401

    return torch.classes.fhelium


def _index_value(value: object) -> int:
    if type(value) is int:
        return value
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        return int(value.item())
    if isinstance(value, int):
        return int(value)
    raise TypeError("Host integer inputs must be integer values")


class ScheduleFunction:
    """Execute one schedule on a Runner built at the first call.

    ``materials`` supplies material Tensors by symbol and ``resources`` the linked resources that :class:`Resources` selections name. Kernels compile or load from Triton's cache when the Runner is built, so a caller that compiles them concurrently beforehand only loads them.

    With ``arena`` the Runner keeps the schedule's non-escaping allocations in one region per device, planned natively when the Runner is built (:class:`~fhelium.backend.schedule.NativeScheduleFunction`); the buffer stays allocated while the Runner lives. With ``shared`` as well, that buffer is the device's :func:`shared_arena`, which every shared function on the device uses for its temporaries one execution at a time. An execution that starts while another shared execution on the device has not returned, such as one made by a Python implementation inside a schedule or by another thread, runs on a Runner with a private arena instead. Eager fragments leave ``arena`` off, so their temporaries return to the caching allocator after each call. :meth:`graphed` returns the function that runs the same schedule with CUDA Graph segments.
    """

    def __init__(
        self,
        schedule: Schedule,
        materials: Mapping[str, object] = {},
        resources: Sequence[object] = (),
        *,
        arena: bool = False,
        graphs: bool = False,
        adaptive: bool = False,
        shared: bool = False,
    ) -> None:
        self.schedule = schedule
        self.materials = materials
        self.resources = tuple(resources)
        self.arena = arena or graphs
        self.graphs = graphs
        self.adaptive = adaptive
        """With ``graphs``, each Graph segment keeps its graph only when its replays are faster than its direct execution."""
        self.shared = shared and self.arena
        self.plan: Any = None
        """The :class:`~fhelium.backend.schedule.PlanReport` once the schedule is planned."""
        self._planned: Schedule | None = None
        self._device: int | None = None
        """CUDA device index of the shared arena, once planned."""
        self._graphed: dict[object, ScheduleFunction] = {}
        self._runner: Any = None
        self._arena: Any = None
        self._private: Any = None
        kinds = [kind for kind, _ in schedule.inputs]
        self._tensors = tuple(i for i, k in enumerate(kinds) if k == "buffer")
        self._ints = tuple(i for i, k in enumerate(kinds) if k == "int")
        self._floats = tuple(i for i, k in enumerate(kinds) if k == "float")
        self._direct = all(kind == "buffer" for kind, _ in schedule.outputs)
        self._python = schedule.python_calls
        _FUNCTIONS.add(self)

    def with_materials(
        self, materials: Mapping[str, object]
    ) -> ScheduleFunction:
        """Return a function of the same schedule with other material bindings."""
        return ScheduleFunction(
            self.schedule,
            {**self.materials, **materials},
            self.resources,
            arena=self.arena,
            graphs=self.graphs,
            adaptive=self.adaptive,
            shared=self.shared,
        )

    def graphed(
        self, key: object = None, *, adaptive: bool = False
    ) -> ScheduleFunction:
        """Return a function of this schedule whose Runner captures Graph segments.

        Each ``key`` selects its own Runner and captures, for callers that execute the schedule under different conditions such as grad or autocast modes. With ``adaptive``, which the first request for a ``key`` fixes, each segment compares the device time of its first direct execution with the median of three replays and keeps its graph only when the replays are faster; otherwise it releases the graph and executes directly from then on. Results the Runner keeps in its output region are returned without a copy; before its next execution overwrites them, the Runner moves the results the caller still references to fresh storage.
        """
        function = self._graphed.get(key)
        if function is None:
            function = self._graphed[key] = ScheduleFunction(
                self.schedule,
                self.materials,
                self.resources,
                graphs=True,
                adaptive=adaptive,
                shared=self.shared,
            )
        return function

    def _schedule(self) -> Schedule:
        """Return the schedule the Runner executes: the planned schedule once planned, otherwise :attr:`schedule`."""
        return self.schedule if self._planned is None else self._planned

    def runner(self, *, private: bool = False) -> Any:
        """Return the Runner, building it at the first request.

        ``private`` selects a Runner whose arena no other function shares, for executions nested in another shared execution and for schedule calls.
        """
        schedule = self._schedule()
        if private and self._device is not None:
            if self._private is None:
                self._private = _realize(
                    schedule,
                    self.materials,
                    self.resources,
                    adaptive=self.adaptive,
                )
                if schedule.groups:
                    _GROUP_HOLDERS[self] = frozenset(
                        group_name(group.resource) for group in schedule.groups
                    )
            return self._private
        runner = self._runner
        if runner is None:
            if self._device is not None:
                self._arena = shared_arena(self._device)
            runner = self._runner = _realize(
                schedule,
                self.materials,
                self.resources,
                self._arena,
                adaptive=self.adaptive,
            )
            if schedule.groups and not isinstance(self, ArtifactFunction):
                _GROUP_HOLDERS[self] = frozenset(
                    group_name(group.resource) for group in schedule.groups
                )
        return runner

    def release_groups(self) -> None:
        """Release the group references and captured graphs of this function's Runners; the next execution builds them again."""
        for runner in (self._runner, self._private):
            if runner is not None:
                runner.release_groups()
        self._runner = self._private = None

    def __call__(self, *payloads: object) -> tuple[object, ...]:
        runner = self._runner
        if runner is None:
            runner = self.runner()
        tensors = [payloads[i] for i in self._tensors]
        ints = [_index_value(payloads[i]) for i in self._ints]
        floats = [float(cast(float, payloads[i])) for i in self._floats]
        device = self._device
        if device is None:
            outputs = self._execute(runner, tensors, ints, floats)
        elif _ACTIVE_SHARED[device]:
            outputs = self._execute(
                self.runner(private=True), tensors, ints, floats
            )
        else:
            _ACTIVE_SHARED[device] += 1
            try:
                outputs = self._execute(runner, tensors, ints, floats)
            finally:
                _ACTIVE_SHARED[device] -= 1
        if self._direct:
            return tuple(outputs)
        return tuple(
            outputs[cast(int, item)]
            if kind == "buffer"
            else payloads[cast(int, item)]
            if kind == "input"
            else item
            for kind, item in self.schedule.outputs
        )

    def _execute(
        self, runner: Any, tensors, ints, floats
    ) -> list[torch.Tensor]:
        if self._python:
            return self._drive(runner, tensors, ints, floats)
        return runner.run(tensors, ints, floats)

    def _drive(self, runner: Any, tensors, ints, floats) -> list[torch.Tensor]:
        """Run a schedule that pauses at Python calls."""
        execution = runner.start(tensors, ints, floats)
        while (index := execution.pending()) >= 0:
            results = self._python_call(
                index,
                list(execution.arguments()),
                list(execution.integer_arguments()),
                list(execution.float_arguments()),
            )
            execution.resume(list(results))
        return execution.outputs()

    def _python_call(
        self,
        index: int,
        tensors: list[torch.Tensor],
        ints: list[int],
        floats: list[float],
    ) -> Sequence[torch.Tensor]:
        callee = cast(PythonCallee, self.schedule.objects[index])
        iterators = {
            BUFFER: iter(tensors),
            INT_REGISTER: iter(ints),
            FLOAT_REGISTER: iter(floats),
        }
        operands = tuple(next(iterators[kind]) for kind in callee.kinds)
        return tuple(callee.function(*operands))


class LoadedArtifact:
    """A loaded artifact (``torch.classes.fhelium.Artifact``) with its decoded manifest.

    ``device`` places the artifact's execution device, or maps artifact CUDA devices to CUDA devices (:func:`fhelium.native.artifact.load_artifact`). :attr:`devices` maps each device the artifact uses to the device it is placed on, the execution device first, and :attr:`device` is the placed execution device.
    """

    def __init__(
        self,
        path: str,
        device: torch.device | Mapping[torch.device | str, torch.device | str],
    ) -> None:
        import json

        from fhelium.native.artifact import load_artifact

        self.path = path
        self.artifact = load_artifact(path, device)
        self.devices: dict[torch.device, torch.device] = {
            torch.device(source): torch.device(target)
            for source, target in self.artifact.devices().items()
        }
        self.device = next(iter(self.devices.values()))
        self.manifest: dict[str, Any] = json.loads(self.artifact.manifest())
        self.materials: dict[str, Mapping[str, Any]] = {
            record["symbol"]: record
            for records in self.manifest.get("materials", {}).values()
            for record in records
        }

    def place(self, device: torch.device | str) -> torch.device:
        """The device that artifact device ``device`` is placed on."""
        device = torch.device(device)
        return self.devices.get(device, device)

    def bind(self, materials: Mapping[str, object]) -> None:
        """Bind the Tensors of the declared material symbols in ``materials``."""
        for symbol, value in materials.items():
            if symbol in self.materials:
                self.artifact.bind(symbol, value)

    def bind_group(self, symbol: str, name: str) -> None:
        """Bind the group ``symbol`` of the artifact's entries to the c10d group registered as ``name``."""
        self.artifact.bind_group(symbol, name)
        _GROUP_HOLDERS[self] = _GROUP_HOLDERS.get(self, frozenset()) | {name}

    def release_groups(self) -> None:
        """Release the group references and captured graphs of the Runners built from the artifact; the groups are bound again with :meth:`bind_group`."""
        self.artifact.release_groups()

    def function(self, name: str) -> ArtifactFunction:
        return ArtifactFunction(self, name)


class ArtifactFunction(ScheduleFunction):
    """Execute one entry of a :class:`LoadedArtifact`.

    The entry's planned schedule, kernels, constants and materials come from the artifact, whose Runners share them; ``schedule`` carries only the entry's inputs and outputs. The entry named ``<name>.graphs``, when present, holds the same schedule planned with Graph segments, which :meth:`graphed` runs.
    """

    def __init__(
        self,
        loaded: LoadedArtifact,
        name: str,
        *,
        graphs: bool = False,
        adaptive: bool = False,
    ) -> None:
        record = loaded.manifest["entries"][name]
        super().__init__(
            Schedule(
                code=None,
                int_registers=0,
                float_registers=0,
                inputs=tuple((kind, item) for kind, item in record["inputs"]),
                output_buffers=tuple(record["output_buffers"]),
                outputs=tuple((kind, item) for kind, item in record["outputs"]),
                bindings=(),
                objects=(),
                graphs=graphs,
            ),
            arena=True,
            graphs=graphs,
            adaptive=adaptive,
            shared=True,
        )
        self.loaded = loaded
        self.name = name
        devices = [
            loaded.place(device)
            for device, size in (record.get("arena_bytes") or {}).items()
            if size
        ]
        if len(devices) == 1 and devices[0].type == "cuda":
            self._device = devices[0].index or 0
        self._planned = self.schedule

    def with_materials(
        self, materials: Mapping[str, object]
    ) -> ArtifactFunction:
        """Bind ``materials`` in the artifact and return a function whose Runners read them.

        Runners built before keep the materials they were built with.
        """
        self.loaded.bind(materials)
        return ArtifactFunction(
            self.loaded, self.name, graphs=self.graphs, adaptive=self.adaptive
        )

    def graphed(
        self, key: object = None, *, adaptive: bool = False
    ) -> ScheduleFunction:
        function = self._graphed.get(key)
        if function is None:
            name = f"{self.name}.graphs"
            function = self._graphed[key] = (
                ArtifactFunction(
                    self.loaded, name, graphs=True, adaptive=adaptive
                )
                if name in self.loaded.manifest["entries"]
                else self
            )
        return function

    def runner(self, *, private: bool = False) -> Any:
        mode = ("auto" if self.adaptive else "on") if self.graphs else "off"
        artifact = self.loaded.artifact
        if private and self._device is not None:
            if self._private is None:
                self._private = artifact.runner(
                    self.name, None, mode, PROFILE_SEGMENTS
                )
            return self._private
        if self._runner is None:
            if self._device is not None:
                self._arena = shared_arena(self._device)
            self._runner = artifact.runner(
                self.name, self._arena, mode, PROFILE_SEGMENTS
            )
        return self._runner


def direct_call(
    schedule: Schedule,
) -> Callable[..., tuple[object, ...]] | None:
    """Return a function that calls the single operator of ``schedule`` directly, or None.

    A schedule that consists of one operator call on its inputs and link-time constants and returns that call's results needs no Runner: for such Eager fragments the dispatcher call costs less host time than a Runner execution.
    """
    operation = schedule.code.single_call()
    if operation is None:
        return None
    name, kinds, values, results = operation
    if list(schedule.output_buffers) != list(cast(list, results)) or any(
        kind != "buffer" for kind, _ in schedule.outputs
    ):
        return None
    operator = resolve_operator(cast(str, name))
    returns = operator._schema.returns
    if any(item.alias_info is not None for item in returns):
        return None
    positions: dict[tuple[str, int], int] = {
        (kind, item): index
        for index, (kind, item) in enumerate(schedule.inputs)
    }
    constants = {
        buffer: binding.tensor
        for buffer, binding in schedule.bindings
        if isinstance(binding, Constant)
    }
    if len(constants) != len(schedule.bindings):
        return None

    def source(kind: int, item: object) -> tuple[int, object] | None:
        """Return (payload index, None) or (-1, constant) for one argument."""
        if kind == CONSTANT:
            return (-1, item)
        if kind == EMPTY_LIST:
            return (-1, [])
        if kind == BUFFER:
            buffer = cast(int, item)
            if ("buffer", buffer) in positions:
                return (positions[("buffer", buffer)], None)
            if buffer in constants:
                return (-1, constants[buffer])
            return None
        register = ("int" if kind == INT_REGISTER else "float", cast(int, item))
        return (positions[register], None) if register in positions else None

    arguments = []
    for kind, item in zip(cast(list, kinds), cast(list, values), strict=True):
        if kind == BUFFER_LIST:
            entries = [
                (-1, None) if buffer == -1 else source(BUFFER, buffer)
                for buffer in cast(list, item)
            ]
            if any(entry is None for entry in entries):
                return None
            arguments.append(("list", entries))
        else:
            entry = source(kind, item)
            if entry is None:
                return None
            arguments.append(("value", entry))
    unpack = len(returns) == 1 and str(returns[0].type).startswith("List")
    single = len(returns) == 1 and not unpack
    keywords = tuple(
        argument.name
        for argument in operator._schema.arguments
        if argument.kwarg_only
    )
    if not keywords and all(
        kind == "value" and entry[0] >= 0 for kind, entry in arguments
    ):
        indices = tuple(entry[0] for _, entry in arguments)
        if indices == tuple(range(len(schedule.inputs))):
            if single:
                return lambda *payloads: (operator(*payloads),)
            return lambda *payloads: tuple(operator(*payloads))

    def call(*payloads: object) -> tuple[object, ...]:
        args = [
            (payloads[entry[0]] if entry[0] >= 0 else entry[1])
            if kind == "value"
            else [
                payloads[index] if index >= 0 else value
                for index, value in entry
            ]
            for kind, entry in arguments
        ]
        if keywords:
            count = len(args) - len(keywords)
            output = operator(
                *args[:count], **dict(zip(keywords, args[count:], strict=True))
            )
        else:
            output = operator(*args)
        return (output,) if single else tuple(output)

    return call


PROFILE_SEGMENTS = False
"""Whether Graph Runners built from now on record device times of their segments' direct runs and replays for ``segment_stats``."""

_SHARED_ARENAS: dict[int, weakref.ref[Any]] = {}
_ACTIVE_SHARED: collections.Counter[int] = collections.Counter()
"""Shared executions in progress per CUDA device."""


def shared_arena(device: int) -> Any:
    """Return the ``torch.classes.fhelium.Arena`` shared by the compiled schedules on one CUDA device.

    It grows to the largest arena requirement of the Runners that use it; a growth makes each of them derive its arena views again and capture its Graph segments again at its next execution. The functions whose Runners use it keep it alive, so its memory returns to the caching allocator once they are all released.
    """
    reference = _SHARED_ARENAS.get(device)
    arena = None if reference is None else reference()
    if arena is None:
        arena = _classes().Arena(device)
        _SHARED_ARENAS[device] = weakref.ref(arena)
    return arena


_FUNCTIONS: weakref.WeakSet[ScheduleFunction] = weakref.WeakSet()


def detach_returned_outputs() -> None:
    """Move the outputs of schedule executions that callers still reference out of Runner-owned storage and the shared arenas, as the next execution of each Runner would."""
    for function in list(_FUNCTIONS):
        for runner in (function._runner, function._private):
            if runner is not None:
                runner.detach_outputs()


def compiled_execution_bytes(device: int) -> int:
    """Return the device memory that compiled schedules hold on one CUDA device: the shared arena and the CUDA Graph pool of its Runners."""
    reference = _SHARED_ARENAS.get(device)
    arena = None if reference is None else reference()
    if arena is None:
        return 0
    return int(arena.bytes()) + int(arena.graph_pool_bytes())


def _realize(
    schedule: Schedule,
    materials: Mapping[str, object],
    resources: Sequence[object],
    arena: Any = None,
    *,
    adaptive: bool = False,
) -> Any:
    code, kernels, calls = _construction(schedule)
    bound = [
        (buffer, _bound_value(binding, materials, resources))
        for buffer, binding in schedule.bindings
    ]
    return code.build(
        kernels,
        [
            cast(CalledSchedule, schedule.objects[index]).runner(arena)
            for index in calls
        ],
        [buffer for buffer, _ in bound],
        [value for _, value in bound],
        [group_name(group.resource) for group in schedule.groups],
        arena,
        ("auto" if adaptive else "on") if schedule.graphs else "off",
        PROFILE_SEGMENTS,
    )


def _construction(schedule: Schedule) -> tuple[Any, list[Any], list[int]]:
    """Return the ScheduleCode of ``schedule``, its kernel records and the objects of its called schedules, encoding them at the first request.

    Kernels compile or load from Triton's cache here, at the first launch of each kernel and signature.
    """
    if schedule._construction:
        return schedule._construction[0]
    classes = _classes()
    kernels: list[Any] = []
    slots: dict[tuple[int, object], tuple[int, tuple[int, ...]]] = {}
    launches: list[tuple[int, tuple[int, ...]]] = []
    calls: list[int] = []
    positions: dict[int, int] = {}
    callees: list[str] = []
    for event in schedule.code.references():
        if event[0] == "launch":
            _, index, signature = event
            key = (index, signature)
            slot = slots.get(key)
            if slot is None:
                record = schedule.objects[index].record(*signature)
                slot = slots[key] = (len(kernels), record.runtime_positions)
                kernels.append(classes.Kernel(*record.arguments()))
            launches.append(slot)
        elif event[0] == "call":
            position = positions.get(event[1])
            if position is None:
                position = positions[event[1]] = len(calls)
                calls.append(event[1])
            callees.append(str(position))
    buffers, code, strings, _, _ = schedule.code.encode(launches, callees)
    construction = (
        classes.ScheduleCode(
            torch.frombuffer(bytearray(buffers), dtype=torch.int64),
            torch.frombuffer(bytearray(code), dtype=torch.int64),
            strings,
            schedule.int_registers,
            schedule.float_registers,
            [item for kind, item in schedule.inputs if kind == "buffer"],
            [item for kind, item in schedule.inputs if kind == "int"],
            [item for kind, item in schedule.inputs if kind == "float"],
            list(schedule.read_in_place),
            list(schedule.output_buffers),
        ),
        kernels,
        calls,
    )
    schedule._construction.append(construction)
    return construction


def _bound_value(
    binding: object,
    materials: Mapping[str, object],
    resources: Sequence[object],
) -> torch.Tensor:
    if isinstance(binding, Material):
        return cast(torch.Tensor, materials[binding.symbol])
    if isinstance(binding, Constant):
        return binding.tensor
    if isinstance(binding, State):
        resource = binding.resource
        if isinstance(resource, Resources):
            selected = resources[resource.indices[0]]
            resource = selected.value if resource.value else selected  # type: ignore[attr-defined]
        return cast(torch.Tensor, getattr(resource, binding.field))
    raise TypeError(f"Unsupported buffer binding {binding!r}")


__all__ = [
    "release_groups",
    "ArtifactFunction",
    "CalledSchedule",
    "Constant",
    "LoadedArtifact",
    "Material",
    "PythonCallee",
    "Resources",
    "Schedule",
    "ScheduleFunction",
    "State",
    "compiled_execution_bytes",
    "direct_call",
]

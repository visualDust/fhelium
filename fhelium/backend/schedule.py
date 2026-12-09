"""Translate MLIR ``exec`` functions into Runner schedules.

An ``exec`` function is the lowered form of one linked function of a compiled module or of one Eager operation call: its arguments are Tensor buffers and host scalars, and its operations call operators, launch kernels, allocate, view, copy and zero buffers, read materials, constants and resource state, run collectives and call other ``exec`` functions or Python implementations. Kernels, launch signatures, Python callables, live resources and link-time constant Tensors are entries of an :class:`ObjectTable` that the operations reference by index.

:func:`instantiate` composes lowered fragment bodies and calls of other functions into one function per linked function. :func:`schedule_functions` translates functions into :class:`~fhelium.backend.runner.Schedule` tables in native code and returns one :class:`NativeScheduleFunction` per function; :func:`fragment_function` does the same for one Eager fragment. A schedule's asynchronous transfers, CPU worker tasks, storage classes, arena offsets and Graph segments are planned natively when its function first builds an arena Runner.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from .runner import (
    CalledSchedule,
    Constant,
    Group,
    Material,
    PythonCallee,
    Schedule,
    ScheduleFunction,
    State,
    direct_call,
)

if TYPE_CHECKING:
    from fhelium._mlir import ir

    from .lowering import Fragment


def _native() -> Any:
    from fhelium._mlir._mlir_libs import _fhelium_schedule

    return _fhelium_schedule


def register_exec_dialects(context: ir.Context) -> None:
    """Load the ``exec``, ``scf``, ``arith`` and ``func`` dialects into ``context``."""
    _native().register_dialects(context)


class ObjectTable:
    """Append-only table of the Python objects that ``exec`` operations reference by index.

    One table serves every function of a module; :meth:`index` returns the position of an object, adding it on first use, by identity.
    """

    def __init__(self) -> None:
        self.objects: list[object] = []
        self._indices: dict[int, int] = {}

    def index(self, value: object) -> int:
        index = self._indices.get(id(value))
        if index is None:
            index = self._indices[id(value)] = len(self.objects)
            self.objects.append(value)
        return index


@dataclass(frozen=True)
class OverlapReport:
    """What overlap planning changed in one schedule.

    ``moved`` lists early-issued transfers as (original, issued-after) top-level positions, where -1 is the start of the schedule; ``transfers`` counts asynchronous transfers by direction (``h2d``, ``d2h``, and ``comm`` for collectives); ``tasks`` counts the CPU work items run on the worker lane.
    """

    moved: tuple[tuple[int, int], ...] = ()
    transfers: tuple[tuple[str, int], ...] = ()
    tasks: int = 0


@dataclass(frozen=True)
class PlanReport:
    """Arena bytes per device, arena buffer count, Graph segment count and output region bytes of a planned schedule, with its :class:`OverlapReport`."""

    arena_bytes: tuple[tuple[str, int], ...]
    arena_buffers: int
    segments: int
    output_bytes: int = 0
    overlap: OverlapReport = OverlapReport()


HOST_READS = frozenset(
    {
        "aten::item",
        "aten::_local_scalar_dense",
        "aten::nonzero",
        "aten::nonzero_static",
        "aten::masked_select",
        "aten::unique",
        "aten::_unique",
        "aten::_unique2",
        "aten::unique_consecutive",
        "aten::unique_dim",
        "aten::equal",
        "aten::is_nonzero",
        "aten::allclose",
        "aten::_assert_async",
    }
)
"""ATen operators that read device values on the host; a Graph segment cannot contain them."""


def instantiate(
    module: ir.Module,
    name: str,
    argument_types: Sequence[str],
    fragments: Sequence[str],
    calls: object,
    outputs: Sequence[int],
    *,
    callees: Sequence[str] = (),
    read_in_place: Sequence[bool] = (),
    materials: Sequence[str] = (),
) -> None:
    """Add the ``exec`` function ``name`` to ``module`` from fragment bodies and function calls.

    ``argument_types`` are the MLIR types of the function arguments, which take value ids ``0`` to ``len(argument_types) - 1``. ``calls`` is an int64 sequence (a list, ``bytes`` or any int64 buffer) holding per operation ``fragment, operand count, operand ids, result count, result ids``: fragment ``k >= 0`` clones the body of ``fragments[k]`` with the operands as its arguments, and ``-(k + 1)`` calls ``callees[k]``. ``outputs`` are the returned value ids and ``read_in_place`` marks arguments whose storage Graph segments read at its address, such as keys, plaintexts and tables. An id whose ``materials`` entry is a nonempty symbol reads that material (``exec.material``) instead of being a function argument; the remaining ids become the arguments in id order.
    """
    _native().instantiate(
        module.operation,
        name,
        list(argument_types),
        list(fragments),
        calls,
        list(outputs),
        list(callees),
        [bool(flag) for flag in read_in_place],
        list(materials),
    )


# Translation ---------------------------------------------------------------------


def _alias(argument: Any) -> tuple[bool, tuple[str, ...]] | None:
    info = argument.alias_info
    return (
        None if info is None else (bool(info.is_write), tuple(info.before_set))
    )


def _schema_info(schema: str) -> tuple[list, list, bool]:
    from .lowering import resolve_operator

    operator = resolve_operator(schema)
    return (
        [_alias(argument) for argument in operator._schema.arguments],
        [_alias(result) for result in operator._schema.returns],
        schema.split(".")[0] in HOST_READS
        or torch.Tag.cudagraph_unsafe in operator.tags,
    )


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name.removeprefix("torch."))


def _translate(
    module: ir.Module, names: Sequence[str], table: ObjectTable
) -> Any:
    from .lowering import torch_constant_value

    return _native().translate(
        module.operation,
        list(names),
        _schema_info,
        table.objects,
        torch_constant_value,
        _dtype,
        torch.device,
    )


class _Module:
    """Translated ``exec`` functions of one module and their schedule functions."""

    def __init__(
        self,
        native: Any,
        table: ObjectTable,
        materials: Mapping[str, object],
        resources: Sequence[object],
        describe: Callable[[object], object],
        externals: Mapping[str, Any] = {},
    ) -> None:
        self.native = native
        # Functions that the module declares without a body, by name: schedule
        # functions that another module or artifact provides.
        self.externals = dict(externals)
        self.table = table
        self.materials = materials
        self.resources = tuple(resources)
        self.describe = describe
        self._functions: dict[
            tuple[str, tuple[int, ...]], NativeScheduleFunction
        ] = {}

    def function(
        self, name: str, destinations: tuple[int, ...] = ()
    ) -> NativeScheduleFunction:
        """Return the schedule function of callee ``name``, which keeps only the materials it binds, or the function that :attr:`externals` provides for it."""
        external = self.externals.get(name)
        if external is not None:
            return external
        key = (name, tuple(destinations))
        function = self._functions.get(key)
        if function is None:
            schedule = self.schedule(
                self.native.schedule(name, list(destinations))
            )
            symbols = {
                binding.symbol
                for _, binding in schedule.bindings
                if isinstance(binding, Material)
            }
            function = self._functions[key] = NativeScheduleFunction(
                self,
                key,
                schedule,
                {
                    symbol: self.materials[symbol]
                    for symbol in symbols
                    if symbol in self.materials
                },
                self.resources,
                arena=True,
                shared=True,
            )
            self.link(schedule)
        return function

    def link(self, schedule: Schedule) -> None:
        """Create the callee functions that ``schedule`` reaches."""
        for item in schedule.objects:
            if isinstance(item, CalledSchedule):
                self.function(item.name, item.destinations)

    def schedule(
        self, table: tuple, objects: tuple[Any, ...] | None = None
    ) -> Schedule:
        (
            code,
            int_registers,
            float_registers,
            inputs,
            output_buffers,
            outputs,
            bindings,
            entries,
            groups,
            read_in_place,
            fixed_rank,
            graphs,
        ) = table
        entry = self.table.objects
        if objects is None:
            converted: list[Any] = []
            for item in entries:
                if item[0] == "kernel":
                    converted.append(entry[item[1]])
                elif item[0] == "call":
                    converted.append(
                        CalledSchedule(self, item[1], tuple(item[2]))
                    )
                else:
                    converted.append(
                        PythonCallee(cast(Any, entry[item[1]]), item[2])
                    )
            objects = tuple(converted)
        bound = []
        for binding in bindings:
            if binding[1] == "material":
                bound.append((binding[0], Material(binding[2])))
            elif binding[1] == "constant":
                bound.append(
                    (
                        binding[0],
                        Constant(cast(torch.Tensor, entry[binding[2]])),
                    )
                )
            else:
                bound.append(
                    (
                        binding[0],
                        State(self.describe(entry[binding[2]]), binding[3]),
                    )
                )
        declared = []
        for index in groups:
            resource = entry[index]
            declared.append(
                Group(
                    cast(str, getattr(resource, "symbol", "world")),
                    cast(Any, getattr(resource, "value", resource)).size,
                    resource,
                )
            )
        return Schedule(
            code,
            int_registers,
            float_registers,
            inputs,
            output_buffers,
            outputs,
            tuple(bound),
            objects,
            graphs=graphs,
            groups=tuple(declared),
            fixed_rank=fixed_rank,
            read_in_place=read_in_place,
        )


class NativeScheduleFunction(ScheduleFunction):
    """Schedule function of a translated ``exec`` function; with ``arena``, its schedule is planned natively when the Runner is built."""

    def __init__(
        self,
        module: _Module,
        key: tuple[str, tuple[int, ...]],
        schedule: Schedule,
        materials: Mapping[str, object] = {},
        resources: Sequence[object] = (),
        **options: Any,
    ) -> None:
        super().__init__(schedule, materials, resources, **options)
        self._module = module
        self._key = key

    def with_materials(
        self, materials: Mapping[str, object]
    ) -> ScheduleFunction:
        return NativeScheduleFunction(
            self._module,
            self._key,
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
        function = self._graphed.get(key)
        if function is None:
            function = self._graphed[key] = NativeScheduleFunction(
                self._module,
                self._key,
                self.schedule,
                self.materials,
                self.resources,
                graphs=True,
                adaptive=adaptive,
                shared=self.shared,
            )
        return function

    def _schedule(self) -> Schedule:
        if self._planned is None and self.arena:
            name, destinations = self._key
            (
                table,
                (arena_bytes, arena_buffers, segments, output_bytes),
                (
                    moved,
                    transfers,
                    tasks,
                ),
            ) = self._module.native.plan(name, list(destinations), self.graphs)
            self.plan = PlanReport(
                arena_bytes,
                arena_buffers,
                segments,
                output_bytes,
                OverlapReport(moved, transfers, tasks),
            )
            devices = [torch.device(name) for name, size in arena_bytes if size]
            if self.shared and len(devices) == 1 and devices[0].type == "cuda":
                self._device = devices[0].index or 0
            self._planned = self._module.schedule(table, self.schedule.objects)
        return super()._schedule()


def schedule_functions(
    module: ir.Module,
    table: ObjectTable,
    *,
    names: Sequence[str],
    materials: Mapping[str, object] = {},
    resources: Sequence[object] = (),
    describe: Callable[[object], object] = lambda value: value,
    externals: Mapping[str, Any] = {},
) -> dict[str, ScheduleFunction]:
    """Translate the ``exec`` functions ``names`` of ``module`` and return their schedule functions.

    Functions that ``names`` call through ``exec.call`` are translated as well. ``materials`` binds ``exec.material`` symbols and ``resources`` the :class:`~fhelium.backend.runner.Resources` selections of state bindings; ``describe`` returns the recorded form of a live resource bound to state buffers. ``externals`` provides the functions that ``module`` declares without a body, by name: objects with the ``runner(private=True)`` of a schedule function, whose Runner takes the declared inputs. Each function keeps non-escaping allocations in the shared arena of its device; :meth:`~fhelium.backend.runner.ScheduleFunction.graphed` returns its CUDA Graph form.
    """
    linked = _Module(
        _translate(module, names, table),
        table,
        materials,
        resources,
        describe,
        externals,
    )
    functions = {}
    for name in names:
        schedule = linked.schedule(linked.native.schedule(name, []))
        functions[name] = NativeScheduleFunction(
            linked,
            (name, ()),
            schedule,
            materials,
            resources,
            arena=True,
            shared=True,
        )
        linked.link(schedule)
    # Callers own their materials; rebinding them releases the link-time values.
    linked.materials = {}
    return functions


_CONTEXT: list[Any] = []
_CONTEXT_LOCK = threading.Lock()


def fragment_function(
    fragment: Fragment, *, direct: bool = True
) -> Callable[..., tuple[object, ...]]:
    """Return the function of a lowered Eager fragment.

    The fragment is translated in one MLIR context that every fragment of the process shares. With ``direct``, a fragment consisting of one operator call that returns its results calls the operator directly (:func:`~fhelium.backend.runner.direct_call`); every other fragment runs on a Runner whose temporaries return to the caching allocator after each call.
    """
    from fhelium._mlir import ir

    table = ObjectTable()
    text = fragment.to_mlir(table, "fragment", private=False)
    with _CONTEXT_LOCK:
        if not _CONTEXT:
            context = ir.Context()
            register_exec_dialects(context)
            _CONTEXT.append(context)
        with _CONTEXT[0]:
            native = _translate(ir.Module.parse(text), ("fragment",), table)
    linked = _Module(native, table, {}, (), lambda value: value)
    schedule = linked.schedule(native.schedule("fragment", []))
    call = direct_call(schedule) if direct else None
    if call is not None:
        return call
    linked.link(schedule)
    return NativeScheduleFunction(linked, ("fragment", ()), schedule)


__all__ = [
    "HOST_READS",
    "NativeScheduleFunction",
    "ObjectTable",
    "OverlapReport",
    "PlanReport",
    "fragment_function",
    "instantiate",
    "register_exec_dialects",
    "schedule_functions",
]

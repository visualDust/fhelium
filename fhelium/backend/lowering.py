"""Lower registered operations to ``exec`` functions.

An implementation's ``lower`` receives its Tensor operands as layout-carrying placeholder Tensors and writes ordinary PyTorch and native operator calls on them. :class:`ExecBuilder` records each call as an operation of the MLIR ``exec`` dialect: operators that read placeholders become ``exec.call_op``, view operators become static ``exec.view`` operations, allocation operators become ``exec.alloc``/``exec.zero``, and operators whose Tensor inputs are all link-time constants run once while lowering and become ``exec.constant`` buffers. Kernel launches, Python calls, collectives and mutable resource state are recorded through the builder's methods.

Lowering runs once per operation and operand layout: link lowers the operations of a compiled module, and Eager caches one :class:`Fragment` per operation, attributes and operand layouts. A fragment prints as an ``exec`` function (:meth:`Fragment.to_mlir`); :mod:`fhelium.backend.schedule` translates ``exec`` functions into Runner schedules.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Generator, Hashable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

if TYPE_CHECKING:
    from .schedule import ObjectTable


aten = torch.ops.aten

_ALLOCATIONS: dict[object, bool] = {
    aten.empty.memory_format: False,
    aten.empty_strided.default: False,
    aten.empty_like.default: False,
    aten.new_empty.default: False,
    aten.new_empty_strided.default: False,
    aten.zeros.default: True,
    aten.zeros_like.default: True,
    aten.new_zeros.default: True,
}
"""Allocation operators and whether they zero their result."""

_COPIES = {aten.copy_.default}
_ZEROS = {aten.zero_.default}


class HostScalar(float):
    """Real scalar supplied when a lowered fragment runs.

    Lowering passes it to operators like a Python ``float``; the recorded call reads the fragment input at ``index``.
    """

    index: int

    def __new__(cls, value: float, index: int) -> HostScalar:
        scalar = super().__new__(cls, value)
        scalar.index = index
        return scalar


class HostInt(int):
    """Integer supplied when a lowered fragment runs; see :class:`HostScalar`."""

    index: int

    def __new__(cls, value: int, index: int) -> HostInt:
        scalar = super().__new__(cls, value)
        scalar.index = index
        return scalar


_HOST = (HostScalar, HostInt)


@dataclass(frozen=True)
class Layout:
    """Static Tensor layout: sizes, element strides, dtype and device."""

    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device

    @classmethod
    def of(cls, tensor: torch.Tensor) -> Layout:
        return cls(
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
        )


def layout_key(tensor: torch.Tensor) -> tuple[object, ...]:
    """Return the hashable layout of one runtime Tensor."""
    # Metadata reads bypass Torch function modes such as a default-device
    # context, which otherwise dominate the cost of a per-call cache key.
    with torch._C.DisableTorchFunction():
        return (tensor.shape, tensor.stride(), tensor.dtype, tensor.device)


class LoweringError(RuntimeError):
    """A lowered operation reads Tensor data or writes a link-time constant."""


_ACTIVE: ContextVar[ExecBuilder | None] = ContextVar(
    "fhelium_exec_builder", default=None
)


def active_builder() -> ExecBuilder | None:
    """Return the builder recording the current lowering, if any."""
    return _ACTIVE.get()


@contextmanager
def isolated() -> Generator[None, None, None]:
    """Suspend recording of an enclosing lowering, for link-time work or a nested schedule."""
    from torch.utils._python_dispatch import _disable_current_modes

    token = _ACTIVE.set(None)
    try:
        with _disable_current_modes():
            yield
    finally:
        _ACTIVE.reset(token)


class _TraceMode(TorchDispatchMode):
    def __init__(self, builder: ExecBuilder) -> None:
        super().__init__()
        self.builder = builder

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return self.builder._dispatch(func, args, kwargs or {})


class _HostArgumentMode(TorchFunctionMode):
    """Carry host-scalar markers across PyTorch's argument conversion.

    Operator arguments reach the dispatch mode as plain Python numbers. This mode records which schema arguments held :class:`HostScalar` or :class:`HostInt` values so the dispatched call can restore them.
    """

    def __init__(self, builder: ExecBuilder) -> None:
        super().__init__()
        self.builder = builder

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if _ACTIVE.get() is not self.builder or not any(
            isinstance(leaf, _HOST) for leaf in tree_flatten((args, kwargs))[0]
        ):
            return func(*args, **kwargs)
        overload = func
        if isinstance(
            func, torch._ops.OpOverloadPacket
        ) and func.overloads() == ["default"]:
            overload = func.default
        if not isinstance(overload, torch._ops.OpOverload):
            raise LoweringError(
                f"Pass runtime host scalars to operator overloads, not {func}"
            )
        schema = overload._schema
        marked = {
            argument.name: value
            for argument in schema.arguments
            for value in (
                _schema_argument(schema, args, kwargs, argument.name),
            )
            if any(isinstance(leaf, _HOST) for leaf in tree_flatten(value)[0])
        }
        self.builder._pending.append((overload, marked))
        try:
            return overload(*args, **kwargs)
        finally:
            self.builder._pending.pop()


def _schema_argument(schema, args, kwargs, name: str) -> object:
    for index, argument in enumerate(schema.arguments):
        if argument.name != name:
            continue
        if not argument.kwarg_only and index < len(args):
            return args[index]
        if name in kwargs:
            return kwargs[name]
        return argument.default_value
    raise KeyError(name)


def _with_arguments(schema, args, kwargs, values: dict[str, object]):
    args = list(args)
    kwargs = dict(kwargs)
    for index, argument in enumerate(schema.arguments):
        if argument.name not in values:
            continue
        if not argument.kwarg_only and index < len(args):
            args[index] = values[argument.name]
        else:
            kwargs[argument.name] = values[argument.name]
    return tuple(args), kwargs


# Recorded exec operations ------------------------------------------------------


def mlir_string(value: str) -> str:
    """Return ``value`` as an MLIR string literal."""
    out = ['"']
    for byte in value.encode():
        if byte in (0x22, 0x5C) or not 0x20 <= byte < 0x7F:
            out.append(f"\\{byte:02X}")
        else:
            out.append(chr(byte))
    out.append('"')
    return "".join(out)


def mlir_float(value: float) -> str:
    """Return ``value`` as an ``f64`` MLIR attribute with its IEEE-754 bits."""
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return f"0x{bits:016X} : f64"


def _sequence(values: Sequence[int]) -> str:
    return "[" + ", ".join(map(str, values)) + "]"


_BUFFER_TYPES: dict[tuple[object, ...], str] = {}


def buffer_type(storage: str, tensor: torch.Tensor) -> str:
    """Return the ``!exec.buffer`` type of a buffer with the static layout of ``tensor``."""
    key = (
        storage,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )
    text = _BUFFER_TYPES.get(key)
    if text is None:
        text = _BUFFER_TYPES[key] = (
            f"!exec.buffer<{mlir_string(storage)}, {_sequence(key[1])}, "
            f"{_sequence(key[2])}, {mlir_string(str(tensor.dtype))}, "
            f"{mlir_string(str(tensor.device))}>"
        )
    return text


GROUP_TYPE = '!exec.resource<"process-group">'


class Value:
    """SSA value of a recorded ``exec`` operation or function argument with its MLIR type."""

    __slots__ = ("type", "owner", "uses")

    def __init__(self, value_type: str, owner: Operation | None = None) -> None:
        self.type = value_type
        self.owner = owner
        self.uses = 0


@dataclass(frozen=True)
class ObjectAttribute:
    """``i64`` attribute holding the object-table index of ``value``."""

    value: object


class Operation:
    """One recorded ``exec`` operation.

    ``attributes`` maps names to MLIR attribute text, or to an :class:`ObjectAttribute` resolved against the object table when the operation prints. ``pure`` operations are removed when their results are unused.
    """

    __slots__ = ("name", "operands", "results", "attributes", "pure")

    def __init__(
        self,
        name: str,
        operands: Sequence[Value],
        result_types: Sequence[str],
        attributes: Mapping[str, object],
        pure: bool,
    ) -> None:
        self.name = name
        self.operands = tuple(operands)
        for operand in self.operands:
            operand.uses += 1
        self.results = tuple(Value(t, self) for t in result_types)
        self.attributes = attributes
        self.pure = pure


def remove_dead_operations(
    operations: list[Operation], outputs: Sequence[Value]
) -> list[Operation]:
    """Return ``operations`` without the pure operations whose results neither another operation nor ``outputs`` use."""
    for value in outputs:
        value.uses += 1
    kept: list[Operation] = []
    for operation in reversed(operations):
        if operation.pure and not any(
            result.uses for result in operation.results
        ):
            for operand in operation.operands:
                operand.uses -= 1
            continue
        kept.append(operation)
    for value in outputs:
        value.uses -= 1
    kept.reverse()
    return kept


def print_function(
    name: str,
    arguments: Sequence[Value],
    operations: Sequence[Operation],
    outputs: Sequence[Value],
    table: ObjectTable,
    *,
    private: bool = False,
    read_in_place: Sequence[bool] = (),
) -> str:
    """Print recorded operations as the MLIR ``func.func @name`` in generic operation form."""
    names: dict[int, str] = {}

    def define(value: Value) -> str:
        text = names[id(value)] = f"%{len(names)}"
        return text

    header = []
    for index, argument in enumerate(arguments):
        flag = (
            " {exec.read_in_place}"
            if index < len(read_in_place) and read_in_place[index]
            else ""
        )
        header.append(f"{define(argument)}: {argument.type}{flag}")
    lines = []
    for operation in operations:
        operands = ", ".join(names[id(v)] for v in operation.operands)
        operand_types = ", ".join(v.type for v in operation.operands)
        defined = ", ".join(define(result) for result in operation.results)
        prefix = f"{defined} = " if defined else ""
        properties = ""
        if operation.attributes:
            properties = (
                " {"
                + ", ".join(
                    f"{key} = "
                    + (
                        f"{table.index(value.value)} : i64"
                        if isinstance(value, ObjectAttribute)
                        else cast(str, value)
                    )
                    for key, value in operation.attributes.items()
                )
                + "}"
            )
        result_types = ", ".join(result.type for result in operation.results)
        lines.append(
            f'{prefix}"{operation.name}"({operands}){properties} : ({operand_types}) -> ({result_types})'
        )
    returned = ", ".join(names[id(v)] for v in outputs)
    returned_types = ", ".join(v.type for v in outputs)
    lines.append(f'"func.return"({returned}) : ({returned_types}) -> ()')
    visibility = "private " if private else ""
    body = "\n  ".join(lines)
    return f"func.func {visibility}@{name}({', '.join(header)}) -> ({returned_types}) {{\n  {body}\n}}\n"


def _argument_text(value: object) -> str | None:
    """MLIR attribute text of one constant operator argument."""
    if value is None:
        return "unit"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return f"{value} : i64"
    if isinstance(value, float):
        return mlir_float(value)
    if isinstance(value, str):
        return mlir_string(value)
    for kind, types in _TORCH_CONSTANTS:
        if isinstance(value, types):
            return (
                f"#exec.torch<{mlir_string(kind)}, {mlir_string(str(value))}>"
            )
    return None


_TORCH_CONSTANTS = (
    ("dtype", torch.dtype),
    ("device", torch.device),
    ("layout", torch.layout),
    ("memory_format", torch.memory_format),
)


def torch_constant_value(kind: str, value: str) -> object:
    """Decode a PyTorch constant operator argument."""
    if kind == "device":
        return torch.device(value)
    return getattr(torch, value.removeprefix("torch."))


@dataclass
class ExecBuilder:
    """Record ``exec`` operations for operations lowered at one insertion point.

    ``constants`` holds the link-time constant Tensors the recorded operations read, and ``launches`` the recorded kernels with their warm signatures: dtypes for Tensor arguments, values otherwise.
    """

    operations: list[Operation] = field(default_factory=list)
    constants: list[torch.Tensor] = field(default_factory=list)
    fake_mode: FakeTensorMode = field(
        default_factory=lambda: FakeTensorMode(allow_non_fake_inputs=False)
    )
    _buffers: dict[int, tuple[torch.Tensor, Value]] = field(
        default_factory=dict
    )
    _constant_buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )
    _host: dict[int, Value] = field(default_factory=dict)
    _groups: dict[int, Value] = field(default_factory=dict)
    _memo: dict[Hashable, Any] = field(default_factory=dict)
    _pending: list[tuple[Any, dict[str, object]]] = field(default_factory=list)
    _host_mode: bool = False
    launches: list[tuple[Any, tuple[object, ...]]] = field(default_factory=list)
    destinations: bool = False
    """Record functional operator calls that have a destination-passing overload as an allocation and a call of that overload, so that a planned schedule can place their results in its arena."""

    # Placeholders -------------------------------------------------------

    def placeholder(self, value: Value, layout: torch.Tensor) -> torch.Tensor:
        """Bind one SSA value to a placeholder with the static layout of ``layout``."""
        with self.fake_mode:
            fake = torch.empty_strided(
                tuple(layout.shape),
                tuple(layout.stride()),
                dtype=layout.dtype,
                device=layout.device,
            )
        self._buffers[id(fake)] = (fake, value)
        return fake

    def fake(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return a placeholder Tensor with the layout of ``tensor``."""
        return self.fake_mode.from_tensor(tensor, static_shapes=True)

    def like(
        self, tensor: torch.Tensor, *, device: torch.device | None = None
    ) -> torch.Tensor:
        """Return an unbound placeholder with the layout of ``tensor``."""
        with self.fake_mode:
            return torch.empty_strided(
                tuple(tensor.shape),
                tuple(tensor.stride()),
                dtype=tensor.dtype,
                device=tensor.device if device is None else device,
            )

    def host_scalar(self, value: Value, sample: float) -> HostScalar:
        """Bind one host scalar SSA value for use as an operator argument."""
        index = len(self._host)
        self._host[index] = value
        return HostScalar(sample, index)

    def host_integer(self, value: Value, sample: int) -> HostInt:
        """Bind one host integer SSA value for use as an operator argument."""
        index = len(self._host)
        self._host[index] = value
        return HostInt(sample, index)

    def value(self, tensor: torch.Tensor | HostScalar | HostInt) -> Value:
        """Return the SSA value of a placeholder, host scalar or constant."""
        if isinstance(tensor, _HOST):
            return self._host[tensor.index]
        entry = self._buffers.get(id(tensor))
        if entry is not None:
            return entry[1]
        if isinstance(tensor, FakeTensor):
            raise LoweringError("Placeholder Tensor is not bound to a buffer")
        return self._constant(tensor)

    def is_placeholder(self, tensor: object) -> bool:
        return id(tensor) in self._buffers

    @contextmanager
    def tracing(self, *, host: bool = True) -> Generator[None, None, None]:
        """Record PyTorch operator calls and kernel launches made inside this context.

        ``host`` keeps host scalars passed to operators as runtime inputs (:meth:`host_arguments`); a lowering whose operands and attributes hold no host scalar leaves it off.
        """
        token = _ACTIVE.set(self)
        try:
            with _TraceMode(self):
                if host:
                    with self.host_arguments():
                        yield
                else:
                    yield
        finally:
            _ACTIVE.reset(token)

    @contextmanager
    def host_arguments(self) -> Generator[None, None, None]:
        """Keep :class:`HostScalar` and :class:`HostInt` operator arguments made inside this context as runtime inputs of the recorded calls."""
        if self._host_mode:
            yield
            return
        self._host_mode = True
        try:
            with _HostArgumentMode(self):
                yield
        finally:
            self._host_mode = False

    @contextmanager
    def suspended(self) -> Generator[None, None, None]:
        """Run link-time preparation on placeholders without recording it."""
        with isolated():
            yield

    def memo(self, key: Hashable, build: Callable[[], Any]) -> Any:
        """Return the value built once for ``key`` while lowering this schedule."""
        if key not in self._memo:
            with self.suspended():
                self._memo[key] = build()
        return self._memo[key]

    # Recorded primitives -----------------------------------------------

    def _append(
        self,
        name: str,
        operands: Sequence[Value] = (),
        result_types: Sequence[str] = (),
        attributes: Mapping[str, object] = {},
        *,
        pure: bool = False,
    ) -> Operation:
        operation = Operation(name, operands, result_types, attributes, pure)
        self.operations.append(operation)
        return operation

    def _result(
        self, operation: Operation, index: int, tensor: torch.Tensor
    ) -> torch.Tensor:
        self._buffers[id(tensor)] = (tensor, operation.results[index])
        return tensor

    def _constant(self, tensor: torch.Tensor) -> Value:
        entry = self._constant_buffers.get(id(tensor))
        if entry is not None:
            return self._buffers[id(entry[1])][1]
        self.constants.append(tensor)
        fake = self.fake(tensor)
        operation = self._append(
            "exec.constant",
            (),
            (buffer_type("material", tensor),),
            {"object": ObjectAttribute(tensor)},
            pure=True,
        )
        self._constant_buffers[id(tensor)] = (tensor, fake)
        self._result(operation, 0, fake)
        return operation.results[0]

    def _alloc(
        self, storage: str, fake: torch.Tensor, zero: bool
    ) -> torch.Tensor:
        operation = self._append(
            "exec.alloc", (), (buffer_type(storage, fake),), pure=True
        )
        self._result(operation, 0, fake)
        if zero:
            self._append("exec.zero", operation.results)
        return fake

    def alloc(
        self,
        sizes: Sequence[int],
        *,
        dtype: torch.dtype,
        device: torch.device | str,
        strides: Sequence[int] | None = None,
        zero: bool = False,
    ) -> torch.Tensor:
        """Allocate one schedule-owned buffer."""
        with self.fake_mode:
            fake = (
                torch.empty(tuple(sizes), dtype=dtype, device=device)
                if strides is None
                else torch.empty_strided(
                    tuple(sizes), tuple(strides), dtype=dtype, device=device
                )
            )
        return self._alloc("arena", fake, zero)

    def copy(self, target: torch.Tensor, source: torch.Tensor) -> None:
        """Copy ``source`` into the storage of ``target``."""
        self._check_writable(target)
        self._append("exec.copy", (self.value(target), self.value(source)))

    def state(self, resource: object, field_name: str) -> torch.Tensor:
        """Bind one mutable Tensor field of a live resource."""
        tensor = getattr(resource, field_name)
        fake = self.fake(tensor)
        operation = self._append(
            "exec.state",
            (),
            (buffer_type("state", tensor),),
            {
                "resource": ObjectAttribute(resource),
                "kind": mlir_string(type(resource).__name__),
                "field": mlir_string(field_name),
            },
            pure=True,
        )
        return self._result(operation, 0, fake)

    def _group(self, resource: object) -> Value:
        value = self._groups.get(id(resource))
        if value is None:
            value = self._groups[id(resource)] = self._append(
                "exec.resource",
                (),
                (GROUP_TYPE,),
                {"object": ObjectAttribute(resource)},
                pure=True,
            ).results[0]
        return value

    def group_query(self, kind: str, resource: object, sample: int) -> HostInt:
        """Read the ``rank`` or ``size`` of a bound process group when the schedule runs; ``sample`` is its value at link time."""
        operation = self._append(
            "exec.group_query",
            (self._group(resource),),
            ("index",),
            {"kind": mlir_string(kind)},
            pure=True,
        )
        return self.host_integer(operation.results[0], sample)

    def collective(
        self,
        kind: str,
        resource: object,
        inputs: Sequence[torch.Tensor],
        outputs: Sequence[torch.Tensor],
        options: Sequence[int] = (),
    ) -> None:
        """Run a collective of a bound process group that reads ``inputs`` and writes ``outputs``."""
        for output in outputs:
            self._check_writable(output)
        self._append(
            "exec.collective",
            (
                self._group(resource),
                *(self.value(item) for item in inputs),
                *(self.value(item) for item in outputs),
            ),
            (),
            {
                "kind": mlir_string(kind),
                "options": "["
                + ", ".join(f"{int(o)} : i64" for o in options)
                + "]",
                "input_count": f"{len(inputs)} : i64",
            },
        )

    def launch(
        self,
        kernel: object,
        arguments: Sequence[object],
        *,
        device: torch.device,
        grid: Sequence[int] = (),
    ) -> None:
        """Launch a prepared kernel whose Tensor arguments are buffers."""
        inputs: list[Value] = []
        encoded = (
            "[" + ", ".join(self._encode(a, inputs) for a in arguments) + "]"
        )
        signature = tuple(
            a.dtype if isinstance(a, torch.Tensor) else a for a in arguments
        )
        self.launches.append((kernel, signature))
        grid = tuple(grid) or tuple(cast(Any, kernel).grid)
        self._append(
            "exec.launch",
            inputs,
            (),
            {
                "kernel": ObjectAttribute(kernel),
                "signature": ObjectAttribute(signature),
                "device": f"{device.index or 0} : i64",
                "grid": "[" + ", ".join(f"{int(g)} : i64" for g in grid) + "]",
                "arguments": encoded,
            },
        )

    def python_call(
        self,
        function: Callable[..., Sequence[torch.Tensor]],
        inputs: Sequence[object],
        *,
        results: Sequence[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Call a Python function with the operands as positional arguments from the schedule.

        ``results`` gives placeholders with the layouts of the returned Tensors; when omitted, the function runs once on the placeholders to determine them.
        """
        values = [self.value(item) for item in inputs]  # type: ignore[arg-type]
        if results is None:
            with self.fake_mode:
                results = tuple(
                    function(*(self._as_fake(item) for item in inputs))
                )
        operation = self._append(
            "exec.python_call",
            values,
            [buffer_type("internal", tensor) for tensor in results],
            {"callee": ObjectAttribute(function)},
        )
        return tuple(
            self._result(operation, index, self.like(tensor))
            for index, tensor in enumerate(results)
        )

    def _check_writable(
        self, tensor: torch.Tensor | Sequence[torch.Tensor] | None
    ) -> None:
        if tensor is None:
            # An unset optional written argument.
            return
        if isinstance(tensor, (list, tuple)):
            for item in tensor:
                self._check_writable(item)
            return
        if id(tensor) in self._buffers:
            return
        raise LoweringError(
            "A lowered operation writes a link-time constant Tensor"
        )

    # Operator recording --------------------------------------------------

    def _encode(self, value: object, inputs: list[Value]) -> str:
        if isinstance(value, (torch.Tensor, *_HOST)):
            inputs.append(self.value(value))
            return f"#exec.ref<{len(inputs) - 1}>"
        if isinstance(value, (list, tuple)):
            return (
                "["
                + ", ".join(self._encode(item, inputs) for item in value)
                + "]"
            )
        text = _argument_text(value)
        if text is None:
            raise LoweringError(
                f"Unsupported operator argument of type {type(value).__name__}"
            )
        return text

    def _call(
        self, func, args, kwargs, fresh: Sequence[torch.Tensor]
    ) -> Operation:
        inputs: list[Value] = []
        encoded = (
            "["
            + ", ".join(
                self._encode(
                    _schema_argument(func._schema, args, kwargs, a.name), inputs
                )
                for a in func._schema.arguments
            )
            + "]"
        )
        return self._append(
            "exec.call_op",
            inputs,
            [buffer_type("internal", tensor) for tensor in fresh],
            {"schema": mlir_string(_schema_name(func)), "arguments": encoded},
            pure=bool(fresh) and _pure_operator(func),
        )

    def _dispatch(self, func, args, kwargs):
        if self._pending and self._pending[-1][0] is func:
            args, kwargs = _with_arguments(
                func._schema, args, kwargs, self._pending[-1][1]
            )
        leaves = tree_flatten((args, kwargs))[0]
        tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        traced = any(id(tensor) in self._buffers for tensor in tensors) or any(
            isinstance(leaf, _HOST) for leaf in leaves
        )
        if func in _ALLOCATIONS:
            return self._allocation(func, args, kwargs)
        if not traced:
            if any(isinstance(tensor, FakeTensor) for tensor in tensors):
                raise LoweringError(
                    "Placeholder Tensor is not bound to a buffer"
                )
            return func(*args, **kwargs)
        if func in _COPIES:
            self.copy(args[0], args[1])
            return args[0]
        if func in _ZEROS:
            self._check_writable(args[0])
            self._append("exec.zero", (self.value(args[0]),))
            return args[0]
        if self.destinations:
            if func is aten.clone.default:
                fake = cast(torch.Tensor, self._as_fake(args[0]))
                with self.fake_mode:
                    output = func(fake, **kwargs)
                result = self._alloc("arena", output, False)
                self.copy(result, args[0])
                return result
            destination = _destination_overload(func, _dispatch_key(tensors))
            if destination is not None:
                return self._into_destination(func, destination, args, kwargs)
            if (
                any(a.name == "workspace" for a in func._schema.arguments)
                and _schema_argument(func._schema, args, kwargs, "workspace")
                is None
            ):
                kwargs = {
                    **kwargs,
                    "workspace": self._workspace(func, args, kwargs, tensors),
                }
        fake_args, fake_kwargs = tree_map(self._as_fake, (args, kwargs))
        with self.fake_mode:
            output = func(*fake_args, **fake_kwargs)
        schema = func._schema
        returns = schema.returns
        written = [
            argument
            for argument in schema.arguments
            if argument.alias_info is not None and argument.alias_info.is_write
        ]
        views = bool(returns) and all(
            item.alias_info is not None and not item.alias_info.is_write
            for item in returns
        )
        if views and isinstance(output, torch.Tensor):
            return self._view(
                self._alias_source(schema, args, kwargs, returns[0]),
                output,
            )
        if views and isinstance(output, (list, tuple)):
            source = self._alias_source(schema, args, kwargs, returns[0])
            return type(output)(self._view(source, item) for item in output)
        for argument in written:
            self._check_writable(
                cast(
                    torch.Tensor,
                    _schema_argument(schema, args, kwargs, argument.name),
                )
            )
        if not written and not any(
            isinstance(item, torch.Tensor) for item in tree_flatten(output)[0]
        ):
            # Metadata queries return host values and record nothing.
            return output
        # Pair each output with its schema return: aliased returns are written
        # arguments, unaliased returns are fresh results of this call.
        multiple = isinstance(output, (list, tuple))
        items = list(output) if multiple else [output]
        aliases = (
            [item.alias_info for item in returns]
            if len(returns) == len(items)
            else [returns[0].alias_info if returns else None] * len(items)
        )
        fresh = [
            item
            for item, alias in zip(items, aliases, strict=True)
            if isinstance(item, torch.Tensor) and alias is None
        ]
        operation = self._call(func, args, kwargs, fresh)
        for index, tensor in enumerate(fresh):
            self._result(operation, index, tensor)
        bound = [
            item
            if alias is None
            else tree_map(
                lambda leaf: self._written_result(leaf, args, kwargs), item
            )
            for item, alias in zip(items, aliases, strict=True)
        ]
        return type(output)(bound) if multiple else bound[0]

    def record_call(self, func, args, kwargs, output: object) -> object:
        """Record a call of ``func`` whose ``output`` was computed outside tracing and return its placeholders.

        Placeholder arguments read their buffers and other Tensors become link-time constants. Every Tensor of ``output`` becomes a fresh result of the recorded call, in flattening order; the returned structure mirrors ``output`` with placeholders in their place.
        """
        leaves, spec = tree_flatten(output)
        fresh = [
            self.fake(leaf) for leaf in leaves if isinstance(leaf, torch.Tensor)
        ]
        operation = self._call(func, args, kwargs, fresh)
        for index, tensor in enumerate(fresh):
            self._result(operation, index, tensor)
        placed = iter(fresh)
        return tree_unflatten(
            [
                next(placed) if isinstance(leaf, torch.Tensor) else leaf
                for leaf in leaves
            ],
            spec,
        )

    def view_of(
        self, source: torch.Tensor, layout: torch.Tensor
    ) -> torch.Tensor:
        """Record a view of placeholder ``source`` with the shape, strides and storage offset of ``layout``."""
        with self.fake_mode:
            output = torch.as_strided(
                source, layout.shape, layout.stride(), layout.storage_offset()
            )
        return self._view(source, output)

    def _into_destination(self, func, destination, args, kwargs):
        """Allocate the results of ``func`` and record ``destination`` writing them."""
        fake_args, fake_kwargs = tree_map(self._as_fake, (args, kwargs))
        with self.fake_mode:
            output = func(*fake_args, **fake_kwargs)
        items = list(output) if isinstance(output, (list, tuple)) else [output]
        allocated = [self._alloc("arena", item, False) for item in items]
        out = allocated if isinstance(output, (list, tuple)) else allocated[0]
        # The destination overload declares no defaults: pass every argument.
        values: dict[str, object] = {
            argument.name: _schema_argument(
                func._schema, args, kwargs, argument.name
            )
            for argument in func._schema.arguments
        }
        values["out"] = out
        for argument in destination._schema.arguments:
            if argument.name not in values and argument.name != "workspace":
                values[argument.name] = argument.default_value
        if any(a.name == "workspace" for a in destination._schema.arguments):
            values["workspace"] = self._workspace(func, args, kwargs, items)
        self._dispatch(destination, (), values)
        return (
            type(output)(allocated)
            if isinstance(output, (list, tuple))
            else out
        )

    def _workspace(self, func, args, kwargs, items) -> torch.Tensor | None:
        """Allocate the workspace of one call of ``func`` or of its destination overload.

        ``namespace::name_workspace_bytes`` (without the trailing underscore of an in-place ``name_``) takes the arguments of ``func`` other than ``workspace`` and returns the bytes the call's temporaries need; the workspace is a byte buffer that the planner places in the arena for the duration of the call.
        """
        schema = func._schema
        namespace, name = schema.name.split("::", 1)
        query = getattr(
            getattr(
                getattr(torch.ops, namespace),
                f"{name.rstrip('_')}_workspace_bytes",
            ),
            schema.overload_name or "default",
        )
        arguments = [
            tree_map(
                self._as_fake, _schema_argument(schema, args, kwargs, a.name)
            )
            for a in schema.arguments
            if a.name != "workspace"
        ]
        with self.fake_mode:
            size = int(query(*arguments))
        if size == 0:
            return None
        device = next(
            item.device for item in items if isinstance(item, torch.Tensor)
        )
        return self.alloc((size,), dtype=torch.uint8, device=device)

    def _written_result(self, item, args, kwargs):
        if not isinstance(item, torch.Tensor):
            return item
        for candidate in tree_flatten((args, kwargs))[0]:
            if (
                isinstance(candidate, torch.Tensor)
                and id(candidate) in self._buffers
                and self._as_fake(candidate) is item
            ):
                return candidate
        return item

    def _alias_source(self, schema, args, kwargs, returned) -> torch.Tensor:
        sets = returned.alias_info.before_set
        for argument in schema.arguments:
            # A view list such as unbind's Tensor(a)[] reports no alias set.
            if argument.alias_info is not None and (
                not sets or argument.alias_info.before_set & sets
            ):
                source = _schema_argument(schema, args, kwargs, argument.name)
                return cast(torch.Tensor, source)
        raise LoweringError(f"View operator {schema.name} has no source")

    def _as_fake(self, value: object) -> object:
        if isinstance(value, HostScalar):
            return float(value)
        if isinstance(value, HostInt):
            return int(value)
        if not isinstance(value, torch.Tensor) or isinstance(value, FakeTensor):
            return value
        entry = self._constant_buffers.get(id(value))
        if entry is None:
            self._constant(value)
            entry = self._constant_buffers[id(value)]
        return entry[1]

    def _view(self, source: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        source_fake = cast(torch.Tensor, self._as_fake(source))
        if (
            output.shape == source_fake.shape
            and output.stride() == source_fake.stride()
            and output.storage_offset() == source_fake.storage_offset()
        ):
            # A view with the source layout is the source buffer itself.
            self._buffers[id(output)] = (output, self.value(source_fake))
            return output
        operation = self._append(
            "exec.view",
            (self.value(source_fake),),
            (buffer_type("view", output),),
            {
                "sizes": "["
                + ", ".join(f"{s} : i64" for s in output.shape)
                + "]",
                "strides": "["
                + ", ".join(f"{s} : i64" for s in output.stride())
                + "]",
                "offset": f"{int(output.storage_offset() - source_fake.storage_offset())} : i64",
            },
            pure=True,
        )
        return self._result(operation, 0, output)

    def _allocation(self, func, args, kwargs) -> torch.Tensor:
        fake_args, fake_kwargs = tree_map(self._as_fake, (args, kwargs))
        with self.fake_mode:
            output = func(*fake_args, **fake_kwargs)
        # Page-locked host storage keeps its own storage class: the Runner
        # allocates it from pinned memory outside the arena.
        storage = "pinned" if kwargs.get("pin_memory") else "arena"
        return self._alloc(storage, output, _ALLOCATIONS[func])


_DESTINATIONS: dict[tuple[object, str], object] = {}


def _dispatch_key(tensors: Sequence[torch.Tensor]) -> str:
    return "CUDA" if any(t.device.type == "cuda" for t in tensors) else "CPU"


def _destination_overload(func, dispatch_key: str) -> object | None:
    """Return the destination-passing overload of a functional operator, if any.

    The overload takes the arguments of ``func``, including those an in-place FHElium ``name_`` updates, followed by one written argument ``out`` that receives every result (``name_out_`` for such an operator), and for FHElium operators optionally a written byte ``workspace`` for the call's temporaries and optional written scratch arguments that lowering leaves unset: ``aten::name.out`` (``.<overload>_out``) for ATen and ``namespace::name_out`` for FHElium operators. An ATen overload must have a kernel for ``dispatch_key``; its generated wrappers compute the functional result and copy it into ``out``. FHElium ``_out`` operators write their results into ``out``, including composite ones.
    """
    if (func, dispatch_key) in _DESTINATIONS:
        return _DESTINATIONS[func, dispatch_key]
    schema = func._schema
    found = None
    returns = schema.returns
    namespace, name = schema.name.split("::", 1)
    updated = [
        a.name
        for a in schema.arguments
        if a.alias_info is not None and a.alias_info.is_write
    ]
    if (
        returns
        and all(item.alias_info is None for item in returns)
        and (len(returns) == 1 or str(returns[0].type).startswith("List"))
        and all(
            a.alias_info is None or a.alias_info.is_write
            for a in schema.arguments
        )
        and (namespace != "aten" or not updated)
    ):
        packet = getattr(torch.ops, namespace)
        overload = schema.overload_name
        if namespace == "aten":
            candidate = getattr(
                getattr(packet, name, None),
                f"{overload}_out" if overload else "out",
                None,
            )
        else:
            # An in-place ``name_`` that also returns a result has ``name_out_``.
            candidate = getattr(
                getattr(
                    packet,
                    f"{name[:-1]}_out_"
                    if name.endswith("_")
                    else f"{name}_out",
                    None,
                ),
                overload or "default",
                None,
            )
        if candidate is not None:
            arguments = candidate._schema.arguments
            written = [
                a
                for a in arguments
                if a.alias_info is not None and a.alias_info.is_write
            ]
            # After the arguments ``func`` updates and ``out``, FHElium destination
            # overloads may add a written ``workspace`` and optional written
            # scratch arguments, which stay unset.
            names = [a.name for a in written]
            count = len(updated) + 1
            if (
                names[:count] == [*updated, "out"]
                and all(
                    a.name == "workspace" or a.has_default_value()
                    for a in written[count:]
                )
                and [a.name for a in arguments if a.name not in names]
                == [a.name for a in schema.arguments if a.name not in updated]
            ):
                found = candidate
    if (
        found is not None
        and schema.name.startswith("aten::")
        and not torch._C._dispatch_has_kernel_for_dispatch_key(
            found._schema.name
            + (
                f".{found._schema.overload_name}"
                if found._schema.overload_name
                else ""
            ),
            dispatch_key,
        )
    ):
        found = None
    _DESTINATIONS[func, dispatch_key] = found
    return found


def _schema_name(func) -> str:
    schema = func._schema
    return f"{schema.name}.{schema.overload_name or 'default'}"


def resolve_operator(schema: str):
    """Return the dispatcher operator named ``namespace::name.overload``."""
    qualified, overload = schema.rsplit(".", 1)
    namespace, name = qualified.split("::", 1)
    return getattr(getattr(getattr(torch.ops, namespace), name), overload)


def _pure_operator(func) -> bool:
    schema = func._schema
    return not schema.is_mutable and not any(
        argument.alias_info is not None and argument.alias_info.is_write
        for argument in schema.arguments
    )


@dataclass(eq=False)
class Fragment:
    """Lowered ``exec`` operations of one operation call.

    ``arguments`` are the function arguments in sample order, ``results`` the placeholders of the returned values and ``builder`` the recording builder, whose ``launches`` list the fragment's kernels. :attr:`function` runs the fragment on a Runner, or calls its single operator directly.
    """

    arguments: tuple[Value, ...]
    operations: tuple[Operation, ...]
    outputs: tuple[Value, ...]
    results: tuple[torch.Tensor, ...]
    builder: ExecBuilder
    _function: Callable[..., tuple[object, ...]] | None = None

    def to_mlir(
        self, table: ObjectTable, name: str, *, private: bool = True
    ) -> str:
        """Print the fragment as the ``exec`` function ``name``; its objects become entries of ``table``."""
        return print_function(
            name,
            self.arguments,
            self.operations,
            self.outputs,
            table,
            private=private,
        )

    @property
    def function(self) -> Callable[..., tuple[object, ...]]:
        if self._function is None:
            from .schedule import fragment_function

            self._function = fragment_function(self)
        return self._function


def compile_fragment(
    lower: Callable[[ExecBuilder, tuple[object, ...]], Sequence[torch.Tensor]],
    samples: Sequence[object],
    *,
    destinations: bool = False,
) -> Fragment:
    """Lower one call into a fragment.

    ``samples`` lists the fragment inputs in order: Tensors fix the layouts of runtime Tensors, Python floats and integers become :class:`HostScalar` and :class:`HostInt` inputs. ``lower`` receives the builder and the corresponding placeholders and returns the results; a :class:`HostInt` result is returned as a 0-dim int64 CPU Tensor. With ``destinations``, operators that have a destination overload write their results, and their workspaces, into allocated buffers that a schedule's arena can place (:attr:`ExecBuilder.destinations`).
    """
    # Inference mode bypasses the dispatch mode for composite conversions such
    # as ``Tensor.to`` and ``Tensor.contiguous``; recording runs outside it.
    with isolated(), torch.inference_mode(False), torch.no_grad():
        builder = ExecBuilder(destinations=destinations)
        arguments = tuple(
            Value(
                buffer_type("input", sample)
                if isinstance(sample, torch.Tensor)
                else "f64"
                if isinstance(sample, float)
                else "i64"
            )
            for sample in samples
        )
        values = tuple(
            builder.placeholder(argument, sample)
            if isinstance(sample, torch.Tensor)
            else builder.host_scalar(argument, sample)
            if isinstance(sample, float)
            else builder.host_integer(argument, cast(int, sample))
            for argument, sample in zip(arguments, samples)
        )
        with builder.tracing(
            host=any(not isinstance(sample, torch.Tensor) for sample in samples)
        ):
            results = tuple(lower(builder, values))
            with builder.host_arguments():
                # A host integer result is returned as a 0-dim int64 CPU Tensor.
                results = tuple(
                    torch.ops.aten.full.default(
                        [],
                        result,
                        dtype=torch.int64,
                        device=torch.device("cpu"),
                    )
                    if isinstance(result, HostInt)
                    else result
                    for result in results
                )
        outputs = tuple(builder.value(result) for result in results)
        operations = remove_dead_operations(builder.operations, outputs)
        return Fragment(arguments, tuple(operations), outputs, results, builder)


class LoweredCall:
    """Call one implementation through fragments lowered per payload layout and resources.

    Generated Backend Python and prepared combine callables use it for operation calls; the first call with a payload layout and resource selection lowers and compiles its fragment.
    """

    def __init__(self, implementation, invocation) -> None:
        self.implementation = implementation
        self.invocation = invocation
        self._fragments: dict[tuple[object, ...], Callable] = {}

    def __call__(
        self, payloads: tuple[object, ...], resources: tuple[object, ...] = ()
    ) -> tuple[torch.Tensor, ...]:
        key = (
            tuple(
                layout_key(value)
                if isinstance(value, torch.Tensor)
                else type(value)
                for value in payloads
            ),
            tuple(id(getattr(r, "value", r)) for r in resources),
        )
        fragment = self._fragments.get(key)
        if fragment is None:
            fragment = compile_fragment(
                lambda builder, values: self.implementation.lower(
                    self.invocation, values, resources, builder
                ),
                payloads,
            ).function
            self._fragments[key] = fragment
        return cast(tuple[torch.Tensor, ...], fragment(*payloads))


__all__ = [
    "ExecBuilder",
    "Fragment",
    "HostInt",
    "HostScalar",
    "Layout",
    "LoweredCall",
    "LoweringError",
    "Operation",
    "Value",
    "active_builder",
    "buffer_type",
    "compile_fragment",
    "layout_key",
    "mlir_float",
    "mlir_string",
    "print_function",
    "remove_dead_operations",
    "resolve_operator",
    "torch_constant_value",
]

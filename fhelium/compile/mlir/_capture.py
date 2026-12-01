"""Capture Eager Engine calls as a ``fhelium_ckks`` MLIR function.

Capture calls the Python function once. Ciphertext arguments are replaced by
traced values whose state is read from their MLIR types. While capture runs,
the Engine's capture hook routes its value operations on this thread to the
handlers in ``_HANDLERS``, which append ``fhelium_ckks`` operations instead of
executing; each result type is inferred natively from the operand types, so
traced values expose the depth, scale, domain, residue form, component
count, modulus basis and batch shape that Eager would assign. Engine
operations without a handler run their Eager definition on the traced
values, which records the operations it calls. Constants that algorithms
store into their caches during capture stay in a capture-local overlay,
so Eager caches never receive traced values.

Values used by a recorded operation that are not traced, such as evaluation
keys, public Tensors and fixed ciphertexts or plaintexts, become
``fhelium_ckks.material`` operations whose symbols are bound in
``CapturedFunction.materials``. ATen calls on public Tensors execute during
capture and are recorded as ``fhelium_ckks.tensor_call`` operations when an
Engine operation consumes their results, so the function recomputes them
from its materials. ``CapturedFunction.sources`` locates the materials that
the call arguments supplied.
"""

from __future__ import annotations

import json
import math
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fhelium._mlir import ir
from fhelium._mlir.dialects import fhelium_ckks as ck
from fhelium._mlir.dialects import fhelium_logical as lg
from fhelium._mlir.dialects import func
from fhelium.algorithms._arithmetic import constant_cache_overlay
from fhelium.config import CkksConfig
from fhelium.eager import Engine
from fhelium.eager._engine import message_tensor
from fhelium.values import Ciphertext, CompressedPlaintext, Plaintext
from fhelium.values.ciphertext import _slot_axis
from fhelium.values.keys import (
    ConjugationKey,
    KeySwitchKey,
    RelinearizationKey,
    RotationKey,
)

from ._ir import (
    chain_attribute,
    ciphertext_type,
    compressed_plaintext_type,
    create_context,
    key_type,
    plaintext_type,
    tensor_type,
    value_state,
)

if TYPE_CHECKING:
    from ._svg_presentation import SvgPresentation, SvgTheme


Path = tuple[tuple[str, object], ...]
"""Steps from the call arguments to a value: ``("index", i)``, ``("key", k)`` or ``("attr", name)``."""


@dataclass
class CapturedFunction:
    """An MLIR module holding one captured function and its material bindings.

    ``materials`` maps each ``fhelium_ckks.material`` symbol to the bound
    object. ``outputs`` reproduces the returned Python structure, with
    integers indexing the function results. ``arguments`` lists the call
    argument positions of the function arguments. ``sources`` maps the
    symbols of materials found in the call arguments to their paths.
    """

    context: ir.Context
    module: ir.Module
    config: CkksConfig
    materials: dict[str, object]
    outputs: Any
    name: str = "entry"
    statistics: dict[str, float] = field(default_factory=dict)
    arguments: tuple[int, ...] = ()
    sources: dict[str, Path] = field(default_factory=dict)
    calls: dict[str, Any] = field(default_factory=dict)
    """The :class:`~._nested.NestedCall` of each ``fhelium_ckks.call`` callee."""
    derived: list[Any] = field(default_factory=list)
    """The :class:`~._nested.Derived` materials of the call sites."""
    units: int = 0
    """The calls of compiled callables captured inline although they are separate compilation units by default, which happens only with ``nested=False``."""
    termwise: bool = True
    """Whether the capture recorded an addition together with two plaintext products or two rotations, the term-wise sums that ``fhelium-recover-structured-sums`` recovers; lowering omits that pass otherwise."""
    plaintext_sums: bool = True
    """Whether the capture recorded a ``sum_plaintext_products`` with several plaintext operands, which ``fhelium-group-plaintext-operands`` gives as one operand; lowering omits that pass otherwise and when no term-wise sums are recovered."""

    @property
    def function(self) -> func.FuncOp:
        return self.function_named(self.name)

    def function_named(self, name: str) -> func.FuncOp:
        for op in self.module.body.operations:
            if ir.StringAttr(op.attributes["sym_name"]).value == name:
                return op  # type: ignore[return-value]
        raise KeyError(name)

    @property
    def preparation(self) -> func.FuncOp | None:
        """The preparation function that outlining assigned to the function."""

        attributes = self.function.attributes
        if "fhelium_ckks.preparation" not in attributes:
            return None
        symbol = ir.FlatSymbolRefAttr(attributes["fhelium_ckks.preparation"])
        return self.function_named(symbol.value)

    @property
    def callees(self) -> list[func.FuncOp]:
        """Private functions that the entry reaches through ``fhelium_ckks.bootstrap`` or ``func.call``, in first-use order."""

        found: dict[str, func.FuncOp] = {}
        pending = [self.function]
        while pending:
            for op in pending.pop().entry_block.operations:
                if op.operation.name not in (
                    "fhelium_ckks.bootstrap",
                    "func.call",
                ):
                    continue
                name = ir.FlatSymbolRefAttr(op.attributes["callee"]).value
                if name not in found:
                    found[name] = self.function_named(name)
                    pending.append(found[name])
        return list(found.values())

    def to_text(self) -> str:
        return str(self.module)

    def to_svg(
        self,
        path=None,
        *,
        function: str | None = None,
        rank_direction: str = "TB",
        presentation: SvgPresentation | None = None,
        theme: SvgTheme | None = None,
    ) -> str:
        """Return the module's dataflow SVG and optionally write it to ``path``."""
        from ._visualize import render_svg

        return render_svg(
            self,
            path,
            function=function,
            rank_direction=rank_direction,
            presentation=presentation,
            theme=theme,
        )

    def to_eager_python(
        self,
        *,
        entry_point: str = "generated_eager",
        function: str | None = None,
    ) -> str:
        """Return editable Eager Python for the selected CKKS function."""
        from ._eager_python import emit_eager_python

        return emit_eager_python(
            self, entry_point=entry_point, function=function
        )


class TracedValue:
    """A ciphertext or plaintext SSA value during capture."""

    __slots__ = ("value", "_state", "_trace", "_device")

    def __init__(
        self, trace: _Trace, value: ir.Value, device: torch.device | None = None
    ) -> None:
        self._trace = trace
        self.value = value
        self._state = None
        # The device of the payload; None stands for the trace's device.
        self._device = device

    def _read(self):
        state = self._state
        if state is None:
            state = self._state = value_state(self.value.type)
        return state

    @property
    def depth(self) -> int:
        return self._read().depth

    @property
    def scale(self) -> float:
        return self._read().scale

    @scale.setter
    def scale(self, scale: float) -> None:
        self._rebind(
            self._trace.emit(ck.ReinterpretScaleOp, self, scale=float(scale))
        )

    @property
    def polynomial_domain(self) -> str:
        return self._read().polynomial_domain

    @property
    def residue_representation(self) -> str:
        return self._read().residue_representation

    @property
    def representation(self) -> str | None:
        return self._read().representation

    @property
    def component_count(self) -> int:
        return self._read().component_count

    @property
    def modulus_basis(self) -> str:
        return self._read().modulus_basis

    @property
    def batch_shape(self) -> torch.Size:
        return torch.Size(self._read().batch_shape)

    @property
    def batch_size(self) -> int:
        return math.prod(self._read().batch_shape)

    @property
    def is_batched(self) -> bool:
        return bool(self._read().batch_shape)

    @property
    def compression_layout(self) -> str | None:
        return self._read().compression_layout

    @property
    def unique_count(self) -> int:
        return self._read().unique_count

    @property
    def ring_dimension(self) -> int:
        return self._trace.config.N

    @property
    def prime_ids(self) -> tuple[int, ...]:
        config = self._trace.config
        ids = config.q_bases[self.depth]
        if self.modulus_basis == "QP":
            ids += tuple(
                range(
                    config.num_q_primes,
                    config.num_q_primes + config.num_p_primes,
                )
            )
        return ids

    @property
    def limb_count(self) -> int:
        return len(self.prime_ids)

    @property
    def is_ntt_domain(self) -> bool:
        return self.polynomial_domain == "ntt"

    @property
    def is_coefficient_domain(self) -> bool:
        return self.polynomial_domain == "coefficient"

    @property
    def is_rns(self) -> bool:
        return self.representation == "rns"

    @property
    def is_integer_coefficients(self) -> bool:
        return self.representation == "integer_coefficients"

    @property
    def is_slots(self) -> bool:
        return False

    @property
    def device(self) -> torch.device:
        return self._device or self._trace.device

    # Ciphertext operators record ``fhelium_logical`` operations, whose
    # relinearization, rescaling and alignment the placement pass decides.

    def _logical(self, op: type, *operands: object, **attributes: object):
        return self._trace.emit(op, *operands, **attributes)

    def _binary(self, op: type, lhs: object, rhs: object) -> TracedValue:
        if isinstance(rhs, (TracedValue, torch.Tensor)) and isinstance(
            lhs, (TracedValue, torch.Tensor)
        ):
            return self._logical(op, lhs, rhs)
        return NotImplemented

    def __add__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(lg.AddScalarOp, self, scalar=float(other))
        return self._binary(lg.AddOp, self, other)

    def __radd__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(lg.AddScalarOp, self, scalar=float(other))
        return self._binary(lg.AddOp, other, self)

    def __sub__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(lg.AddScalarOp, self, scalar=-float(other))
        return self._binary(lg.SubtractOp, self, other)

    def __rsub__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(lg.AddScalarOp, -self, scalar=float(other))
        return self._binary(lg.SubtractOp, other, self)

    def __mul__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self._logical(
                lg.MultiplyScalarOp, self, scalar=_scalar_attribute(other)
            )
        return self._binary(lg.MultiplyOp, self, other)

    def __rmul__(self, other: object) -> TracedValue:
        if isinstance(other, (int, float)):
            return self.__mul__(other)
        return self._binary(lg.MultiplyOp, other, self)

    def __neg__(self) -> TracedValue:
        return self._logical(lg.NegateOp, self)

    def roll(self, shifts: int, dims: int | None = None) -> TracedValue:
        _slot_axis(self, dims, "roll")
        return self._logical(lg.RollOp, self, shift=int(shifts))

    def sum(self, dim: int | None = None, keepdim: bool = True) -> TracedValue:
        _slot_axis(self, dim, "sum")
        if not keepdim:
            raise ValueError("Ciphertext.sum keeps the slot axis")
        return self._logical(lg.SumOp, self)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        operation = _TORCH_FUNCTIONS.get(func)
        if operation is None:
            return NotImplemented
        return operation(*args, **(kwargs or {}))

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
        copy: bool = False,
    ) -> TracedValue:
        """Record ``fhelium_memory.transfer`` of the payload to ``device``."""

        target = torch.device(device)
        if target == self.device and not copy:
            return self
        return self._transfer(target, "default")

    def cpu(self, *, copy: bool = False) -> TracedValue:
        return self.to("cpu", copy=copy)

    def pin_memory(self, *, copy: bool = False) -> TracedValue:
        return self._transfer(torch.device("cpu"), "pinned_host")

    def _transfer(self, target: torch.device, memory_space: str) -> TracedValue:
        op = ir.Operation.create(
            "fhelium_memory.transfer",
            results=[self.value.type],
            operands=[self.value],
            attributes={
                "device": ir.StringAttr.get(str(target)),
                "memory_space": ir.StringAttr.get(memory_space),
            },
        )
        return TracedValue(self._trace, op.result, target)

    # The state check reads only the traced state.
    assert_state = Ciphertext.assert_state

    def clone(self) -> TracedValue:
        return self._trace.emit(ck.CopyOp, self)

    def select_batch(self, index: int, *, dim: int = 0) -> TracedValue:
        return self._trace.emit(ck.SelectBatchOp, self, index=index, dim=dim)

    @classmethod
    def stack_batch(cls, values: Sequence[TracedValue]) -> TracedValue:
        first = values[0]
        return TracedValue(
            first._trace,
            ck.StackBatchOp([value.value for value in values]).result,
            first._device,
        )

    def unbind_batch(self, *, dim: int = 0) -> tuple[TracedValue, ...]:
        count = self._read().batch_shape[dim]
        return tuple(self.select_batch(i, dim=dim) for i in range(count))

    def _rebind(self, result: TracedValue) -> TracedValue:
        self.value = result.value
        self._state = result._state
        self._device = result._device
        return self


# --------------------------------------------------------------------------
# Public Tensor work
# --------------------------------------------------------------------------


def _flatten_tensors(value: object, out: list[torch.Tensor]) -> None:
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _flatten_tensors(item, out)


class _Node:
    """One ATen call on public Tensors and its results."""

    __slots__ = (
        "serial",
        "function",
        "args",
        "kwargs",
        "results",
        "values",
        "scope",
    )

    def __init__(self, serial, function, args, kwargs, results) -> None:
        self.serial = serial
        self.function = function
        self.args = args
        self.kwargs = kwargs
        # Result Tensor types; their IR values once emitted.
        self.results = results
        self.values: list[ir.Value] | None = None
        # The function whose block holds `values`.
        self.scope: object = None


class _TensorRecorder(TorchDispatchMode):
    """Record ATen calls with Tensor operands.

    Operands that capture did not produce, whether located in the arguments or read from ``self``, a closure or globals, become materials of the recorded call; calls without Tensor operands run unrecorded.
    """

    def __init__(self, trace: _Trace) -> None:
        super().__init__()
        self.trace = trace
        self.serial = 0

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        trace = self.trace
        inputs: list[torch.Tensor] = []
        _flatten_tensors(args, inputs)
        _flatten_tensors(list(kwargs.values()), inputs)
        if not inputs:
            return function(*args, **kwargs)
        # A fixed Tensor that this call writes is bound as it was before.
        for index, argument in enumerate(function._schema.arguments):
            if argument.alias_info is not None and argument.alias_info.is_write:
                value = (
                    args[index]
                    if index < len(args)
                    else kwargs.get(argument.name)
                )
                if isinstance(value, torch.Tensor) and not trace.tracked(value):
                    trace.fix(value, value.clone())
        result = function(*args, **kwargs)
        outputs: list[torch.Tensor] = []
        _flatten_tensors(result, outputs)
        self.serial += 1
        node = _Node(
            self.serial,
            function,
            trace.references(args),
            trace.references(kwargs),
            [tensor_type(tensor) for tensor in outputs],
        )
        for index, tensor in enumerate(outputs):
            trace.produced[id(tensor)] = (weakref.ref(tensor), node, index)
        return result


def _scalar_attribute(value: int | float) -> ir.Attribute:
    """An integer attribute for an exact integer product, an f64 attribute for an encoded one."""

    if isinstance(value, int) and not isinstance(value, bool):
        width = max(64, -(-(abs(value).bit_length() + 1) // 64) * 64)
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(width), value)
    return ir.FloatAttr.get_f64(float(value))


def _torch_roll(input, shifts, dims=None):
    return input.roll(shifts, dims)


def _torch_sum(input, dim=None, keepdim=True):
    return input.sum(dim, keepdim)


def _reflected(name: str):
    def operation(tensor, other, *args, **kwargs):
        if args or kwargs or type(other) is not TracedValue:
            return NotImplemented
        return getattr(other, name)(tensor)

    return operation


_TORCH_FUNCTIONS = {
    torch.roll: _torch_roll,
    torch.Tensor.roll: _torch_roll,
    torch.sum: _torch_sum,
    torch.neg: lambda value: -value,
    torch.negative: lambda value: -value,
    torch.Tensor.__add__: _reflected("__radd__"),
    torch.Tensor.__radd__: _reflected("__radd__"),
    torch.Tensor.add: _reflected("__radd__"),
    torch.add: _reflected("__radd__"),
    torch.Tensor.__sub__: _reflected("__rsub__"),
    torch.Tensor.sub: _reflected("__rsub__"),
    torch.sub: _reflected("__rsub__"),
    torch.Tensor.__mul__: _reflected("__rmul__"),
    torch.Tensor.__rmul__: _reflected("__rmul__"),
    torch.Tensor.mul: _reflected("__rmul__"),
    torch.mul: _reflected("__rmul__"),
}


def _device_of(operands: Sequence[object]) -> torch.device | None:
    return next(
        (o._device for o in operands if type(o) is TracedValue and o._device),
        None,
    )


class _Ref:
    """A Tensor operand of a recorded call: a node result or a fixed Tensor."""

    __slots__ = ("node", "index", "tensor")

    def __init__(self, node, index, tensor) -> None:
        self.node = node
        self.index = index
        self.tensor = tensor


def _literal(value: object) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"float": repr(value)}
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if isinstance(value, torch.dtype):
        return {"dtype": str(value).removeprefix("torch.")}
    if isinstance(value, torch.device):
        return {"device": str(value)}
    if isinstance(value, torch.layout):
        return {"layout": str(value).removeprefix("torch.")}
    if isinstance(value, torch.memory_format):
        return {"memory_format": str(value).removeprefix("torch.")}
    raise TypeError(
        f"cannot record ATen argument of type {type(value).__name__}"
    )


# --------------------------------------------------------------------------
# Trace
# --------------------------------------------------------------------------


class _Trace:
    def __init__(
        self,
        context: ir.Context,
        engine: Engine,
        device,
        sources: dict[int, Path],
        names: Mapping[int, str] | None = None,
        parents: Sequence[Plaintext | CompressedPlaintext] = (),
        nested: bool = True,
    ) -> None:
        self.context = context
        # Record calls of compiled callables as calls of their specializations.
        self.nested = nested
        self.calls: dict[str, Any] = {}
        self.derived: list[Any] = []
        # id(specialization) -> (specialization, NestedCall, located sources, derived outputs and their sources)
        self._called: dict[
            int,
            tuple[
                Any,
                Any,
                dict[str, Path],
                dict[str, frozenset[str]],
                dict[str, Any],
            ],
        ] = {}
        self.engine = engine
        self.config = engine.config
        self.device = device
        self.chain = chain_attribute(context, self.config)
        self.materials: dict[str, object] = {}
        self.located: dict[str, Path] = {}
        self.module: ir.Module | None = None
        # Material values of the function being captured; symbols by object.
        self._material_values: dict[int, ir.Value] = {}
        self._symbols: dict[int, str] = dict(names or {})
        self._scope: object = None
        # (id of the prepared bootstrap, input type) -> (callee, result type).
        self._groups: dict[int, object] = {}
        self._bootstraps: dict[
            tuple[int, str], tuple[str, ir.Type, object]
        ] = {}
        self._counts: dict[str, int] = {}
        self.units = 0
        # Recorded additions, plaintext products and rotations.
        self.termwise = [0, 0, 0]
        self.plaintext_sums = False
        self._sources = sources
        # Plaintexts supplied by the arguments and the batch items derived from them, whose views read their storage.
        self._parents: list[Plaintext | CompressedPlaintext] = list(parents)
        # id(Tensor) -> (weakref, node, result index) of recorded results.
        self.produced: dict[int, tuple[weakref.ref, _Node, int]] = {}
        # id(Tensor) -> (weakref, copy) of fixed Tensors before their first recorded write.
        self._fixed: dict[int, tuple[weakref.ref, torch.Tensor]] = {}

    # Public Tensors -------------------------------------------------------

    def _producer(self, tensor: torch.Tensor):
        entry = self.produced.get(id(tensor))
        if entry is not None and entry[0]() is tensor:
            return entry
        return None

    def tracked(self, tensor: torch.Tensor) -> bool:
        return id(tensor) in self._sources or self._producer(tensor) is not None

    def fix(self, tensor: torch.Tensor, value: torch.Tensor) -> None:
        entry = self._fixed.get(id(tensor))
        if entry is None or entry[0]() is not tensor:
            self._fixed[id(tensor)] = (weakref.ref(tensor), value)

    def _unwritten(self, tensor: torch.Tensor) -> torch.Tensor:
        """The value a fixed Tensor had before its first recorded write."""

        entry = self._fixed.get(id(tensor))
        return (
            entry[1] if entry is not None and entry[0]() is tensor else tensor
        )

    def references(self, value: object) -> object:
        if isinstance(value, torch.Tensor):
            entry = self._producer(value)
            if entry is not None:
                return _Ref(entry[1], entry[2], None)
            return _Ref(None, 0, value)
        if isinstance(value, (tuple, list)):
            return [self.references(item) for item in value]
        if isinstance(value, dict):
            return {key: self.references(item) for key, item in value.items()}
        return value

    def tensor(self, tensor: torch.Tensor) -> ir.Value:
        """Return the IR value of a public Tensor, emitting its recorded calls."""

        entry = self._producer(tensor)
        if entry is None:
            return self.operand(tensor)
        return self._emit_node(entry[1])[entry[2]]

    def _emit_node(self, node: _Node) -> list[ir.Value]:
        if node.values is not None and node.scope is self._scope:
            return node.values
        inputs: list[ir.Value] = []

        def describe(value: Any) -> Any:
            if isinstance(value, _Ref):
                inputs.append(
                    self._emit_node(value.node)[value.index]
                    if value.node is not None
                    else self._fixed_operand(self._unwritten(value.tensor))
                )
                return {"operand": len(inputs) - 1}
            if isinstance(value, list):
                return [describe(item) for item in value]
            if isinstance(value, dict):
                return {k: describe(v) for k, v in value.items()}
            return _literal(value)

        descriptor = json.dumps(
            {"args": describe(node.args), "kwargs": describe(node.kwargs)}
        )
        schema = node.function._schema
        target = schema.name + (
            "." + schema.overload_name if schema.overload_name else ""
        )
        op = ck.TensorCallOp(node.results, inputs, target, descriptor)
        node.values = list(op.results)
        node.scope = self._scope
        return node.values

    # Materials ------------------------------------------------------------

    def operand(self, value: object) -> ir.Value:
        if type(value) is TracedValue:
            return value.value
        found = self._material_values.get(id(value))
        if found is None:
            if (
                isinstance(value, torch.Tensor)
                and self._producer(value) is not None
            ):
                return self.tensor(value)
            if (
                isinstance(value, (Plaintext, CompressedPlaintext))
                and id(value) not in self._sources
            ):
                derived = self._batch_item(value)
                if derived is not None:
                    return derived
            found = self._material(value)
        return found

    def _batch_item(
        self, value: Plaintext | CompressedPlaintext
    ) -> ir.Value | None:
        """Record ``value`` as ``select_batch`` of the argument plaintext whose batch item view it is, such as an item of ``unbind_batch``, or return None.

        The item then follows the argument: a later call that passes another plaintext of the same layout reruns the preparation on it.
        """

        tensors = value._resident_tensors
        for parent in self._parents:
            if type(parent) is not type(value):
                continue
            owned = parent._resident_tensors
            if len(owned) != len(tensors) or (
                owned[0].untyped_storage().data_ptr()
                != tensors[0].untyped_storage().data_ptr()
            ):
                continue
            offset = tensors[0].storage_offset() - owned[0].storage_offset()
            for dim in range(len(parent.batch_shape)):
                stride = owned[0].stride(dim)
                if stride <= 0 or offset % stride:
                    continue
                index = int(offset // stride)
                if not 0 <= index < owned[0].shape[dim] or not all(
                    _same_view(item.select(dim, index), tensor)
                    for item, tensor in zip(owned, tensors, strict=True)
                ):
                    continue
                selected = parent.select_batch(index, dim=dim)
                if self._value_type(selected) != self._value_type(value):
                    continue
                result = ck.SelectBatchOp(
                    self.operand(parent), index, dim=dim
                ).result
                self._material_values[id(value)] = result
                self._parents.append(value)
                return result
        return None

    def _value_type(self, value: Plaintext | CompressedPlaintext) -> ir.Type:
        if isinstance(value, CompressedPlaintext):
            return self.compressed_type(value)
        return self.plaintext_type(value)

    def _fixed_operand(self, tensor: torch.Tensor) -> ir.Value:
        found = self._material_values.get(id(tensor))
        return found if found is not None else self._material(tensor)

    def _new_symbol(self, allocate: bool, prefix: str) -> str:
        return self._symbol(prefix) if allocate else ""

    def _symbol(self, prefix: str) -> str:
        index = self._counts.get(prefix, 0)
        self._counts[prefix] = index + 1
        return (
            prefix if index == 0 and prefix != "tensor" else f"{prefix}_{index}"
        )

    def _material(self, value: object) -> ir.Value:
        symbol = self._symbols.get(id(value))
        if symbol is not None and symbol in self.materials:
            # Bound in another function of the module.
            result = ck.MaterialOp(self._material_type(value)[1], symbol).result
            self._material_values[id(value)] = result
            return result
        symbol, type_ = self._material_type(value)
        result = ck.MaterialOp(type_, symbol).result
        self.materials[symbol] = value
        self._symbols[id(value)] = symbol
        self._material_values[id(value)] = result
        path = self._sources.get(id(value))
        if path is not None:
            self.located[symbol] = path
        return result

    def _material_type(self, value: object) -> tuple[str, ir.Type]:
        from fhelium.backend.distributed.resources import (
            ProcessGroupExecutionResource,
        )

        symbol = self._symbols.get(id(value))
        allocate = symbol is None
        if isinstance(value, KeySwitchKey):
            if isinstance(value, RotationKey):
                role, prefix = "rotation", f"rotation_key_{value.rotation_step}"
            elif isinstance(value, RelinearizationKey):
                role, prefix = "relinearization", "relinearization_key"
            elif isinstance(value, ConjugationKey):
                role, prefix = "conjugation", "conjugation_key"
            else:
                role, prefix = "key_switch", "key"
            symbol = self._new_symbol(allocate, prefix)
            type_ = key_type(
                self.context, role, value.prime_ids, value.digit_prime_ids
            )
        elif isinstance(value, torch.Tensor):
            symbol, type_ = (
                self._new_symbol(allocate, "tensor"),
                tensor_type(value),
            )
        elif isinstance(value, Ciphertext):
            symbol, type_ = (
                self._new_symbol(allocate, "ciphertext"),
                self.ciphertext_type(value),
            )
        elif isinstance(value, CompressedPlaintext):
            symbol = self._new_symbol(allocate, "plaintext")
            type_ = self.compressed_type(value)
        elif isinstance(value, Plaintext):
            symbol, type_ = (
                self._new_symbol(allocate, "plaintext"),
                self.plaintext_type(value),
            )
        elif isinstance(value, ProcessGroupExecutionResource):
            symbol = self._new_symbol(allocate, "group")
            type_ = ir.Type.parse("!fhelium_dist.group", self.context)
        else:
            raise TypeError(f"cannot bind {type(value).__name__} as a material")
        return (symbol if allocate else self._symbols[id(value)]), type_

    def ciphertext_type(self, value: Ciphertext) -> ir.Type:
        return ciphertext_type(
            self.chain,
            depth=value.depth,
            scale=value.scale,
            polynomial_domain=value.polynomial_domain,
            residue_representation=value.residue_representation,
            component_count=value.component_count,
            modulus_basis=value.modulus_basis,
            batch_shape=tuple(value.batch_shape),
        )

    def plaintext_type(self, value: Plaintext) -> ir.Type:
        return plaintext_type(
            self.chain,
            depth=value.depth,
            scale=value.scale,
            representation=value.representation,
            polynomial_domain=value.polynomial_domain or "coefficient",
            residue_representation=value.residue_representation or "standard",
            modulus_basis=value.modulus_basis or "Q",
            batch_shape=tuple(value.batch_shape),
        )

    def compressed_type(self, value: CompressedPlaintext) -> ir.Type:
        return compressed_plaintext_type(
            self.chain,
            depth=value.depth,
            scale=value.scale,
            polynomial_domain=value.polynomial_domain,
            residue_representation=value.residue_representation,
            compression_layout=value.compression_layout,
            unique_count=value.unique_count,
            modulus_basis=value.modulus_basis,
            batch_shape=tuple(value.batch_shape),
        )

    def emit(
        self, op: type, *operands: object, **attributes: object
    ) -> TracedValue:
        values = [self.operand(operand) for operand in operands]
        kind = _TERMWISE.get(op)
        if kind is not None:
            self.termwise[kind] += 1
        return TracedValue(
            self, op(*values, **attributes).result, _device_of(operands)
        )

    def bootstrap(self, prepared: Any, value: TracedValue) -> TracedValue:
        """Emit ``fhelium_ckks.bootstrap`` of ``value``, capturing ``prepared.refresh`` once per input type as its private callee."""

        source = value.value
        key = (id(prepared), str(source.type))
        entry = self._bootstraps.get(key)
        if entry is None:
            assert self.module is not None
            name = self._symbol("bootstrap")
            with ir.InsertionPoint(self.module.body):
                callee = func.FuncOp(
                    name,
                    ir.FunctionType.get([source.type], []),
                    visibility="private",
                )
            callee.attributes["fhelium_ckks.chain"] = self.chain
            block = callee.add_entry_block()
            saved = self._material_values, self._scope
            self._material_values, self._scope = {}, callee
            try:
                with ir.InsertionPoint(block):
                    result = prepared.refresh(
                        TracedValue(self, block.arguments[0], value._device)
                    )
                    func.ReturnOp([result.value])
            finally:
                self._material_values, self._scope = saved
            callee.attributes["function_type"] = ir.TypeAttr.get(
                ir.FunctionType.get([source.type], [result.value.type])
            )
            # Holding `prepared` keeps its id unique while the trace lives.
            entry = self._bootstraps[key] = (name, result.value.type, prepared)
        name, result_type, _ = entry
        return TracedValue(
            self,
            ck.BootstrapOp(
                result_type, source, ir.FlatSymbolRefAttr.get(name)
            ).result,
            value._device,
        )

    def call(
        self, function: Any, leaves: tuple[object, ...], structure: object
    ) -> object:
        """Record a call of the compiled callable ``function`` with the argument ``leaves`` as one ``fhelium_ckks.call`` of the specialization of their signature and return its traced results, or NotImplemented when the call is inlined.

        The specialization is found or prepared for sample Ciphertexts of the traced arguments' states (:meth:`~fhelium.compile.CompiledCallable._nested`). The operands are the Ciphertext arguments followed by the materials that vary between call sites: the specialization's materials located in the arguments, bound to this call's objects, and its prepared materials derived from them, which this call site prepares from its objects (:class:`~._nested.Derived`).
        """
        from ._nested import (
            Derived,
            NestedCall,
            dependencies,
            external_callee,
            layout,
            suspended,
        )
        from ._prepare import _resolve

        if not self.nested or self._scope is not None:
            self.units += not self.nested
            return NotImplemented
        samples = list(leaves)
        device = None
        for index, leaf in enumerate(leaves):
            if type(leaf) is not TracedValue:
                if (
                    isinstance(leaf, torch.Tensor)
                    and self._producer(leaf) is not None
                ):
                    return NotImplemented
                continue
            state = leaf._read()
            if (
                state.kind != "ciphertext"
                or state.depth < 0
                or state.scale == 0
            ):
                return NotImplemented
            device = device or leaf.device
            prime_ids = leaf.prime_ids
            samples[index] = Ciphertext._from_fields(
                data=torch.empty(
                    (
                        state.component_count,
                        *state.batch_shape,
                        len(prime_ids),
                        self.config.N,
                    ),
                    dtype=self.engine.dtype,
                    device=leaf.device,
                ),
                depth=state.depth,
                scale=state.scale,
                prime_ids=prime_ids,
                polynomial_domain=cast(Any, state.polynomial_domain),
                modulus_basis=cast(Any, state.modulus_basis),
                residue_representation=cast(Any, state.residue_representation),
                engine=self.engine,
            )
        with suspended(self.engine):
            specialization = function._nested(tuple(samples), structure)
        found = self._called.get(id(specialization))
        if found is None:
            located = {
                symbol: path
                for symbol, (
                    root,
                    path,
                ) in specialization.guard.locations.items()
                if root == "arguments"
            }
            preparation = specialization.preparation
            derived = {
                output: sources & located.keys()
                for output, sources in (
                    {} if preparation is None else dependencies(preparation)
                ).items()
                if not sources.isdisjoint(located)
            }
            sited = located.keys() | derived.keys()
            # Plaintext tables of varying members vary with them; the call
            # site passes a table of its own materials.
            groups = {
                item["symbol"]: item
                for kind, item, _ in specialization.recipes
                if kind == "plaintexts"
                and not sited.isdisjoint(cast(Any, item)["members"])
            }
            varying = tuple(
                j
                for j, (kind, item, _) in enumerate(specialization.recipes)
                if (kind == "material" and item in sited)
                or (
                    kind == "plaintexts" and cast(Any, item)["symbol"] in groups
                )
            )
            # Operand index of each varying material.
            order: dict[str, int] = {}
            operands = []
            for j in varying:
                kind, item, position = specialization.recipes[j]
                name = (
                    cast(Any, item)["symbol"] if kind == "plaintexts" else item
                )
                index = order.setdefault(cast(str, name), len(order))
                operands.append((index, position))
            symbols = list(order)
            ordinal = len(self.calls)
            name = getattr(function, "__qualname__", type(function).__name__)
            results = getattr(specialization.compiled, "linked", None)
            nested = NestedCall(
                symbol=f"nested_{ordinal}",
                name=f"{name}/{ordinal}",
                specialization=specialization,
                ciphertexts=len(specialization.positions),
                varying=varying,
                operands=tuple(operands),
                arguments=(
                    *(
                        layout(cast(Ciphertext, samples[i]).data)
                        for i in specialization.positions
                    ),
                    *(
                        layout(cast(torch.Tensor, specialization.constants[j]))
                        for j in varying
                    ),
                ),
                results=tuple(
                    (
                        tuple(tensor.shape),
                        tuple(tensor.stride()),
                        tensor.dtype,
                        cast(torch.device, device),
                    )
                    for tensor in results.result_layouts
                )
                if results is not None
                else tuple(
                    _contiguous(
                        (
                            state.component_count,
                            *state.batch_shape,
                            len(self.config.q_prime_ids(state.depth)),
                            self.config.N,
                        ),
                        self.engine.dtype,
                        cast(torch.device, device),
                    )
                    for _, state in specialization.results.outputs
                ),
                callee=external_callee(specialization, varying),
                types=tuple(
                    str(self.ciphertext_type(cast(Ciphertext, samples[i])))
                    for i in specialization.positions
                ),
            )
            self.calls[nested.symbol] = nested
            found = self._called[id(specialization)] = (
                specialization,
                (nested, tuple(symbols)),
                located,
                derived,
                groups,
            )
        specialization, (nested, symbols), located, derived, groups = found
        objects = {
            symbol: _resolve(leaves, path) for symbol, path in located.items()
        }
        if any(type(value) is TracedValue for value in objects.values()):
            return NotImplemented
        values: dict[str, ir.Value] = {}
        if derived:
            sources: dict[str, str] = {}
            for symbol in set().union(*derived.values()):
                value = self.operand(objects[symbol])
                outer = self._symbols.get(id(objects[symbol]))
                if (
                    outer is None
                    or ir.OpResult(value).owner.operation.name
                    != "fhelium_ckks.material"
                ):
                    return NotImplemented
                sources[symbol] = outer
            with suspended(self.engine):
                fresh = specialization.preparation.run(
                    self.engine, {**specialization.materials, **objects}
                )
            outputs = {}
            for symbol in derived:
                values[symbol] = self._material(fresh[symbol])
                outputs[symbol] = self._symbols[id(fresh[symbol])]
            # The other inputs of the preparation are the specialization's
            # held materials; the call site's sources are bound by the caller.
            bound = specialization.materials
            self.derived.append(
                Derived(
                    specialization.preparation,
                    {
                        symbol: bound[symbol]
                        for symbol in specialization.preparation.inputs
                        if symbol not in sources
                    },
                    sources,
                    outputs,
                )
            )
        for symbol in symbols:
            if symbol not in values and symbol not in groups:
                values[symbol] = self.operand(objects[symbol])
        for symbol in symbols:
            if symbol in groups:
                table = self._plaintext_table(
                    groups[symbol],
                    lambda member: (
                        values[member]
                        if member in values
                        else self.operand(
                            objects[member]
                            if member in objects
                            else specialization.materials[member]
                        )
                    ),
                )
                if table is None:
                    return NotImplemented
                values[symbol] = table
        operands = [
            self.operand(leaves[i]) for i in specialization.positions
        ] + [values[symbol] for symbol in symbols]
        states = [state for _, state in specialization.results.outputs]
        op = ir.Operation.create(
            "fhelium_ckks.call",
            results=[
                ciphertext_type(
                    self.chain,
                    depth=state.depth,
                    scale=state.scale,
                    polynomial_domain=state.polynomial_domain,
                    residue_representation=state.residue_representation,
                    component_count=state.component_count,
                    modulus_basis=state.modulus_basis,
                    batch_shape=tuple(state.batch_shape),
                )
                for state in states
            ],
            operands=operands,
            attributes={"callee": ir.StringAttr.get(nested.symbol)},
        )
        results = [TracedValue(self, value, device) for value in op.results]
        return _rebuild(specialization.results.structure, results)

    def _plaintext_table(
        self, group: Mapping[str, Any], member: Callable[[str], ir.Value]
    ) -> ir.Value | None:
        """A material of the plaintext table ``group`` of a called specialization (:func:`._link.plaintext_group`) whose members are the call site's materials that ``member`` returns for the callee's member symbols, or None when one is not a material."""

        members = []
        for symbol in dict.fromkeys(group["members"]):
            owner = ir.OpResult(member(symbol)).owner
            if owner.name != "fhelium_ckks.material":
                return None
            members.append(symbol)
        outer = {
            symbol: ir.StringAttr(
                ir.OpResult(member(symbol)).owner.attributes["symbol"]
            )
            for symbol in members
        }
        op = ck.MaterialOp(
            ir.Type.parse(group["type"], self.context),
            self._symbol("plaintexts"),
        )
        op.operation.attributes["members"] = ir.ArrayAttr.get(
            [outer[symbol] for symbol in group["members"]]
        )
        op.operation.attributes["items"] = ir.DenseI64ArrayAttr.get(
            list(group["items"])
        )
        op.operation.attributes["layout"] = ir.StringAttr.get(group["layout"])
        op.operation.attributes["groups"] = ir.IntegerAttr.get(
            ir.IntegerType.get_signless(64), group["groups"]
        )
        return op.result

    def _group(self, group: object) -> object:
        """The process-group material of ``group``; None binds the default group when the function runs."""

        from fhelium.backend.distributed.resources import (
            ProcessGroupExecutionResource,
        )

        found = self._groups.get(id(group))
        if found is None:
            found = self._groups[id(group)] = ProcessGroupExecutionResource(
                cast(Any, group)
            )
        return found

    def all_reduce(
        self, value: object, group: object, dst: int | None = None
    ) -> object:
        """Record ``fhelium_dist.all_reduce_add_ciphertext`` and rebind ``value`` to its result, as the Eager collective updates its ciphertext in place.

        ``group`` None binds the default process group of the call. ``dst``, a global rank, becomes the group rank ``root`` that alone receives the sum.
        """

        if type(value) is not TracedValue:
            return NotImplemented
        attributes = {}
        if dst is not None:
            process_group = group or torch.distributed.group.WORLD
            attributes["root"] = ir.IntegerAttr.get(
                ir.IntegerType.get_signless(64),
                torch.distributed.get_group_rank(cast(Any, process_group), dst),
            )
        op = ir.Operation.create(
            "fhelium_dist.all_reduce_add_ciphertext",
            results=[value.value.type],
            operands=[value.value, self.operand(self._group(group))],
            attributes=attributes,
        )
        value._rebind(TracedValue(self, op.result, value._device))
        return None

    def handle(self, name: str, args: tuple, kwargs: dict) -> object:
        handler = _HANDLERS.get(name)
        if handler is None:
            return NotImplemented
        return handler(self, *args, **kwargs)


# --------------------------------------------------------------------------
# Engine operation handlers
# --------------------------------------------------------------------------


def _result(value: object, result: TracedValue, inplace: bool):
    if inplace and type(value) is TracedValue:
        return value._rebind(result)
    return result


def _unary(op: type) -> Callable[..., TracedValue]:
    def handler(trace, value, *, inplace=False):
        return _result(value, trace.emit(op, value), inplace)

    return handler


def _binary(op: type) -> Callable[..., TracedValue]:
    def handler(trace, lhs, rhs, *, inplace=False):
        result = trace.emit(op, lhs, rhs)
        # The result batch shape broadcasts both operands; an in-place lhs
        # already has it.
        if inplace and lhs.batch_shape != result.batch_shape:
            raise ValueError(
                f"In-place {op.OPERATION_NAME} requires lhs batch shape "
                f"{tuple(result.batch_shape)}, got {tuple(lhs.batch_shape)}"
            )
        return _result(lhs, result, inplace)

    return handler


def _message(trace: _Trace, message: object, device) -> ir.Value:
    # As in Eager, a Tensor message stays on its device unless `device` names
    # another; the recorder captures a transfer of a recorded Tensor.
    return trace.tensor(message_tensor(message, device))


def _encode(trace, message, *, depth=0, scale=None, device=None):
    if scale is None:
        scale = trace.config.scale_at(depth)
    return TracedValue(
        trace,
        ck.EncodeOp(
            _message(trace, message, device), trace.chain, depth, float(scale)
        ).result,
    )


def _prepare_compressed(
    trace,
    message,
    *,
    depth=0,
    scale=None,
    modulus_basis="Q",
    polynomial_domain="ntt",
    device=None,
):
    from fhelium.backend.ckks.codec._periodic import periodic_extent

    if scale is None:
        scale = trace.config.scale_at(depth)
    value = _message(trace, message, device)
    shape = ir.RankedTensorType(value.type).shape
    period = shape[-1] if shape else 1
    unique = periodic_extent(period, trace.config.N)
    return TracedValue(
        trace,
        ck.PrepareCompressedOp(
            value,
            trace.chain,
            depth,
            float(scale),
            unique,
            polynomial_domain=polynomial_domain,
            modulus_basis=modulus_basis,
        ).result,
    )


def _to_rns(trace, plaintext, *, modulus_basis="Q"):
    return trace.emit(ck.ToRnsOp, plaintext, modulus_basis=modulus_basis)


def _multiply(trace, lhs, rhs):
    return trace.emit(ck.MultiplyOp, lhs, rhs)


def _multiply_integer_scalar(trace, ciphertext, scalar):
    return trace.emit(
        ck.MultiplyIntegerScalarOp, ciphertext, scalar=int(scalar)
    )


def _key_switch_options(
    output_domain, moddown_rounding, basis_conversion
) -> dict[str, Any]:
    return {
        "output_domain": output_domain,
        "moddown_rounding": moddown_rounding,
        "basis_conversion": basis_conversion,
    }


def _relinearize(
    trace,
    value,
    key=None,
    *,
    rescale=False,
    rescale_rounding="nearest",
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    selected = (
        trace.engine._evaluation_key(
            RelinearizationKey, None, value.prime_ids, value.device
        )
        if key is None
        else key
    )
    return trace.emit(
        ck.RelinearizeOp,
        value,
        selected,
        rescale=rescale,
        rescale_rounding=rescale_rounding,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
    )


def _rotate_with_key(
    trace,
    value,
    key,
    *,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    return trace.emit(
        ck.RotateOp,
        value,
        key,
        step=key.rotation_step,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
    )


def _rotate_many_with_keys(
    trace,
    value,
    keys,
    *,
    use_hoisting=True,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    keys = list(keys)
    if use_hoisting and value.polynomial_domain == "ntt":
        value = trace.emit(ck.FromNttOp, value)
    source = trace.operand(value)
    op = ck.RotateManyOp(
        source,
        [trace.operand(key) for key in keys],
        [key.rotation_step for key in keys],
        use_hoisting=use_hoisting,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
    )
    return [
        TracedValue(trace, result, _device_of((value,)))
        for result in op.results
    ]


def _conjugate(
    trace,
    value,
    key=None,
    *,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    selected = (
        trace.engine._evaluation_key(
            ConjugationKey, None, value.prime_ids, value.device
        )
        if key is None
        else key
    )
    return trace.emit(
        ck.ConjugateOp,
        value,
        selected,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
    )


def _rescale(trace, value, *, rounding="nearest", inplace=False):
    return _result(
        value, trace.emit(ck.RescaleOp, value, rounding=rounding), inplace
    )


def _mod_switch(trace, value, target_depth, *, inplace=False):
    return _result(
        value,
        trace.emit(ck.ModSwitchOp, value, target_depth=target_depth),
        inplace,
    )


def _ciphertext_terms(ciphertexts) -> list[TracedValue]:
    # As in Eager, one batched ciphertext enumerates the terms along its first
    # batch axis.
    if isinstance(ciphertexts, (list, tuple)):
        return list(ciphertexts)
    if ciphertexts.batch_shape:
        return list(ciphertexts.unbind_batch())
    return [ciphertexts]


def _sum_plaintext_products(
    trace, ciphertexts, plaintexts, *, implementation=None, term_chunk_size=None
):
    def values(items):
        if isinstance(items, (list, tuple)):
            return [trace.operand(item) for item in items]
        return [trace.operand(items)]

    ciphertexts = _ciphertext_terms(ciphertexts)

    attributes: dict[str, Any] = {}
    if implementation is not None:
        attributes["implementation"] = implementation
    if term_chunk_size is not None:
        attributes["term_chunk_size"] = term_chunk_size
    plaintexts = values(plaintexts)
    trace.plaintext_sums |= len(plaintexts) > 1
    return TracedValue(
        trace,
        ck.SumPlaintextProductsOp(
            values(ciphertexts), plaintexts, **attributes
        ).result,
        _device_of(tuple(ciphertexts)),
    )


def _iter_rotations_with_keys(
    trace,
    value,
    keys,
    *,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    # One hoisted rotate_many; None is the identity in the output domain.
    keys = list(keys)
    rotated = iter(
        _rotate_many_with_keys(
            trace,
            value,
            [key for key in keys if key is not None],
            output_domain=output_domain,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )
        if any(key is not None for key in keys)
        else ()
    )
    identity = value
    if output_domain == "ntt" and any(key is None for key in keys):
        identity = trace.emit(ck.ToNttOp, value)
    return iter(
        [identity.clone() if key is None else next(rotated) for key in keys]
    )


def _sum_rotations(
    trace,
    terms,
    *,
    rescale=False,
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    terms = list(terms)
    if not terms:
        raise ValueError("Rotation sum requires at least one term")
    return TracedValue(
        trace,
        ck.RotationSumOp(
            [trace.operand(value) for value, _ in terms],
            [trace.operand(key) for _, key in terms if key is not None],
            [0 if key is None else key.rotation_step for _, key in terms],
            rescale=rescale,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        ).result,
        _device_of([value for value, _ in terms]),
    )


def _sum_plaintext_product_groups(
    trace,
    ciphertexts,
    plaintext_groups,
    *,
    implementation=None,
    term_chunk_size=None,
):
    def values(items):
        if isinstance(items, (list, tuple)):
            return [trace.operand(item) for item in items]
        return [trace.operand(items)]

    def row_values(row):
        # A batched row enumerates its terms along its first batch axis.
        if not isinstance(row, (list, tuple)) and row.batch_shape:
            return [
                trace.emit(ck.SelectBatchOp, row, index=index, dim=0).value
                for index in range(row.batch_shape[0])
            ]
        return values(row)

    ciphertexts = _ciphertext_terms(ciphertexts)
    rows = [row_values(row) for row in plaintext_groups]
    attributes: dict[str, Any] = {"group_count": len(rows)}
    if implementation is not None:
        attributes["implementation"] = implementation
    if term_chunk_size is not None:
        attributes["term_chunk_size"] = term_chunk_size
    sources = tuple(ciphertexts)
    plaintexts = [value for row in rows for value in row]
    trace.plaintext_sums |= len(plaintexts) > 1
    return TracedValue(
        trace,
        ck.SumPlaintextProductsOp(
            values(ciphertexts),
            plaintexts,
            **attributes,
        ).result,
        _device_of(sources),
    )


def _sum_integer_scalar_products(
    trace, ciphertexts, weights, *, weight_scale=1.0, weight_bits=None
):
    sources = (
        list(ciphertexts)
        if isinstance(ciphertexts, (list, tuple))
        else [ciphertexts]
    )
    weights = torch.as_tensor(weights, dtype=torch.int64).to(sources[0].device)
    attributes: dict[str, Any] = {"weight_scale": float(weight_scale)}
    if weight_bits is not None:
        attributes["weight_bits"] = int(weight_bits)
    return TracedValue(
        trace,
        ck.SumIntegerScalarProductsOp(
            [trace.operand(value) for value in sources],
            trace.operand(weights),
            **attributes,
        ).result,
        _device_of(tuple(sources)),
    )


def _multiply_by_monomial(trace, value, exponent):
    return trace.emit(
        ck.MultiplyMonomialOp,
        value,
        exponent=int(exponent) % (2 * trace.engine.config.N),
    )


def _rotation_steps(trace, value, step) -> tuple:
    normalized = RotationKey.normalize_step(
        step, ring_dimension=trace.engine.ring_dimension
    )
    return (
        ()
        if normalized == 0
        else trace.engine._rotation_key_path(value, normalized)
    )


def _rotate_by_step(
    trace,
    value,
    rotation_step,
    *,
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    result = value.clone()
    for key in _rotation_steps(trace, value, rotation_step):
        result = _rotate_with_key(
            trace,
            result,
            key,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )
    return result


def _rotate_many_by_steps(
    trace,
    value,
    rotation_steps,
    *,
    use_hoisting=True,
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    # Direct keys share one hoisted rotate_many; key paths rotate in sequence.
    paths = [_rotation_steps(trace, value, step) for step in rotation_steps]
    direct = [path[0] for path in paths if len(path) == 1]
    rotated = iter(
        _rotate_many_with_keys(
            trace,
            value,
            direct,
            use_hoisting=use_hoisting,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )
        if direct
        else ()
    )
    return [
        next(rotated)
        if len(path) == 1
        else _rotate_by_step(
            trace,
            value,
            step,
            moddown_rounding=moddown_rounding,
            basis_conversion=basis_conversion,
        )
        for step, path in zip(rotation_steps, paths, strict=True)
    ]


def _scalar_scale(value, scalar_scale) -> float:
    return float(value.scale if scalar_scale is None else scalar_scale)


def _add_scalar(trace, ciphertext, scalar, *, scalar_scale=None):
    return trace.emit(
        ck.AddScalarOp,
        ciphertext,
        scalar=float(scalar),
        scalar_scale=_scalar_scale(ciphertext, scalar_scale),
    )


def _multiply_constant(
    trace, ciphertext, constant, *, output_scale=None, rescale=True
):
    if rescale:
        # Eager composes the rescaled product from captured operations.
        return NotImplemented
    if isinstance(constant, complex):
        raise TypeError(
            "multiply_constant without rescale requires a real constant"
        )
    return trace.emit(
        ck.MultiplyScalarOp,
        ciphertext,
        scalar=float(constant),
        scalar_scale=_scalar_scale(
            ciphertext,
            None if output_scale is None else output_scale / ciphertext.scale,
        ),
    )


def _sum_ciphertexts(trace, ciphertexts):
    if not ciphertexts:
        raise ValueError("sum_ciphertexts requires at least one value")
    result = ciphertexts[0].clone()
    for value in ciphertexts[1:]:
        result = trace.emit(ck.AddOp, result, value)
    return result


def _sum_ciphertext_batch(trace, batch, *, dim=0):
    if batch.batch_shape[dim] == 1:
        return batch.select_batch(0, dim=dim)
    return trace.emit(ck.SumBatchOp, batch, dim=dim)


def _prepare_plaintext(
    trace,
    plaintext,
    *,
    modulus_basis="Q",
    polynomial_domain="coefficient",
    ntt=False,
):
    value = trace.emit(ck.ToRnsOp, plaintext, modulus_basis=modulus_basis)
    value = trace.emit(ck.ToMontgomeryOp, value)
    if ntt or polynomial_domain == "ntt":
        value = trace.emit(ck.ToNttOp, value)
    return value


def _prepare_plaintext_for_multiplication(
    trace, plaintext, *, modulus_basis="Q"
):
    return _prepare_plaintext(
        trace, plaintext, modulus_basis=modulus_basis, ntt=True
    )


def _sum_rotated_plaintext_product_groups(
    trace,
    ciphertext,
    rotation_keys,
    plaintext_groups,
    *,
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    terms = _iter_rotations_with_keys(
        trace,
        ciphertext,
        rotation_keys,
        output_domain="ntt",
        moddown_rounding=moddown_rounding,
        basis_conversion=basis_conversion,
    )
    return _sum_plaintext_product_groups(trace, list(terms), plaintext_groups)


def _switch_key(
    trace,
    value,
    key,
    *,
    output_domain="coefficient",
    moddown_rounding="nearest",
    basis_conversion="exact",
):
    return trace.emit(
        ck.SwitchKeyOp,
        value,
        key,
        **_key_switch_options(
            output_domain, moddown_rounding, basis_conversion
        ),
    )


def _validate_ciphertext(trace, value):
    # A traced value's state is its verified IR type.
    return None if type(value) is TracedValue else NotImplemented


def _modulus_raise(trace, value, target_depth=0):
    return trace.emit(ck.ModulusRaiseOp, value, target_depth=int(target_depth))


def _encapsulated_modulus_raise(
    trace,
    value,
    low_key,
    return_key,
    *,
    low_p_moduli,
    return_prime,
    return_p_moduli,
    target_depth=0,
    moddown_rounding="nearest",
):
    return trace.emit(
        ck.EncapsulatedModulusRaiseOp,
        value,
        low_key,
        return_key,
        target_depth=int(target_depth),
        low_p_moduli=[int(m) for m in low_p_moduli],
        return_prime=int(return_prime),
        return_p_moduli=[int(m) for m in return_p_moduli],
        moddown_rounding=moddown_rounding,
    )


def _reinterpret(
    trace, value, target_scale, *, max_relative_change=None, inplace=False
):
    from fhelium.eager._engine import reinterpreted_scale

    scale = reinterpreted_scale(value.scale, target_scale, max_relative_change)
    return _result(
        value,
        trace.emit(ck.ReinterpretScaleOp, value, scale=float(scale)),
        inplace,
    )


# Operations of term-wise sums: additions (0), plaintext products (1) and
# rotations (2). Logical products count whatever their operands are.
_TERMWISE: dict[type, int] = {
    ck.AddOp: 0,
    lg.AddOp: 0,
    ck.MultiplyPlaintextOp: 1,
    lg.MultiplyOp: 1,
    ck.RotateOp: 2,
    lg.RollOp: 2,
}


_HANDLERS: dict[str, Callable[..., object]] = {
    "reinterpret_at_scale": _reinterpret,
    "iter_rotations_with_keys": _iter_rotations_with_keys,
    "validate_ciphertext": _validate_ciphertext,
    "sum_rotations": _sum_rotations,
    "sum_plaintext_product_groups": _sum_plaintext_product_groups,
    "sum_integer_scalar_products": _sum_integer_scalar_products,
    "multiply_by_monomial": _multiply_by_monomial,
    "rotate_by_step": _rotate_by_step,
    "rotate_many_by_steps": _rotate_many_by_steps,
    "add_scalar": _add_scalar,
    "multiply_constant": _multiply_constant,
    "sum_ciphertexts": _sum_ciphertexts,
    "sum_ciphertext_batch": _sum_ciphertext_batch,
    "prepare_plaintext_for_addition": _prepare_plaintext,
    "prepare_plaintext_for_multiplication": _prepare_plaintext_for_multiplication,
    "sum_rotated_plaintext_product_groups": _sum_rotated_plaintext_product_groups,
    "switch_key": _switch_key,
    "montgomery_residues_to_standard_residues": _unary(ck.ToStandardOp),
    "modulus_raise": _modulus_raise,
    "encapsulated_modulus_raise": _encapsulated_modulus_raise,
    "bootstrap": _Trace.bootstrap,
    "all_reduce_add_ciphertext": _Trace.all_reduce,
    "encode": _encode,
    "prepare_compressed_plaintext": _prepare_compressed,
    "integer_coefficients_to_rns": _to_rns,
    "standard_residues_to_montgomery_residues": _unary(ck.ToMontgomeryOp),
    "coefficient_domain_to_ntt_domain": _unary(ck.ToNttOp),
    "ntt_domain_to_coefficient_domain": _unary(ck.FromNttOp),
    "add": _binary(ck.AddOp),
    "subtract": _binary(ck.SubtractOp),
    "negate": _unary(ck.NegateOp),
    "multiply": _multiply,
    "multiply_plaintext": _binary(ck.MultiplyPlaintextOp),
    "multiply_integer_scalar": _multiply_integer_scalar,
    "add_plaintext": _binary(ck.AddPlaintextOp),
    "sum_plaintext_products": _sum_plaintext_products,
    "relinearize": _relinearize,
    "rotate_with_key": _rotate_with_key,
    "rotate_many_with_keys": _rotate_many_with_keys,
    "conjugate": _conjugate,
    "rescale_to_next_depth": _rescale,
    "mod_switch_to_depth": _mod_switch,
}


# --------------------------------------------------------------------------
# Entry
# --------------------------------------------------------------------------

_SOURCE_TYPES = (
    torch.Tensor,
    Ciphertext,
    Plaintext,
    CompressedPlaintext,
    KeySwitchKey,
)


def _locate(
    value: object,
    path: Path,
    found: dict[int, Path],
    plaintexts: list[Plaintext | CompressedPlaintext],
    depth: int = 0,
) -> None:
    """Record the paths of the material values reachable from the arguments and collect the batched plaintexts among them."""

    if isinstance(value, _SOURCE_TYPES):
        found.setdefault(id(value), path)
        if (
            isinstance(value, (Plaintext, CompressedPlaintext))
            and value.batch_shape
        ):
            plaintexts.append(value)
    elif depth < 4 and isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _locate(
                item, (*path, ("index", index)), found, plaintexts, depth + 1
            )
    elif depth < 4 and isinstance(value, dict):
        for key, item in value.items():
            _locate(item, (*path, ("key", key)), found, plaintexts, depth + 1)


def _same_view(expected: torch.Tensor, tensor: torch.Tensor) -> bool:
    return bool(
        expected.shape == tensor.shape
        and expected.stride() == tensor.stride()
        and expected.storage_offset() == tensor.storage_offset()
        and expected.dtype == tensor.dtype
    )


def _contiguous(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.device]:
    strides = []
    step = 1
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return shape, tuple(reversed(strides)), dtype, device


def _rebuild(structure: object, results: Sequence[TracedValue]) -> object:
    """The output structure ``structure`` of result indices with ``results``."""
    if isinstance(structure, int):
        return results[structure]
    return type(cast(Any, structure))(
        _rebuild(item, results) for item in cast(Any, structure)
    )


def _flatten(value: object, results: list[TracedValue]) -> Any:
    if type(value) is TracedValue:
        results.append(value)
        return len(results) - 1
    if isinstance(value, (tuple, list)):
        return type(value)(_flatten(item, results) for item in value)
    raise TypeError(
        f"captured outputs must be traced values, got {type(value).__name__}"
    )


def capture(
    function: Callable[..., object],
    engine: Engine,
    arguments: Sequence[object],
    *,
    context: ir.Context | None = None,
    name: str = "entry",
    names: Mapping[int, str] | None = None,
    nested: bool = True,
) -> CapturedFunction:
    """Call ``function(*arguments)`` once and record its Engine calls.

    Ciphertext arguments become function arguments typed by their current
    state; other arguments are passed unchanged, and the values that the
    function consumes from them become located materials. ``names`` maps
    ``id(material)`` to the symbol that material receives instead of a
    generated one. With ``nested``, calls of compiled callables that are not
    inlined record calls of their specializations (:meth:`_Trace.call`);
    otherwise those callables are inlined.
    """

    context = context or create_context()
    positions = tuple(
        i for i, a in enumerate(arguments) if isinstance(a, Ciphertext)
    )
    device = next(
        (arguments[i].data.device for i in positions),  # type: ignore[union-attr]
        None,
    )
    sources: dict[int, Path] = {}
    plaintexts: list[Plaintext | CompressedPlaintext] = []
    for index, argument in enumerate(arguments):
        if index not in positions:
            _locate(argument, (("index", index),), sources, plaintexts)
    with context, ir.Location.unknown(context):
        trace = _Trace(
            context, engine, device, sources, names, plaintexts, nested
        )
        module = trace.module = ir.Module.create()
        input_types = [
            trace.ciphertext_type(arguments[i])  # type: ignore[arg-type]
            for i in positions
        ]
        with ir.InsertionPoint(module.body):
            function_op = func.FuncOp(
                name, ir.FunctionType.get(input_types, [])
            )
        function_op.attributes["fhelium_ckks.chain"] = trace.chain
        block = function_op.add_entry_block()
        call_arguments = list(arguments)
        for position, argument in zip(positions, block.arguments):
            call_arguments[position] = TracedValue(
                trace,
                argument,
                arguments[position].data.device,  # type: ignore[union-attr]
            )
        with ir.InsertionPoint(block):
            with (
                engine.capture_hook(trace.handle),
                constant_cache_overlay(),
                _TensorRecorder(trace),
            ):
                returned = function(*call_arguments)
            results: list[TracedValue] = []
            outputs = _flatten(returned, results)
            func.ReturnOp([result.value for result in results])
        function_op.attributes["function_type"] = ir.TypeAttr.get(
            ir.FunctionType.get(input_types, [r.value.type for r in results])
        )
    return CapturedFunction(
        context=context,
        module=module,
        config=engine.config,
        materials=trace.materials,
        outputs=outputs,
        name=name,
        arguments=positions,
        sources=trace.located,
        calls=trace.calls,
        derived=trace.derived,
        units=trace.units,
        termwise=bool(trace.termwise[0])
        and max(trace.termwise[1], trace.termwise[2]) >= 2,
        plaintext_sums=trace.plaintext_sums,
    )

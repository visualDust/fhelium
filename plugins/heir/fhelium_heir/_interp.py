"""Interpreter for the data-independent parts of HEIR functions.

The translator executes HEIR functions at translation time: the packing functions of the client, the plaintext preprocessing function of the server, and the server computation over abstract ciphertexts. Integer and index arithmetic, ``scf`` loops and conditionals with constant operands, ``tensor`` element and slice operations and ``func.call`` are evaluated here; dialect operations on ciphertexts and plaintexts are delegated to handlers supplied by the caller. Tensors are NumPy arrays: ``float64`` for floating-point elements, ``int64`` for integers and ``object`` for ciphertext or plaintext elements.

In *trace* mode floating-point tensors carry element identities instead of numbers, so floating-point arithmetic and non-zero floating-point constants are rejected.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ._heir import Module, UnsupportedProgram
from ._syntax import Block, Builtin, Dense, Number, Op, Shaped

DYNAMIC = -(2**63)

Handler = Callable[["Interpreter", Op, list[Any]], list[Any]]


def _dtype(element: Any) -> Any:
    if isinstance(element, Builtin):
        name = element.name
        if name.startswith("f") or name in ("bf16", "tf32"):
            return np.float64
        return np.int64
    return object


_HEX_TYPES = {
    "f16": "<f2",
    "f32": "<f4",
    "f64": "<f8",
    "i8": "<i1",
    "i16": "<i2",
    "i32": "<i4",
    "i64": "<i8",
    "index": "<i8",
}


def dense_array(attribute: Dense) -> np.ndarray:
    """The value of a ``dense<...>`` attribute as a NumPy array of its shape."""

    t = attribute.type
    if not isinstance(t, Shaped):
        raise UnsupportedProgram(f"unsupported dense attribute type {t!r}")
    shape = tuple(int(d) for d in t.shape)  # type: ignore[arg-type]
    element = t.element
    dtype = _dtype(element)
    payload = attribute.payload
    count = int(np.prod(shape))
    if isinstance(payload, str):
        name = element.name if isinstance(element, Builtin) else ""
        raw = bytes.fromhex(payload[2:])
        if name == "i1":
            values = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
        elif name in _HEX_TYPES:
            values = np.frombuffer(raw, dtype=_HEX_TYPES[name]).astype(dtype)
        else:
            raise UnsupportedProgram(f"unsupported dense element type {name}")
        if values.size == 1:
            return np.full(shape, values[0], dtype=dtype)
        return values.reshape(shape).copy()
    if isinstance(payload, list):
        values = np.asarray(payload, dtype=dtype)
        if values.size == 1 and count != 1:
            return np.full(shape, values.reshape(-1)[0], dtype=dtype)
        return values.reshape(shape).copy()
    return np.full(shape, payload, dtype=dtype)


def _signed_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _signed_rem(a: int, b: int) -> int:
    return a - b * _signed_div(a, b)


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


_CMP = {
    0: lambda a, b: a == b,
    1: lambda a, b: a != b,
    2: lambda a, b: a < b,
    3: lambda a, b: a <= b,
    4: lambda a, b: a > b,
    5: lambda a, b: a >= b,
    6: lambda a, b: a < b,
    7: lambda a, b: a <= b,
    8: lambda a, b: a > b,
    9: lambda a, b: a >= b,
}

_INT_BINARY: dict[str, Callable[[Any, Any], Any]] = {
    "arith.addi": lambda a, b: a + b,
    "arith.subi": lambda a, b: a - b,
    "arith.muli": lambda a, b: a * b,
    "arith.divsi": _signed_div,
    "arith.divui": lambda a, b: a // b,
    "arith.floordivsi": lambda a, b: a // b,
    "arith.ceildivsi": _ceil_div,
    "arith.ceildivui": _ceil_div,
    "arith.remsi": _signed_rem,
    "arith.remui": lambda a, b: a % b,
    "arith.andi": lambda a, b: a & b,
    "arith.ori": lambda a, b: a | b,
    "arith.xori": lambda a, b: a ^ b,
    "arith.shli": lambda a, b: a << b,
    "arith.shrsi": lambda a, b: a >> b,
    "arith.shrui": lambda a, b: a >> b,
    "arith.maxsi": max,
    "arith.minsi": min,
    "arith.maxui": max,
    "arith.minui": min,
}

_FLOAT_BINARY: dict[str, Callable[[Any, Any], Any]] = {
    "arith.addf": lambda a, b: a + b,
    "arith.subf": lambda a, b: a - b,
    "arith.mulf": lambda a, b: a * b,
    "arith.divf": lambda a, b: a / b,
    "arith.maximumf": np.maximum,
    "arith.minimumf": np.minimum,
    "arith.maxnumf": np.fmax,
    "arith.minnumf": np.fmin,
}

_IDENTITY = {
    "arith.index_cast",
    "arith.index_castui",
    "arith.extsi",
    "arith.extui",
    "arith.trunci",
    "tensor.cast",
}

_FLOAT_IDENTITY = {"arith.extf", "arith.truncf"}


def _uses(op: Op, cache: dict[int, frozenset[str]]) -> frozenset[str]:
    """Values read by ``op`` or by any operation nested in its regions."""
    key = id(op)
    found = cache.get(key)
    if found is None:
        names = set(op.operands)
        for region in op.regions:
            for block in region.blocks:
                for inner in block.operations:
                    names |= _uses(inner, cache)
        found = cache[key] = frozenset(names)
    return found


class _BlockInfo:
    __slots__ = ("defined", "last_use")

    def __init__(self, block: Block, cache: dict[int, frozenset[str]]) -> None:
        self.defined = {name for name, _ in block.arguments}
        self.last_use: dict[str, int] = {}
        for index, op in enumerate(block.operations):
            for name in _uses(op, cache):
                self.last_use[name] = index
            self.defined.update(op.results)


class Interpreter:
    """Evaluate HEIR functions with caller-supplied dialect handlers."""

    def __init__(
        self,
        module: Module,
        handlers: dict[str, Handler] | None = None,
        *,
        trace: bool = False,
    ) -> None:
        self.module = module
        self.handlers = handlers or {}
        self.trace = trace
        self._uses: dict[int, frozenset[str]] = {}
        self._blocks: dict[int, _BlockInfo] = {}
        self.env: dict[str, Any] = {}
        self.loops: list[int] = []
        self.frame = 0

    # -- functions and blocks ------------------------------------------------
    def call(self, function: Op, arguments: list[Any]) -> list[Any]:
        saved = self.env, self.loops
        self.env, self.loops = {}, []
        self.frame += 1
        try:
            return self.block(function.regions[0].blocks[0], arguments)
        finally:
            self.env, self.loops = saved

    def block(self, block: Block, arguments: list[Any]) -> list[Any]:
        info = self._blocks.get(id(block))
        if info is None:
            info = self._blocks[id(block)] = _BlockInfo(block, self._uses)
        env = self.env
        for (name, _), value in zip(block.arguments, arguments, strict=True):
            env[name] = value
        for index, op in enumerate(block.operations):
            if op.name in ("scf.yield", "func.return"):
                return [
                    self.take(name, info, index, op) for name in op.operands
                ]
            self.current = (info, index)
            results = self.execute(op)
            for name, value in zip(op.results, results, strict=True):
                env[name] = value
        return []

    def take(self, name: str, info: _BlockInfo, index: int, op: Op) -> Any:
        """The value of ``name``, copied unless this use ends its lifetime in its block."""
        value = self.env[name]
        if isinstance(value, np.ndarray) and not (
            name in info.defined
            and info.last_use.get(name) == index
            and op.operands.count(name) == 1
        ):
            return value.copy()
        return value

    def owned(self, op: Op, position: int) -> Any:
        info, index = self.current
        return self.take(op.operands[position], info, index, op)

    def operands(self, op: Op) -> list[Any]:
        env = self.env
        return [env[name] for name in op.operands]

    # -- operations ------------------------------------------------------------
    def execute(self, op: Op) -> list[Any]:
        name = op.name
        handler = self.handlers.get(name)
        if handler is not None and name != "func.call":
            return handler(self, op, self.operands(op))
        method = _OPS.get(name)
        if method is not None:
            return method(self, op)
        if name in _INT_BINARY:
            a, b = self.operands(op)
            return [_INT_BINARY[name](a, b)]
        if name in _FLOAT_BINARY:
            if self.trace:
                raise UnsupportedProgram(
                    f"{name} on packed data is not a data movement"
                )
            a, b = self.operands(op)
            return [_FLOAT_BINARY[name](a, b)]
        if name in _IDENTITY or name in _FLOAT_IDENTITY:
            return [self.env[op.operands[0]]]
        raise UnsupportedProgram(f"unsupported operation {name}")

    def op_constant(self, op: Op) -> list[Any]:
        value = op.attribute("value")
        if isinstance(value, Dense):
            array = dense_array(value)
            if self.trace and array.dtype == np.float64 and array.any():
                raise UnsupportedProgram(
                    "packing functions with non-zero floating-point constants "
                    "are not supported"
                )
            return [array]
        if isinstance(value, Number):
            if self.trace and isinstance(value.value, float) and value.value:
                raise UnsupportedProgram(
                    "packing functions with non-zero floating-point constants "
                    "are not supported"
                )
            return [value.value]
        if isinstance(value, bool):
            return [value]
        raise UnsupportedProgram(f"unsupported constant {value!r}")

    def op_negf(self, op: Op) -> list[Any]:
        if self.trace:
            raise UnsupportedProgram("arith.negf on packed data")
        return [-self.env[op.operands[0]]]

    def op_sitofp(self, op: Op) -> list[Any]:
        if self.trace:
            raise UnsupportedProgram(
                "integer-to-float conversion on packed data"
            )
        value = self.env[op.operands[0]]
        return [
            np.asarray(value, dtype=np.float64)
            if isinstance(value, np.ndarray)
            else float(value)
        ]

    def op_cmpi(self, op: Op) -> list[Any]:
        a, b = self.operands(op)
        predicate = op.attribute("predicate")
        compare = _CMP[int(predicate.value)]
        return [compare(a, b)]

    def op_select(self, op: Op) -> list[Any]:
        c, a, b = self.operands(op)
        return [a if c else b]

    def op_for(self, op: Op) -> list[Any]:
        lower, upper, step = (self.env[name] for name in op.operands[:3])
        values = [self.owned(op, k) for k in range(3, len(op.operands))]
        body = op.regions[0].blocks[0]
        self.loops.append(0)
        try:
            for induction in range(lower, upper, step):
                self.loops[-1] = induction
                values = self.block(body, [induction, *values])
        finally:
            self.loops.pop()
        return values

    def op_if(self, op: Op) -> list[Any]:
        condition = self.env[op.operands[0]]
        regions = op.regions
        if condition:
            return self.block(regions[0].blocks[0], [])
        if len(regions) > 1 and regions[1].blocks:
            return self.block(regions[1].blocks[0], [])
        return []

    def op_call(self, op: Op) -> list[Any]:
        callee = op.attribute("callee").name
        function = self.module.functions.get(callee)
        if function is None:
            raise UnsupportedProgram(f"call to undefined function @{callee}")
        arguments = [self.owned(op, k) for k in range(len(op.operands))]
        handler = self.handlers.get("func.call")
        if handler is not None:
            handled = handler(self, op, arguments)
            if handled is not NotImplemented:
                return handled
        return self.call(function, arguments)

    def op_empty(self, op: Op) -> list[Any]:
        t = op.result_types[0]
        dims = iter(self.operands(op))
        shape = tuple(next(dims) if d is None else d for d in t.shape)
        dtype = _dtype(t.element)
        return [
            np.zeros(shape, dtype=dtype)
            if dtype is not object
            else np.empty(shape, dtype=object)
        ]

    def op_extract(self, op: Op) -> list[Any]:
        tensor, *indices = self.operands(op)
        value = tensor[tuple(indices)]
        if isinstance(value, np.generic):
            value = value.item()
        return [value]

    def op_insert(self, op: Op) -> list[Any]:
        scalar = self.env[op.operands[0]]
        tensor = self.owned(op, 1)
        indices = tuple(self.env[name] for name in op.operands[2:])
        tensor[indices] = scalar
        return [tensor]

    def _slice(
        self, op: Op, first: int
    ) -> tuple[list[int], list[int], list[int]]:
        segments = op.attribute("operandSegmentSizes").values
        operands = op.operands
        start = sum(segments[:first])
        dynamic = []
        for count in segments[first:]:
            dynamic.append(
                [self.env[n] for n in operands[start : start + count]]
            )
            start += count
        result = []
        for static, values in zip(
            (
                op.attribute(k).values
                for k in ("static_offsets", "static_sizes", "static_strides")
            ),
            dynamic,
            strict=True,
        ):
            items = iter(values)
            result.append(
                [next(items) if s == DYNAMIC else int(s) for s in static]
            )
        return result[0], result[1], result[2]

    @staticmethod
    def _index(offsets, sizes, strides):
        return tuple(
            slice(o, o + s * st, st)
            if st > 0
            else [o + k * st for k in range(s)]
            for o, s, st in zip(offsets, sizes, strides, strict=True)
        )

    def op_extract_slice(self, op: Op) -> list[Any]:
        source = self.env[op.operands[0]]
        offsets, sizes, strides = self._slice(op, 1)
        part = source[self._index(offsets, sizes, strides)].copy()
        target = op.result_types[0].shape
        if len(target) != len(sizes):
            # Rank reduction drops unit dimensions, matched from the left.
            shape: list[int] = []
            for k, size in enumerate(sizes):
                j = len(shape)
                spare = (len(sizes) - k) - (len(target) - j)
                if j < len(target) and (
                    spare == 0 or size != 1 or target[j] == 1
                ):
                    shape.append(size)
            part = part.reshape(shape)
        return [part]

    def op_insert_slice(self, op: Op) -> list[Any]:
        source = self.env[op.operands[0]]
        dest = self.owned(op, 1)
        offsets, sizes, strides = self._slice(op, 2)
        dest[self._index(offsets, sizes, strides)] = np.reshape(source, sizes)
        return [dest]

    def op_from_elements(self, op: Op) -> list[Any]:
        t = op.result_types[0]
        values = self.operands(op)
        array = np.empty(len(values), dtype=_dtype(t.element))
        for k, value in enumerate(values):
            array[k] = value
        return [array.reshape(t.shape)]

    def op_splat(self, op: Op) -> list[Any]:
        t = op.result_types[0]
        value = self.env[op.operands[0]]
        array = np.empty(tuple(t.shape), dtype=_dtype(t.element))
        array.fill(value)
        return [array]

    def op_reshape(self, op: Op) -> list[Any]:
        source = self.env[op.operands[0]]
        return [np.reshape(source, op.result_types[0].shape).copy()]

    def op_while(self, op: Op) -> list[Any]:
        raise UnsupportedProgram(
            "scf.while is not supported; loops must have constant bounds"
        )


_OPS: dict[str, Callable[[Interpreter, Op], list[Any]]] = {
    "arith.constant": Interpreter.op_constant,
    "arith.negf": Interpreter.op_negf,
    "arith.sitofp": Interpreter.op_sitofp,
    "arith.uitofp": Interpreter.op_sitofp,
    "arith.cmpi": Interpreter.op_cmpi,
    "arith.select": Interpreter.op_select,
    "scf.for": Interpreter.op_for,
    "scf.if": Interpreter.op_if,
    "scf.while": Interpreter.op_while,
    "func.call": Interpreter.op_call,
    "tensor.empty": Interpreter.op_empty,
    "tensor.extract": Interpreter.op_extract,
    "tensor.insert": Interpreter.op_insert,
    "tensor.extract_slice": Interpreter.op_extract_slice,
    "tensor.insert_slice": Interpreter.op_insert_slice,
    "tensor.from_elements": Interpreter.op_from_elements,
    "tensor.splat": Interpreter.op_splat,
    "tensor.collapse_shape": Interpreter.op_reshape,
    "tensor.expand_shape": Interpreter.op_reshape,
}

__all__ = ["DYNAMIC", "Interpreter", "dense_array"]

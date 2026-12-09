r"""Translation of a HEIR CKKS module into FHElium Python source.

The translator first evaluates the module at translation time. The client packing functions are traced to index tables, the server preprocessing function is evaluated to the slot messages of its plaintexts, and the server computation is executed over abstract ciphertexts that carry an FHElium level and an actual-scale expression (:mod:`fhelium_heir._scale`). A HEIR level $h$ maps to FHElium level $h+o$, where $o$ is the lower endpoint of :func:`fhelium_heir.level_range`; $o=0$ when the module supplies its own parameters. Plaintext encoding scales and input encryption scales are solved so that every addition sees equal actual scales; the solved values are written into the generated source as literals.

The code generator then emits the server computation operation by operation: ``scf.for`` and ``scf.if`` become Python ``for`` and ``if`` statements, tensors of ciphertexts become Python lists, index arithmetic becomes Python integer arithmetic, and CKKS operations become Engine calls or :mod:`fhelium_heir._runtime` helpers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

import fhelium as fh
from fhelium.eager import Engine

from . import _scale
from ._heir import (
    HEIR_NIGHTLY,
    Module,
    UnsupportedProgram,
    interface,
    is_ciphertext,
    is_ciphertext_tensor,
    is_plaintext,
    load_module,
    symbol_name,
)
from ._interp import DYNAMIC, Interpreter
from ._options import bootstrap_plan, resolve_parameters, level_range
from ._syntax import Builtin, Dialect, Number, Op, Shaped

# -- abstract values -----------------------------------------------------------


@dataclass
class _Ct:
    level: int
    scale: _scale.Node
    size: int = 2


@dataclass
class _Pt:
    message: np.ndarray


class _Storage(dict):
    pass


@dataclass
class _Token:
    index: int


_CT_BINARY = {
    "ckks.add": "add",
    "ckks.sub": "subtract",
    "lwe.radd": "add",
    "lwe.rsub": "subtract",
}
_CT_PLAIN = {
    "ckks.add_plain": "add_plaintext",
    "ckks.sub_plain": "subtract_plaintext",
    "ckks.mul_plain": "multiply_plaintext",
    "lwe.radd_plain": "add_plaintext",
    "lwe.rsub_plain": "subtract_plaintext",
    "lwe.rmul_plain": "multiply_plaintext",
}
_CT_UNARY = {
    "ckks.negate",
    "lwe.rnegate",
    "ckks.relinearize",
    "ckks.rescale",
    "ckks.level_reduce",
    "ckks.rotate",
    "ckks.bootstrap",
}
_CT_OPS = (
    set(_CT_BINARY) | set(_CT_PLAIN) | _CT_UNARY | {"ckks.mul", "lwe.rmul"}
)
_STRUCTURE = {
    "arith.constant",
    "scf.for",
    "scf.if",
    "scf.yield",
    "func.call",
    "func.return",
    "tensor.empty",
    "tensor.extract",
    "tensor.insert",
    "tensor.extract_slice",
    "tensor.insert_slice",
    "tensor.from_elements",
    "tensor.splat",
    "tensor.collapse_shape",
    "tensor.expand_shape",
    "tensor.cast",
    "preprocessing.load",
    "lwe.rlwe_encode",
}
_INT_OPS = {
    "arith.addi": "({a} + {b})",
    "arith.subi": "({a} - {b})",
    "arith.muli": "({a} * {b})",
    "arith.floordivsi": "({a} // {b})",
    "arith.divui": "({a} // {b})",
    "arith.remui": "({a} % {b})",
    "arith.divsi": "_rt.divsi({a}, {b})",
    "arith.remsi": "_rt.remsi({a}, {b})",
    "arith.ceildivsi": "_rt.ceildivsi({a}, {b})",
    "arith.ceildivui": "_rt.ceildivsi({a}, {b})",
    "arith.andi": "({a} & {b})",
    "arith.ori": "({a} | {b})",
    "arith.xori": "({a} ^ {b})",
    "arith.shli": "({a} << {b})",
    "arith.shrsi": "({a} >> {b})",
    "arith.shrui": "({a} >> {b})",
    "arith.maxsi": "max({a}, {b})",
    "arith.minsi": "min({a}, {b})",
    "arith.maxui": "max({a}, {b})",
    "arith.minui": "min({a}, {b})",
}
_CMP = {
    0: "==",
    1: "!=",
    2: "<",
    3: "<=",
    4: ">",
    5: ">=",
    6: "<",
    7: "<=",
    8: ">",
    9: ">=",
}
_INT_CASTS = {
    "arith.index_cast",
    "arith.index_castui",
    "arith.extsi",
    "arith.extui",
    "arith.trunci",
}


def _shape(t: Any) -> tuple[int, ...]:
    """Static shape of a HEIR tensor type."""
    if any(extent is None for extent in t.shape):
        raise UnsupportedProgram(
            "tensors with dynamic shapes are not supported"
        )
    return tuple(int(extent) for extent in t.shape)


def _size(t: Any) -> int:
    return math.prod(_shape(t))


def _kind(t: Any) -> str:
    """Generated-code category of a value of HEIR type ``t``."""
    if is_ciphertext(t):
        return "ct"
    if is_ciphertext_tensor(t):
        return "list"
    if is_plaintext(t):
        return "pt"
    if isinstance(t, Dialect) and t.name == "preprocessing.storage":
        return "storage"
    if isinstance(t, Builtin) and (t.name == "index" or t.name.startswith("i")):
        return "int"
    return "host"


def _is_client(roles: list[str]) -> bool:
    """Whether a function with these ``heir.interface`` roles runs only on the client or in preprocessing."""
    return "server.preprocessing" in roles or any(
        role.startswith("client.") and role != "client.preprocessed"
        for role in roles
    )


# -- parameters ----------------------------------------------------------------


def _parameters_and_source(
    parameters: Any, module: Module
) -> tuple[fh.CkksParameters, str]:
    if parameters is None:
        scheme = module.scheme
        groups, start = [], 0
        for count in scheme.moduli_per_level:
            groups.append(tuple(scheme.Q[start : start + count]))
            start += count
        arguments: dict[str, Any] = dict(
            groups=tuple(reversed(groups)),
            auxiliary=tuple(scheme.P),
            scale=float(2**scheme.log_default_scale),
        )
        try:
            built = fh.CkksParameters.suffix_chain(
                ring=fh.Ring(logN=scheme.logN), **arguments
            )
        except (ValueError, TypeError) as error:
            raise UnsupportedProgram(
                f"the HEIR scheme parameters do not form an FHElium parameter set ({error}); "
                "generate the module with the parameter file of fhelium_heir.heir_options"
            ) from error
        text = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
        return (
            built,
            f"fh.CkksParameters.suffix_chain(ring=fh.Ring(logN={scheme.logN}), {text})",
        )
    if isinstance(parameters, str):
        parameters = fh.Preset(parameters)
    if isinstance(parameters, fh.Preset):
        return resolve_parameters(
            parameters
        ), f"fh.CkksParameters.parse(fh.Preset.{parameters.name})"
    parameter_fields = parameters.dumps()
    parameter_fields.pop("fhelium_version", None)
    return parameters, f"fh.CkksParameters.parse({parameter_fields!r})"


# -- literals -----------------------------------------------------------------------


def _float_list(values: np.ndarray) -> tuple[str, str]:
    """Shortest literal text of float values and the Torch dtype that reproduces them."""
    if np.array_equal(values.astype(np.float32).astype(np.float64), values):
        return "(" + ", ".join(
            str(np.float32(v)) for v in values
        ) + ",)", "torch.float32"
    return "(" + ", ".join(
        repr(float(v)) for v in values
    ) + ",)", "torch.float64"


def _period(values: np.ndarray) -> int:
    n = values.size
    for p in range(1, n + 1):
        if n % p == 0 and np.array_equal(
            values.reshape(-1, p), np.broadcast_to(values[:p], (n // p, p))
        ):
            return p
    return n


def _slots_literal(values: np.ndarray, count: str) -> str:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    period = values[: _period(values)]
    text, dtype = _float_list(period)
    suffix = "" if dtype == "torch.float64" else f", {dtype}"
    return f"_rt.slots({text}, {count}{suffix})"


def _index_literal(values: np.ndarray, count: str) -> str:
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    n = values.size
    if n > 1:
        step = int(values[1] - values[0])
        if np.array_equal(values, values[0] + step * np.arange(n)):
            if str(n) == count or count.isidentifier():
                return f"_rt.progression({int(values[0])}, {step}, {count})"
    period = values[: _period(values)]
    if n > 1 and period.size > 1:
        step = int(period[1] - period[0])
        if np.array_equal(period, period[0] + step * np.arange(period.size)):
            reps = n // period.size
            return (
                f"_rt.progression({int(period[0])}, {step}, {period.size}).repeat({count} // {period.size})"
                if reps > 1
                else f"_rt.progression({int(period[0])}, {step}, {period.size})"
            )
    return (
        "_rt.index((" + ", ".join(str(int(v)) for v in period) + f",), {count})"
    )


# -- translation ------------------------------------------------------------------


class _Translation:
    def __init__(
        self,
        text: str,
        parameters: Any,
        plan: Mapping[str, Any] | None,
        headroom_bits: float,
        compile_server: bool,
    ) -> None:
        self.module = load_module(text)
        self.parameters, self.parameters_source = _parameters_and_source(
            parameters, self.module
        )
        if parameters is None:
            self.offset = 0
        else:
            self.offset = level_range(
                self.parameters, plan, headroom_bits=headroom_bits
            )[0]
        self.plan_arguments = None if plan is None else dict(plan)
        self.compile_server = compile_server
        self.slots = self.parameters.ring.num_slots
        self._plan: Any = None
        self.facts: dict[int, dict[tuple, Any]] = {}
        self.encodes: dict[int, dict[tuple, np.ndarray]] = {}
        self.bootstraps: dict[tuple[int, float], int] = {}
        self.inputs: dict[int, tuple[int, _scale.Node]] = {}
        self.relinearizations: set[int] = set()
        self.rotations: set[tuple[int, int]] = set()
        entries = self.module.functions_with_role("entry")
        if len(entries) != 1:
            raise UnsupportedProgram(
                "the module must have exactly one entry function"
            )
        self.entry = entries[0]
        self.name = interface(self.entry)["func_name"]
        self._check_operations()

    # -- level and scale ----------------------------------------------------------
    def level(self, t: Any) -> int:
        level = self.module.ciphertext_type(t).level
        heir_level = level
        level = self.offset + heir_level
        if not 0 <= level <= (len(self.parameters.chain) - 1):
            raise UnsupportedProgram(
                f"HEIR level {heir_level} maps to FHElium level {level}, outside the parameter set's levels 0..{(len(self.parameters.chain) - 1)}"
            )
        return level

    def nominal(self, bits: int, level: int) -> float:
        default = self.parameters.chain.scales[level]
        return (
            default if abs(math.log2(default) - bits) < 0.5 else float(2**bits)
        )

    def scale_bits(self, t: Any) -> int:
        if is_ciphertext(t):
            return self.module.ciphertext_type(t).scale_bits
        return self.module.plaintext_type(t).scale_bits

    @property
    def plan(self) -> Any:
        if self._plan is None:
            if self.plan_arguments is None:
                raise UnsupportedProgram(
                    "the module contains ckks.bootstrap; pass the bootstrap plan arguments (plan=...)"
                )
            self._plan = bootstrap_plan(
                Engine(self.parameters), self.plan_arguments
            )
        return self._plan

    # -- input validation ---------------------------------------------------------
    def _check_operations(self) -> None:
        attributes = self.module.op.attributes
        if "scheme.bgv" in attributes or "scheme.bfv" in attributes:
            raise UnsupportedProgram("BGV/BFV programs are not supported")
        unknown: set[str] = set()

        def visit(op: Op) -> None:
            if op.name.startswith("kernel."):
                raise UnsupportedProgram(
                    f"{op.name} is not supported; generate the module with hasKernelLinearTransform=0 and hasKernelChebyshev=0"
                )
            if op.name == "scf.while":
                raise UnsupportedProgram(
                    "data-dependent loops (scf.while) are not supported"
                )
            for region in op.regions:
                for block in region.blocks:
                    for inner in block.operations:
                        visit(inner)
            if (
                op.name in _CT_OPS
                or op.name in _STRUCTURE
                or op.name == "func.func"
            ):
                return
            if op.name.startswith(("arith.", "preprocessing.", "lwe.")):
                return
            unknown.add(op.name)

        for function in self.module.functions.values():
            visit(function)
        if unknown:
            raise UnsupportedProgram(
                "unsupported operations: " + ", ".join(sorted(unknown))
            )

    # -- translation-time evaluation ------------------------------------------------
    def evaluate(self) -> None:
        self.storage = self._preprocess()
        handlers = self._server_handlers()
        interpreter = Interpreter(self.module, handlers)
        self.zero_args: dict[int, int] = {}
        arg_attrs = self.entry.properties.get("arg_attrs") or []
        arguments: list[Any] = []
        ordinal = 0
        self.arg_index: dict[int, int] = {}
        for position, (_, t) in enumerate(
            self.entry.regions[0].blocks[0].arguments
        ):
            attrs = arg_attrs[position] if position < len(arg_attrs) else {}
            zero = isinstance(attrs, dict) and "client.enc_zero_arg" in attrs
            element = t.element if isinstance(t, Shaped) else t
            level = self.level(element)
            var = _scale.Var(self.nominal(self.scale_bits(element), level))
            self.inputs[position] = (level, var)
            if zero:
                self.zero_args[position] = int(
                    attrs["client.enc_zero_arg"]["index"].value
                )
            else:
                self.arg_index[position] = ordinal
                ordinal += 1
            if isinstance(t, Shaped):
                value = np.empty(_shape(t), dtype=object)
                for k in range(value.size):
                    value.reshape(-1)[k] = _Ct(level, var)
                arguments.append(value)
            else:
                arguments.append(_Ct(level, var))
        interpreter.call(self.entry, arguments)
        for _, var in self.inputs.values():
            _scale.resolve(var)
        self.input_scales = {
            p: _scale.evaluate(v) for p, (_, v) in self.inputs.items()
        }
        for table in self.facts.values():
            for ctx, value in table.items():
                if isinstance(value, tuple) and value and value[0] == "scale":
                    table[ctx] = _scale.resolve(value[1])

    def _preprocess(self) -> _Storage:
        functions = self.module.functions_with_role("server.preprocessing")
        if not functions:
            return _Storage()
        if len(functions) > 1:
            raise UnsupportedProgram(
                "more than one server.preprocessing function"
            )

        def empty(interp, op, operands):
            return [_Storage()]

        def encode(interp, op, operands):
            return [
                _Pt(
                    np.asarray(operands[0], dtype=np.float64).reshape(-1).copy()
                )
            ]

        def store(interp, op, operands):
            pt, storage, *indices = operands
            site = int(op.attribute("site_id").value)
            storage[(site, *indices)] = pt.message
            return []

        interpreter = Interpreter(
            self.module,
            {
                "preprocessing.empty": empty,
                "lwe.rlwe_encode": encode,
                "preprocessing.store": store,
            },
        )
        (storage,) = interpreter.call(functions[0], [])
        return storage

    def _record(self, interp: Interpreter, op: Op, value: Any) -> None:
        table = self.facts.setdefault(id(op), {})
        ctx = tuple(interp.loops)
        previous = table.get(ctx)
        if previous is not None and previous != value:
            if (
                isinstance(previous, tuple)
                and isinstance(value, tuple)
                and previous[0] == value[0] == "scale"
            ):
                if _scale.equate(previous[1], value[1]):
                    return
            raise UnsupportedProgram(
                f"{op.name} needs different parameters at different calls of its function"
            )
        table[ctx] = value

    def _server_handlers(self) -> dict[str, Any]:
        parameters = self.parameters
        handlers: dict[str, Any] = {}

        def require_equal(op, a: _Ct, b: _Ct) -> None:
            if a.level != b.level:
                raise UnsupportedProgram(
                    f"{op.name} operands have levels {a.level} and {b.level}"
                )
            if not _scale.equate(a.scale, b.scale):
                raise UnsupportedProgram(
                    f"{op.name} operands have actual scales {_scale.evaluate(a.scale)!r} and "
                    f"{_scale.evaluate(b.scale)!r} that no encoding scale reconciles"
                )

        def binary(interp, op, operands):
            a, b = operands
            require_equal(op, a, b)
            return [_Ct(a.level, a.scale, max(a.size, b.size))]

        def negate(interp, op, operands):
            (a,) = operands
            return [_Ct(a.level, a.scale, a.size)]

        def multiply(interp, op, operands):
            a, b = operands
            if a.level != b.level:
                raise UnsupportedProgram(
                    f"{op.name} operands have levels {a.level} and {b.level}"
                )
            return [_Ct(a.level, _scale.product(a.scale, b.scale), 3)]

        def plain(interp, op, operands):
            position = 0 if is_ciphertext(op.operand_types[0]) else 1
            ct: _Ct = operands[position]
            pt_type = op.operand_types[1 - position]
            var = _scale.Var(self.nominal(self.scale_bits(pt_type), ct.level))
            if _CT_PLAIN[op.name] == "multiply_plaintext":
                scale: _scale.Node = _scale.product(ct.scale, var)
            else:
                if not _scale.equate(ct.scale, var):
                    raise UnsupportedProgram(
                        f"{op.name}: plaintext scale cannot match the ciphertext"
                    )
                scale = ct.scale
            self._record(interp, op, ("scale", var))
            return [_Ct(ct.level, scale, ct.size)]

        def relinearize(interp, op, operands):
            (a,) = operands
            self.relinearizations.add(a.level)
            return [_Ct(a.level, a.scale, 2)]

        def rescale(interp, op, operands):
            (a,) = operands
            divisor = parameters.rescale_divisor(parameters.chain[a.level])
            level = self.level(op.result_types[0])
            if level != a.level - 1:
                raise UnsupportedProgram(
                    f"ckks.rescale from level {a.level} produces HEIR level {level}"
                )
            return [
                _Ct(level, _scale.quotient(a.scale, float(divisor)), a.size)
            ]

        def switched(level: int, value: _Ct) -> _Ct:
            if level == value.level:
                return value
            if set(parameters.chain[level]) <= set(
                parameters.chain[value.level]
            ):
                return _Ct(level, value.scale, value.size)
            return _Ct(
                level, _scale.Lit(parameters.chain.scales[level]), value.size
            )

        def level_reduce(interp, op, operands):
            return [switched(self.level(op.result_types[0]), operands[0])]

        def rotate(interp, op, operands):
            (a, *offset) = operands
            step = (
                int(offset[0]) if offset else int(op.attribute("offset").value)
            )
            if step % self.slots:
                self.rotations.add((a.level, -step))
            return [_Ct(a.level, a.scale, a.size)]

        def bootstrap(interp, op, operands):
            (a,) = operands
            plan = self.plan
            source = plan.chain.level(plan.source_basis)
            if a.level < source:
                raise UnsupportedProgram(
                    f"ckks.bootstrap reads level {a.level}, beyond the plan's source level {source}"
                )
            # HEIR may bootstrap a product before its rescale; rescale while that
            # brings the scale closer to the plan's input scale.
            level, scale = a.level, _scale.resolve(a.scale)
            rescales = 0
            target = math.log2(plan.input_scale)
            while level > source:
                lowered = scale / float(
                    parameters.rescale_divisor(parameters.chain[level])
                )
                if abs(math.log2(lowered) - target) >= abs(
                    math.log2(scale) - target
                ):
                    break
                level, scale, rescales = level - 1, lowered, rescales + 1
            entered = switched(source, _Ct(level, _scale.Lit(scale)))
            scale = _scale.evaluate(entered.scale)
            index = self.bootstraps.setdefault(
                (source, scale), len(self.bootstraps)
            )
            lift = max(1, round(plan.input_scale / scale))
            ratio = scale * lift / plan.input_scale
            final = plan.stages()[-1]
            result = _Ct(
                plan.chain.level(final.output_basis),
                _scale.Lit(final.output_scale * ratio),
            )
            output = self.level(op.result_types[0])
            if output > plan.chain.level(final.output_basis):
                raise UnsupportedProgram(
                    f"HEIR expects bootstrap output level {output}, but the plan refreshes to level "
                    f"{plan.chain.level(final.output_basis)}; generate the module with fhelium_heir.heir_options(parameters, plan)"
                )
            self._record(
                interp, op, ("bootstrap", index, rescales, level != source)
            )
            return [switched(output, result)]

        def load(interp, op, operands):
            storage, *indices = operands
            site = int(op.attribute("site_id").value)
            return [_Pt(storage[(site, *indices)])]

        def encode(interp, op, operands):
            message = (
                np.asarray(operands[0], dtype=np.float64).reshape(-1).copy()
            )
            self.encodes.setdefault(id(op), {})[tuple(interp.loops)] = message
            return [_Pt(message)]

        def call(interp, op, operands):
            function = self.module.functions[op.attribute("callee").name]
            if "server.preprocessing" in interface(function).get("roles", []):
                return [self.storage]
            return NotImplemented

        for name in _CT_BINARY:
            handlers[name] = binary
        for name in _CT_PLAIN:
            handlers[name] = plain
        handlers.update(
            {
                "ckks.negate": negate,
                "lwe.rnegate": negate,
                "ckks.mul": multiply,
                "lwe.rmul": multiply,
                "ckks.relinearize": relinearize,
                "ckks.rescale": rescale,
                "ckks.level_reduce": level_reduce,
                "ckks.rotate": rotate,
                "ckks.bootstrap": bootstrap,
                "preprocessing.load": load,
                "lwe.rlwe_encode": encode,
                "func.call": call,
            }
        )
        return handlers

    # -- client packing --------------------------------------------------------------
    def encrypt_tables(self) -> dict[int, list[np.ndarray]]:
        tables: dict[int, list[np.ndarray]] = {}
        for function in self.module.functions_with_role("client.encrypt"):
            index = int(interface(function)["index"].value)
            block = function.regions[0].blocks[0]
            t = block.arguments[0][1]
            if isinstance(t, Shaped):
                size = _size(t)
                value: Any = np.arange(1, size + 1, dtype=np.float64).reshape(
                    _shape(t)
                )
            else:
                value = 1.0

            def encode(interp, op, operands):
                return [
                    _Pt(
                        np.asarray(operands[0], dtype=np.float64)
                        .reshape(-1)
                        .copy()
                    )
                ]

            def encrypt(interp, op, operands):
                return [operands[0]]

            interpreter = Interpreter(
                self.module,
                {"lwe.rlwe_encode": encode, "lwe.rlwe_encrypt": encrypt},
                trace=True,
            )
            (result,) = interpreter.call(function, [value, None])
            messages = (
                list(result.reshape(-1))
                if isinstance(result, np.ndarray)
                else [result]
            )
            tables[index] = [m.message.astype(np.int64) - 1 for m in messages]
        return tables

    def decrypt_tables(self) -> dict[int, tuple[np.ndarray, int]]:
        tables: dict[int, tuple[np.ndarray, int]] = {}
        for function in self.module.functions_with_role("client.decrypt"):
            index = int(interface(function)["index"].value)
            block = function.regions[0].blocks[0]
            t = block.arguments[0][1]
            if isinstance(t, Shaped):
                tokens: Any = np.empty(_shape(t), dtype=object)
                for k in range(tokens.size):
                    tokens.reshape(-1)[k] = _Token(k)
            else:
                tokens = _Token(0)
            periods: set[int] = set()

            def decrypt(interp, op, operands):
                return [operands[0]]

            def decode(interp, op, operands):
                shape = _shape(op.result_types[0])
                period = int(np.prod(shape))
                periods.add(period)
                k = operands[0].index
                return [
                    (
                        k * period + np.arange(1, period + 1, dtype=np.float64)
                    ).reshape(shape)
                ]

            interpreter = Interpreter(
                self.module,
                {"lwe.rlwe_decrypt": decrypt, "lwe.rlwe_decode": decode},
                trace=True,
            )
            (result,) = interpreter.call(function, [tokens, None])
            if len(periods) != 1:
                raise UnsupportedProgram(
                    "decrypt functions decode a varying number of slots"
                )
            tables[index] = (
                np.asarray(result).astype(np.int64) - 1,
                periods.pop(),
            )
        return tables


# -- code generation ------------------------------------------------------------------


class _Codegen:
    def __init__(self, translation: _Translation) -> None:
        self.t = translation
        self.lines: list[str] = []
        self.globals: list[str] = []
        self.messages: dict[bytes, str] = {}
        self.tables = 0
        self.helpers: dict[str, str] = {}
        self.pending: list[Op] = []

    # -- names and literals -------------------------------------------------------
    @staticmethod
    def name(ssa: str) -> str:
        body = "".join(c if c.isalnum() else "_" for c in ssa[1:])
        if body.startswith("arg") and body[3:].isdigit():
            return "a" + body[3:]
        return "v" + body if body[:1].isdigit() else "v_" + body

    def expr(self, ssa: str) -> str:
        return self.literals.get(ssa, self.names.get(ssa) or self.name(ssa))

    def message(self, values: np.ndarray) -> str:
        key = np.asarray(values, dtype=np.float64).tobytes()
        name = self.messages.get(key)
        if name is None:
            if self.t.slots % values.size:
                raise UnsupportedProgram(
                    f"a plaintext of {values.size} slots does not divide the {self.t.slots} slots of the parameter set"
                )
            name = f"_M{len(self.messages)}"
            self.messages[key] = name
            self.globals.append(f"{name} = {_slots_literal(values, 'SLOTS')}")
        return name

    def table(self, op: Op, values: dict[tuple, Any], ctx: str) -> str:
        """A literal when every execution of ``op`` uses the same value, otherwise a table indexed by the enclosing loop variables."""
        distinct = set(values.values())
        if len(distinct) == 1:
            return repr(distinct.pop())
        name = f"_T{self.tables}"
        self.tables += 1
        items = ", ".join(f"{k!r}: {v!r}" for k, v in sorted(values.items()))
        self.globals.append(f"{name} = {{{items}}}")
        return f"{name}[{ctx}]"

    # -- liveness ----------------------------------------------------------------
    def _liveness(self, function: Op) -> None:
        """Mark the values and control operations that the generated code computes.

        CKKS operations, returns and calls of server functions are roots; a needed value needs the runtime operands of its defining operation, a loop-carried value needs its initial and yielded values, and an operation inside a loop or conditional needs the bounds or condition of that operation.
        """
        definitions: dict[str, tuple] = {}
        parents: dict[int, Op | None] = {}
        roots: list[Op] = []

        def walk(block, parent):
            for op in block.operations:
                parents[id(op)] = parent
                for k, result in enumerate(op.results):
                    definitions[result] = ("result", op, k)
                if op.name == "scf.for":
                    body = op.regions[0].blocks[0]
                    definitions[body.arguments[0][0]] = ("induction", op)
                    for k, (arg, _) in enumerate(body.arguments[1:]):
                        definitions[arg] = ("carried", op, k)
                if op.name in _CT_OPS or op.name == "func.return":
                    roots.append(op)
                elif op.name == "func.call":
                    callee = self.t.module.functions[
                        op.attribute("callee").name
                    ]
                    if not _is_client(interface(callee).get("roles", [])):
                        roots.append(op)
                for region in op.regions:
                    for inner in region.blocks:
                        walk(inner, op)

        walk(function.regions[0].blocks[0], None)
        needed: set[str] = set()
        control: set[int] = set()
        visited: set[int] = set()

        def need_control(op: Op | None) -> None:
            while op is not None and id(op) not in control:
                control.add(id(op))
                for name in op.operands[: 3 if op.name == "scf.for" else 1]:
                    need(name)
                op = parents[id(op)]

        def need_op(op: Op) -> None:
            if id(op) in visited:
                return
            visited.add(id(op))
            for name, t in zip(op.operands, op.operand_types, strict=True):
                if _kind(t) not in ("host", "storage"):
                    need(name)
            need_control(parents[id(op)])

        def terminators(op: Op) -> list[Op]:
            return [
                region.blocks[0].operations[-1]
                for region in op.regions
                if region.blocks
            ]

        def need(name: str) -> None:
            if name in needed:
                return
            needed.add(name)
            definition = definitions.get(name)
            if definition is None:
                return
            if definition[0] == "induction":
                need_control(definition[1])
                return
            op, k = definition[1], definition[2]
            if definition[0] == "carried" or op.name == "scf.for":
                body = op.regions[0].blocks[0]
                need(body.arguments[k + 1][0])
                need(op.operands[3 + k])
                need(body.operations[-1].operands[k])
                need(op.results[k])
                need_control(op)
            elif op.name == "scf.if":
                for terminator in terminators(op):
                    need(terminator.operands[k])
                need_control(op)
            else:
                need_op(op)

        for op in roots:
            need_op(op)
        self.needed, self.control, self.roots = (
            needed,
            control,
            {id(op) for op in roots},
        )

    # -- functions ----------------------------------------------------------------
    def function(self, function: Op, py_name: str, decorate: bool) -> list[str]:
        self.lines = []
        self._liveness(function)
        self.literals: dict[str, str] = {}
        self.names: dict[str, str] = {}
        block = function.regions[0].blocks[0]
        params = []
        is_entry = function is self.t.entry
        for position, (name, t) in enumerate(block.arguments):
            kind = _kind(t)
            if kind == "storage":
                continue
            if kind not in ("ct", "list", "int"):
                raise UnsupportedProgram(
                    f"server function argument of type {t!r}"
                )
            if is_entry:
                label = (
                    f"zero{self.t.zero_args[position]}"
                    if position in self.t.zero_args
                    else f"arg{self.t.arg_index[position]}"
                )
                self.names[name] = label
            params.append(self.expr(name))
        self.loops: list[str] = []
        self.block(block, 1)
        body = self.lines
        lines = []
        if decorate:
            lines.append("@fc.compile")
        lines.append(
            f"def {py_name}(engine, {', '.join(params)}):"
            if params
            else f"def {py_name}(engine):"
        )
        if is_entry:
            lines.append(
                f'    """Server computation of HEIR function `{self.t.name}`."""'
            )
        lines.extend(body)
        return lines

    def emit(self, indent: int, text: str) -> None:
        self.lines.append("    " * indent + text)

    def ctx(self) -> str:
        if not self.loops:
            return "()"
        if len(self.loops) == 1:
            return f"({self.loops[0]},)"
        return "(" + ", ".join(self.loops) + ")"

    def block(self, block, indent: int) -> None:
        start = len(self.lines)
        for op in block.operations:
            self.op(op, indent)
        if len(self.lines) == start:
            self.emit(indent, "pass")

    def flat(self, t: Shaped, indices: list[str]) -> str:
        shape = _shape(t)
        terms = []
        stride = 1
        for extent, index in reversed(list(zip(shape, indices, strict=True))):
            if extent != 1:
                terms.append(index if stride == 1 else f"{index} * {stride}")
            stride *= extent
        return " + ".join(reversed(terms)) if terms else "0"

    def slice_args(self, op: Op, first: int) -> tuple[str, str, str]:
        segments = op.attribute("operandSegmentSizes").values
        start = sum(segments[:first])
        out = []
        for key, count in zip(
            ("static_offsets", "static_sizes", "static_strides"),
            segments[first:],
            strict=True,
        ):
            dynamic = iter(op.operands[start : start + count])
            start += count
            items = [
                self.expr(next(dynamic)) if s == DYNAMIC else str(int(s))
                for s in op.attribute(key).values
            ]
            out.append(
                "(" + ", ".join(items) + ("," if len(items) == 1 else "") + ")"
            )
        return out[0], out[1], out[2]

    def op(self, op: Op, indent: int) -> None:  # noqa: C901
        name = op.name
        t = self.t
        results = op.results
        live = any(r in self.needed for r in results)
        if name == "func.return":
            values = [self.expr(v) for v in op.operands if v in self.needed]
            if values:
                self.emit(indent, "return " + ", ".join(values))
            return
        if name in ("scf.for", "scf.if"):
            if id(op) in self.control or live:
                (self.op_for if name == "scf.for" else self.op_if)(op, indent)
            return
        if not live and id(op) not in self.roots:
            return
        target = ", ".join(self.expr(r) for r in results)
        if name == "arith.constant":
            value = op.attribute("value")
            if isinstance(value, bool):
                self.literals[results[0]] = repr(value)
            elif isinstance(value, Number) and isinstance(value.value, int):
                self.literals[results[0]] = repr(value.value)
            else:
                raise UnsupportedProgram(
                    f"constant {value!r} reaches the server computation"
                )
            return
        a = [self.expr(v) for v in op.operands]
        if name in _INT_OPS:
            self.emit(
                indent, f"{target} = " + _INT_OPS[name].format(a=a[0], b=a[1])
            )
        elif name in _INT_CASTS:
            self.literals[results[0]] = a[0]
        elif name == "arith.cmpi":
            self.emit(
                indent,
                f"{target} = {a[0]} {_CMP[int(op.attribute('predicate').value)]} {a[1]}",
            )
        elif name == "arith.select":
            self.emit(indent, f"{target} = {a[1]} if {a[0]} else {a[2]}")
        elif name in _CT_BINARY:
            self.emit(
                indent,
                f"{target} = _rt.{_CT_BINARY[name]}(engine, {a[0]}, {a[1]})",
            )
        elif name in ("ckks.negate", "lwe.rnegate"):
            self.emit(indent, f"{target} = engine.negate({a[0]})")
        elif name in ("ckks.mul", "lwe.rmul"):
            self.emit(
                indent, f"{target} = _rt.multiply(engine, {a[0]}, {a[1]})"
            )
        elif name == "ckks.relinearize":
            self.emit(indent, f"{target} = engine.relinearize({a[0]})")
        elif name == "ckks.rescale":
            self.emit(indent, f"{target} = engine.rescale({a[0]})")
        elif name == "ckks.level_reduce":
            self.emit(
                indent,
                f"{target} = engine.mod_switch({a[0]}, engine.parameters.chain[{t.level(op.result_types[0])}])",
            )
        elif name == "ckks.rotate":
            if len(a) > 1:
                step = a[1]
            else:
                step = repr(int(op.attribute("offset").value))
            step = str(-int(step)) if step.lstrip("-").isdigit() else f"-{step}"
            self.emit(
                indent, f"{target} = engine.rotate_by_step({a[0]}, {step})"
            )
        elif name in _CT_PLAIN:
            position = 0 if is_ciphertext(op.operand_types[0]) else 1
            ct, pt = a[position], a[1 - position]
            facts = {k: v for k, v in t.facts.get(id(op), {}).items()}
            if not facts:
                return
            ct_level = t.level(op.operand_types[position])
            scale = self.table(op, facts, self.ctx())
            self.emit(
                indent,
                f"{target} = _rt.{_CT_PLAIN[name]}(engine, {ct}, {pt}, {ct_level}, {scale})",
            )
        elif name == "ckks.bootstrap":
            facts = t.facts.get(id(op), {})
            if not facts:
                return
            if len({v[2:] for v in facts.values()}) != 1:
                raise UnsupportedProgram(
                    "ckks.bootstrap inputs vary in indent between executions"
                )
            _, _, rescales, switch = next(iter(facts.values()))
            index = self.table(
                op, {k: v[1] for k, v in facts.items()}, self.ctx()
            )
            value = a[0]
            for _ in range(rescales):
                self.emit(indent, f"{target} = engine.rescale({value})")
                value = target
            if switch:
                self.emit(
                    indent,
                    f"{target} = engine.mod_switch({value}, {t.plan.source_basis!r})",
                )
                value = target
            self.emit(
                indent,
                f"{target} = _rt.bootstrap(engine, {value}, PREPARED[{index}])",
            )
            final = t.plan.chain.level(t.plan.stages()[-1].output_basis)
            result_level = t.level(op.result_types[0])
            if result_level != final:
                self.emit(
                    indent,
                    f"{target} = engine.mod_switch({target}, engine.parameters.chain[{result_level}])",
                )
        elif name == "preprocessing.load":
            site = int(op.attribute("site_id").value)
            entries = {k[1:]: v for k, v in t.storage.items() if k[0] == site}
            key = "(" + ", ".join(a[1:]) + ("," if len(a) == 2 else "") + ")"
            if set(entries) == {()}:
                self.emit(indent, f"{target} = {self.message(entries[()])}")
            else:
                table = f"_SITE{site}"
                if table not in self.helpers:
                    items = ", ".join(
                        f"{k!r}: {self.message(v)}"
                        for k, v in sorted(entries.items())
                    )
                    self.helpers[table] = f"{table} = {{{items}}}"
                    self.globals.append(self.helpers[table])
                self.emit(indent, f"{target} = {table}[{key}]")
        elif name == "lwe.rlwe_encode":
            encodes = t.encodes.get(id(op), {})
            names = {k: self.message(v) for k, v in encodes.items()}
            distinct = set(names.values())
            if len(distinct) == 1:
                self.emit(indent, f"{target} = {distinct.pop()}")
            else:
                table = f"_T{self.tables}"
                self.tables += 1
                items = ", ".join(
                    f"{k!r}: {v}" for k, v in sorted(names.items())
                )
                self.globals.append(f"{table} = {{{items}}}")
                self.emit(indent, f"{target} = {table}[{self.ctx()}]")
        elif name == "func.call":
            callee = t.module.functions[op.attribute("callee").name]
            roles = interface(callee).get("roles", [])
            if "server.preprocessing" in roles:
                return
            if _is_client(roles):
                raise UnsupportedProgram(
                    f"the server computation uses the result of @{symbol_name(callee)}"
                )
            helper = "_" + symbol_name(callee)
            if helper not in self.helpers:
                self.helpers[helper] = ""
                self.pending.append(callee)
            args = [
                self.expr(v)
                for v, ty in zip(op.operands, op.operand_types, strict=True)
                if _kind(ty) != "storage"
            ]
            live_results = [self.expr(r) for r in results if r in self.needed]
            call = (
                f"{helper}(engine, {', '.join(args)})"
                if args
                else f"{helper}(engine)"
            )
            self.emit(
                indent,
                f"{', '.join(live_results)} = {call}" if live_results else call,
            )
        elif name == "tensor.empty":
            ty = op.result_types[0]
            self.emit(indent, f"{target} = [None] * {_size(ty)}")
        elif name == "tensor.extract":
            ty = op.operand_types[0]
            self.emit(indent, f"{target} = {a[0]}[{self.flat(ty, a[1:])}]")
        elif name == "tensor.insert":
            ty = op.operand_types[1]
            self.emit(
                indent,
                f"{target} = _rt.inserted({a[1]}, {self.flat(ty, a[2:])}, {a[0]})",
            )
        elif name == "tensor.from_elements":
            self.emit(indent, f"{target} = [{', '.join(a)}]")
        elif name == "tensor.splat":
            ty = op.result_types[0]
            self.emit(indent, f"{target} = [{a[0]}] * {_size(ty)}")
        elif name in (
            "tensor.collapse_shape",
            "tensor.expand_shape",
            "tensor.cast",
        ):
            self.literals[results[0]] = a[0]
        elif name == "tensor.extract_slice":
            offsets, sizes, strides = self.slice_args(op, 1)
            shape = _shape(op.operand_types[0])
            self.emit(
                indent,
                f"{target} = _rt.extract_slice({a[0]}, {shape!r}, {offsets}, {sizes}, {strides})",
            )
        elif name == "tensor.insert_slice":
            offsets, sizes, strides = self.slice_args(op, 2)
            shape = _shape(op.operand_types[1])
            self.emit(
                indent,
                f"{target} = _rt.insert_slice({a[0]}, {a[1]}, {shape!r}, {offsets}, {sizes}, {strides})",
            )
        else:
            raise UnsupportedProgram(
                f"{name} is not supported in the server computation"
            )

    def op_for(self, op: Op, indent: int) -> None:
        body = op.regions[0].blocks[0]
        lower, upper, step = (self.expr(v) for v in op.operands[:3])
        induction = self.expr(body.arguments[0][0])
        carried = [
            (arg, init, result)
            for (arg, _), init, result in zip(
                body.arguments[1:], op.operands[3:], op.results, strict=True
            )
            if arg in self.needed
        ]
        for arg, init, _ in carried:
            self.emit(indent, f"{self.expr(arg)} = {self.expr(init)}")
        bounds = (
            upper
            if lower == "0" and step == "1"
            else f"{lower}, {upper}"
            if step == "1"
            else f"{lower}, {upper}, {step}"
        )
        self.emit(indent, f"for {induction} in range({bounds}):")
        self.loops.append(induction)
        start = len(self.lines)
        for inner in body.operations[:-1]:
            self.op(inner, indent + 1)
        terminator = body.operations[-1]
        positions = {arg: k for k, (arg, _) in enumerate(body.arguments[1:])}
        updates = [
            (self.expr(arg), self.expr(terminator.operands[positions[arg]]))
            for arg, _, _ in carried
            if self.expr(arg) != self.expr(terminator.operands[positions[arg]])
        ]
        if updates:
            self.emit(
                indent + 1,
                ", ".join(u[0] for u in updates)
                + " = "
                + ", ".join(u[1] for u in updates),
            )
        if len(self.lines) == start:
            self.emit(indent + 1, "pass")
        self.loops.pop()
        for arg, _, result in carried:
            self.literals[result] = self.expr(arg)

    def op_if(self, op: Op, indent: int) -> None:
        condition = self.expr(op.operands[0])
        live = [k for k, r in enumerate(op.results) if r in self.needed]
        targets = [self.expr(op.results[k]) for k in live]
        for k, region in enumerate(op.regions):
            if not region.blocks:
                continue
            if k == 0:
                self.emit(indent, f"if {condition}:")
            else:
                self.emit(indent, "else:")
            block = region.blocks[0]
            start = len(self.lines)
            for inner in block.operations[:-1]:
                self.op(inner, indent + 1)
            terminator = block.operations[-1]
            if live:
                values = [self.expr(terminator.operands[k]) for k in live]
                self.emit(
                    indent + 1, ", ".join(targets) + " = " + ", ".join(values)
                )
            if len(self.lines) == start:
                self.emit(indent + 1, "pass")


# -- module text --------------------------------------------------------------------


def _source(t: _Translation) -> str:
    gen = _Codegen(t)
    functions: list[list[str]] = [
        gen.function(t.entry, t.name, t.compile_server)
    ]
    while gen.pending:
        callee = gen.pending.pop(0)
        functions.append(gen.function(callee, "_" + symbol_name(callee), False))
    encrypt = t.encrypt_tables()
    decrypt = t.decrypt_tables()

    out: list[str] = []
    out.append(
        f'"""FHElium translation of HEIR function `{t.name}`.\n\n'
        f"Generated by fhelium_heir from the CKKS output of HEIR {HEIR_NIGHTLY}. "
        f"`{t.name}(engine, ...)` evaluates the server computation"
        + (
            " and is compiled with `fhelium.compile`; `.reference` is the Eager function"
            if t.compile_server
            else ""
        )
        + ". `encrypt_arg<i>` and `decrypt_result<i>` apply HEIR's slot layouts"
        + (
            ", and `prepare_bootstrap` prepares the bootstrap refreshes"
            if t.bootstraps
            else ""
        )
        + '.\n"""\n'
    )
    out.append("import torch\n")
    out.append("import fhelium as fh")
    if t.bootstraps:
        out.append("import fhelium.bootstrap as bootstrap")
    if t.compile_server:
        out.append("import fhelium.compile as fc")
    out.append("from fhelium.eager import Engine")
    out.append("from fhelium_heir import _runtime as _rt\n")
    out.append(f"PARAMETERS = {t.parameters_source}")
    out.append(f"SLOTS = {t.slots}")
    if t.bootstraps:
        keywords = dict(t.plan_arguments or {})
        positional = (
            () if "preset" not in keywords else (keywords.pop("preset"),)
        )
        out.append(f"BOOTSTRAP_PLAN = {dict(t.plan_arguments or {})!r}")
        inputs = sorted(t.bootstraps.items(), key=lambda item: item[1])
        out.append(
            "BOOTSTRAP_INPUTS = ("
            + "".join(f"({d}, {s!r}), " for (d, s), _ in inputs)
            + ")  # (level, actual scale) of each prepared input"
        )
        out.append("PREPARED: dict = {}")
    out.append("")
    out.extend(gen.globals)
    out.append("\n")
    out.append(
        f"RELINEARIZATION_LEVELS = {tuple(sorted(t.relinearizations, reverse=True))!r}"
    )
    out.append(
        f"ROTATIONS = {tuple(sorted(t.rotations, key=lambda item: (-item[0], item[1])))!r}  # (chain position, step) of each rotation"
    )
    out.append("\n")
    out.append("def create_keys(engine, secret_key=None, *, device=None):")
    out.append(
        '    """Add the relinearization and rotation keys of the server computation to `engine.keys`, each on the chain basis that uses it."""'
    )
    out.append(
        "    secret_key = engine.secret_key if secret_key is None else secret_key"
    )
    out.append("    for level in RELINEARIZATION_LEVELS:")
    out.append(
        "        engine.keys.add(engine.create_relinearization_key(secret_key, source_basis=engine.parameters.chain[level], device=device))"
    )
    out.append("    for level, step in ROTATIONS:")
    out.append(
        "        engine.keys.add(engine.create_rotation_key(step, secret_key, source_basis=engine.parameters.chain[level], device=device))"
    )
    out.append("    return engine.keys\n\n")
    out.append("def engine(device=None, **options):")
    out.append(
        '    """Create an Engine for PARAMETERS; with `device`, also install a secret key and public key there."""'
    )
    out.append("    created = Engine(PARAMETERS, **options)")
    out.append("    if device is not None:")
    out.append(
        "        created.set_secret_key(created.create_secret_key(device=device))"
    )
    out.append(
        "        created.set_public_key(created.create_public_key(created.secret_key))"
    )
    out.append("    return created\n\n")
    if t.bootstraps:
        out.append("def bootstrap_plan(engine):")
        out.append(
            '    """The bootstrap plan of BOOTSTRAP_PLAN for `engine`."""'
        )
        args = "".join(f", {v!r}" for v in positional) + "".join(
            f", {k}={v!r}" for k, v in keywords.items()
        )
        out.append(f"    return bootstrap.plan(engine{args})\n\n")
        out.append(
            "def prepare_bootstrap(engine, *, keys=None, device=None, public_key=None):"
        )
        out.append(
            '    """Prepare one refresh per bootstrap input signature into PREPARED; call after the bootstrap keys exist."""'
        )
        out.append("    plan = bootstrap_plan(engine)")
        out.append(
            "    for index, (level, scale) in enumerate(BOOTSTRAP_INPUTS):"
        )
        out.append(
            "        zeros = torch.zeros(SLOTS, dtype=torch.float64, device=device)"
        )
        out.append(
            "        like = engine.encrypt_message(zeros, public_key, basis=engine.parameters.chain[level], scale=scale)"
        )
        out.append(
            "        PREPARED[index] = bootstrap.prepare(engine, plan, like, keys=keys)"
        )
        out.append("    return plan\n\n")
    for lines in functions:
        out.extend(lines)
        out.append("\n")
    block = t.entry.regions[0].blocks[0]
    for position, (_, ty) in enumerate(block.arguments):
        if _kind(ty) == "storage":
            continue
        level, _ = t.inputs[position]
        scale = t.input_scales[position]
        count = _size(ty) if isinstance(ty, Shaped) else 1
        if position in t.zero_args:
            k = t.zero_args[position]
            out.append(
                f"def encrypt_zero{k}(engine, public_key=None, device=None):"
            )
            out.append(
                f'    """Encrypt the zero ciphertext argument {k} of `{t.name}`."""'
            )
            out.append(
                "    zeros = torch.zeros(SLOTS, dtype=torch.float64, device=device)"
            )
            value = f"engine.encrypt_message(zeros, public_key, basis=engine.parameters.chain[{level}], scale={scale!r})"
            out.append(
                f"    return [{value} for _ in range({count})]\n\n"
                if isinstance(ty, Shaped)
                else f"    return {value}\n\n"
            )
            continue
        i = t.arg_index[position]
        rows = encrypt[i]
        out.append(
            f"_ARG{i} = torch.stack(["
            + ", ".join(
                _index_literal(r, "SLOTS")
                if r.size == t.slots
                else _tile(r, t.slots)
                for r in rows
            )
            + "])"
        )
        out.append("\n")
        out.append(f"def encrypt_arg{i}(engine, value, public_key=None):")
        out.append(
            f'    """Pack argument {i} of `{t.name}` into HEIR\'s slot layout and encrypt it."""'
        )
        out.append(f"    packed = _rt.pack(value, _ARG{i})")
        if isinstance(ty, Shaped):
            value = f"engine.encrypt_message(packed[k], public_key, basis=engine.parameters.chain[{level}], scale={scale!r})"
            out.append(f"    return [{value} for k in range({len(rows)})]\n\n")
        else:
            out.append(
                f"    return engine.encrypt_message(packed[0], public_key, basis=engine.parameters.chain[{level}], scale={scale!r})\n\n"
            )
    result_types = t.entry.properties["function_type"].results
    for i, (table, period) in sorted(decrypt.items()):
        ty = result_types[i]
        shape = tuple(table.shape)
        literal = _index_literal(table, str(table.size))
        out.append(
            f"_RESULT{i} = {literal}"
            + (f".reshape({shape!r})" if len(shape) != 1 else "")
        )
        out.append("\n")
        out.append(f"def decrypt_result{i}(engine, value, secret_key=None):")
        out.append(
            f'    """Decrypt result {i} of `{t.name}` and gather its elements from HEIR\'s slot layout."""'
        )
        values = "value" if isinstance(ty, Shaped) else "[value]"
        out.append(
            f"    return _rt.unpack(engine, {values}, _RESULT{i}, {period}, secret_key)\n\n"
        )
    return "\n".join(out).rstrip() + "\n"


def _tile(row: np.ndarray, slots: int) -> str:
    if slots % row.size:
        raise UnsupportedProgram(
            f"a packed ciphertext of {row.size} slots does not divide {slots} slots"
        )
    return _index_literal(np.tile(row, slots // row.size), "SLOTS")


def translate_text(
    text: str,
    parameters: Any = None,
    *,
    plan: Mapping[str, Any] | None = None,
    headroom_bits: float = 20.0,
    compile: bool = True,
) -> str:
    """Translate generic HEIR CKKS text into the source of an FHElium module."""

    translation = _Translation(text, parameters, plan, headroom_bits, compile)
    translation.evaluate()
    return _source(translation)


__all__ = ["translate_text"]

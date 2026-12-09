"""Identify a Python source and the static values it reads before capture.

:func:`source_identity` digests a function, bound method or callable object together with everything it reads: its code, defaults, closure cells, the globals and module attributes it loads, the attributes it reads from bound instances, the Engine configurations and installed keys it reaches and the layouts of the Tensors and CKKS values among them, with the environment of the process (:func:`environment_identity`). Tensor contents are excluded. The scan accepts a statically checked subset of Python: assignments to local names, ``for`` loops, ``if`` statements, expressions including starred unpacking, calls of pure builtins, ``math`` and ``torch`` functions, Engine methods, other functions in the subset and compiled callables, reads of the CKKS and Tensor metadata attributes, and attribute chains on the source's parameters. Any other construct raises :class:`CacheIneligible`.
"""

from __future__ import annotations

import __future__
import ast
import builtins
import hashlib
import inspect
import json
import marshal
import math
import platform
import re
import sys
import sysconfig
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import torch

from fhelium._version import __version__
from fhelium.scope import registered
from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    ConjugationKey,
    KeySwitchKey,
    Plaintext,
    PublicKey,
    RelinearizationKey,
    RotationKey,
    SecretKey,
)

from ._specialization import _scalar_key

_SCALARS = (type(None), bool, int, float, complex, str, bytes)
_LEAVES = (
    torch.Tensor,
    Ciphertext,
    Plaintext,
    CompressedPlaintext,
    SecretKey,
    PublicKey,
    KeySwitchKey,
    RotationKey,
    RelinearizationKey,
    ConjugationKey,
)
_SCHEMA = 1
# Paths are JSON arrays of [operation, argument] steps, never Python expressions.
_Path = list[list[object]]
_PURE_BUILTINS = {
    value: name
    for name in (
        "range",
        "len",
        "enumerate",
        "zip",
        "abs",
        "min",
        "max",
        "sum",
        "tuple",
        "list",
        "reversed",
    )
    if (value := vars(builtins)[name]) is not None
}
_MATH_FUNCTIONS = {
    value: name
    for name, value in vars(math).items()
    if isinstance(value, types.BuiltinFunctionType)
}
_METADATA = {
    "shape",
    "ndim",
    "dtype",
    "device",
    "requires_grad",
    "scale",
    "prime_ids",
    "digit_prime_ids",
    "polynomial_domain",
    "modulus_basis",
    "residue_representation",
    "ring_dimension",
    "compression_layout",
    "rotation_step",
    "batch_shape",
    "component_count",
    "unique_count",
    "parameters",
    "num_slots",
    "ring",
    "primes",
    "chain",
    "bases",
    "scales",
    "spare_prime_ids",
    "N",
    "logN",
}
_TENSOR_METHODS = {
    "size",
    "view",
    "reshape",
    "contiguous",
    "clone",
    "to",
    "select",
    "narrow",
    "neg",
    "remainder",
    "select_batch",
    "slice_batch",
    "slice_limbs",
}


# Class methods of value types called on the class, such as ``Ciphertext.stack_batch``.
_VALUE_CONSTRUCTORS = {"stack_batch"}


def _value_classes() -> tuple[type, ...]:
    from fhelium.values import CompressedPlaintext, Ciphertext, Plaintext

    return (Ciphertext, Plaintext, CompressedPlaintext)


class CacheIneligible(Exception):
    """Report a source whose reuse conditions are outside the supported subset."""


def _digest(payload: object) -> str:
    return hashlib.blake2b(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode(),
        digest_size=16,
    ).hexdigest()


# An indexed CUDA device written as a string, such as "cuda:1".
_INDEXED_DEVICE = re.compile(r"cuda:\d")


@lru_cache(maxsize=4096)
def _file_digest(path: str, size: int, mtime: int, ctime: int) -> str:
    return hashlib.blake2b(Path(path).read_bytes(), digest_size=16).hexdigest()


def _source_file(path: str) -> str:
    try:
        source = Path(path)
        stat = source.stat()
        return _file_digest(
            str(source), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        )
    except OSError as error:
        raise CacheIneligible(f"Source file unavailable: {path}") from error


def environment_identity() -> dict[str, object]:
    """Fingerprint current Python sources, reusing unchanged file digests."""
    package = Path(__file__).resolve().parents[1]
    native_manifest = (
        package
        / "native"
        / "torchops"
        / (f"_build_manifest.{sysconfig.get_config_var('SOABI')}.json")
    )
    source_files = [
        [str(path.relative_to(package)), _source_file(str(path))]
        for path in sorted(package.rglob("*.py"))
    ]
    return {
        "fhelium": str(__version__),
        "sources": _digest(source_files),
        "python": platform.python_version(),
        "python_tag": sys.implementation.cache_tag,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "native_manifest": (
            _source_file(str(native_manifest))
            if native_manifest.is_file()
            else None
        ),
        "platform": sys.platform,
        "schema": _SCHEMA,
        "default_dtype": str(torch.get_default_dtype()),
        "default_device": str(torch.get_default_device()),
        "grad": torch.is_grad_enabled(),
        "inference": torch.is_inference_mode_enabled(),
        "autocast_cpu": torch.is_autocast_enabled("cpu"),
        "autocast_cuda": torch.is_autocast_enabled("cuda"),
    }


def _step(path: _Path, operation: str, argument: object) -> _Path:
    return [*path, [operation, argument]]


_TORCH_NAMESPACES = (
    torch,
    torch.nn.functional,
    torch.special,
    torch.fft,
    torch.linalg,
)


def _primitive(value: object) -> str | None:
    # Identity comparisons avoid invoking arbitrary user __hash__/__eq__ methods.
    for function, name in _PURE_BUILTINS.items():
        if value is function:
            return "builtins." + name
    for function, name in _MATH_FUNCTIONS.items():
        if value is function:
            return "math." + name
    # Torch functions are named by their namespace; the Torch version is part of the environment identity.
    name = getattr(value, "__name__", None)
    if isinstance(name, str) and not name.startswith("_"):
        for namespace in _TORCH_NAMESPACES:
            if vars(namespace).get(name) is value:
                return f"{namespace.__name__}.{name}"
    return None


@lru_cache(maxsize=256)
def _python_source(path: str, size: int, mtime: int, ctime: int, flags: int):
    text = Path(path).read_bytes()
    tree = ast.parse(text, filename=path)
    code = compile(text, path, "exec", flags=flags, dont_inherit=True)
    codes = []

    def collect(current):
        codes.append(current)
        for constant in current.co_consts:
            if isinstance(constant, types.CodeType):
                collect(constant)

    collect(code)
    return tree, codes


def _function_definition(function):
    code = function.__code__
    flags = 0
    for name in __future__.all_feature_names:
        flags |= getattr(__future__, name).compiler_flag
    try:
        stat = Path(code.co_filename).stat()
        tree, candidates = _python_source(
            code.co_filename,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
            code.co_flags & flags,
        )
    except (OSError, SyntaxError, ValueError) as error:
        raise CacheIneligible(
            "Python function source is unavailable"
        ) from error
    if not any(candidate == code for candidate in candidates):
        raise CacheIneligible(
            "Current source does not describe the live Python code"
        )
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == code.co_name:
            first = min(
                [node.lineno, *(item.lineno for item in node.decorator_list)]
            )
            if first == code.co_firstlineno:
                return node
    raise CacheIneligible(
        "Only ordinary Python function definitions are cached"
    )


# Marks a function scanned without a bound instance.
_NO_RECEIVER = object()


class _Eligibility(ast.NodeVisitor):
    """Check a small expression/loop subset without evaluating user code."""

    _nodes = (
        ast.Return,
        ast.Assign,
        ast.Expr,
        ast.If,
        ast.For,
        ast.Pass,
        ast.Name,
        ast.Constant,
        ast.BinOp,
        ast.UnaryOp,
        ast.BoolOp,
        ast.Compare,
        ast.IfExp,
        ast.List,
        ast.Tuple,
        ast.Starred,
        ast.Dict,
        ast.Subscript,
        ast.Slice,
        ast.Call,
        ast.Attribute,
        ast.keyword,
        ast.operator,
        ast.unaryop,
        ast.boolop,
        ast.cmpop,
        ast.expr_context,
    )

    def __init__(
        self, function, path, scan, receiver=_NO_RECEIVER, arguments=None
    ):
        self.function, self.path, self.scan = function, path, scan
        self.receiver = None
        # Parameters of the scanned source; attribute chains on them read the
        # call arguments, whose values enter the call signature.
        self.arguments = frozenset(arguments or ())
        self.environment = {
            name: (value, _step(path, "global", name))
            for name, value in function.__globals__.items()
            if name not in function.__code__.co_varnames
        }
        self.environment.update(
            {
                name: (cell.cell_contents, _step(path, "closure", name))
                for name, cell in zip(
                    function.__code__.co_freevars, function.__closure__ or ()
                )
            }
        )
        if receiver is not _NO_RECEIVER:
            # The bound instance is read only through its attributes.
            self.receiver = function.__code__.co_varnames[0]
            self.environment[self.receiver] = (
                receiver,
                _step(path, "self", None),
            )
        self.locals = set(function.__code__.co_varnames)
        self.module_members: list[object] = []
        self.local_lists: set[str] = set()

    def check(self):
        definition = _function_definition(self.function)
        # Only lists constructed locally, never bound/aliased lists, may be appended to.
        writes: dict[str, list[ast.AST]] = {}
        for node in ast.walk(definition):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                writes.setdefault(node.id, []).append(node)
        if self.receiver in writes:
            raise CacheIneligible(
                "Assignments to the bound instance are not cached"
            )
        for node in ast.walk(definition):
            if isinstance(node, ast.Assign) and isinstance(
                node.value, ast.List
            ):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and len(writes[target.id]) == 1
                    ):
                        self.local_lists.add(target.id)
        for statement in definition.body:
            self.visit(statement)
        return self.module_members

    def generic_visit(self, node):
        if not isinstance(node, self._nodes):
            raise CacheIneligible(
                f"Unsupported Python cache syntax: {type(node).__name__}"
            )
        super().generic_visit(node)

    def _external(self, node):
        if isinstance(node, ast.Name):
            found = self.environment.get(node.id)
            if found is not None:
                return found
            if (
                node.id not in self.locals
                and node.id in self.function.__builtins__
            ):
                return self.function.__builtins__[node.id], _step(
                    self.path, "builtin", node.id
                )
        elif isinstance(node, ast.Attribute):
            parent = self._external(node.value)
            if parent is not None and type(parent[0]) is types.ModuleType:
                module, path = parent
                if module.__name__.split(".")[0] in {
                    "os",
                    "sys",
                    "time",
                    "random",
                    "numpy",
                    "secrets",
                }:
                    raise CacheIneligible(
                        f"External-state module: {module.__name__}"
                    )
                if node.attr.startswith("_") or node.attr not in vars(module):
                    raise CacheIneligible(
                        "Dynamic module attributes are not cached"
                    )
                return vars(module)[node.attr], _step(
                    path, "module_attr", node.attr
                )
            if parent is not None and _instance(parent[0]):
                owner, path = parent
                member, step = _instance_attribute(owner, node.attr)
                return member, _step(path, step, node.attr)
        return None

    def visit_Name(self, node):
        found = self._external(node)
        if isinstance(node.ctx, ast.Load) and found is not None:
            if isinstance(found[0], types.ModuleType):
                raise CacheIneligible(
                    "Modules must be used through static supported attributes"
                )
            if _instance(found[0]):
                raise CacheIneligible(
                    "Objects are read only through their attributes"
                )

    def visit_Constant(self, node):
        if type(node.value) is str and _INDEXED_DEVICE.match(node.value):
            self.scan.names_device = True

    def visit_Compare(self, node):
        operands = (node.left, *node.comparators)
        for left, operation, right in zip(operands, node.ops, operands[1:]):
            if isinstance(operation, (ast.Is, ast.IsNot)) and not any(
                isinstance(value, ast.Constant)
                and (value.value is None or type(value.value) is bool)
                for value in (left, right)
            ):
                raise CacheIneligible(
                    "Identity comparisons require a None or boolean singleton"
                )
        self.generic_visit(node)

    def visit_Assign(self, node):
        def target(value):
            if isinstance(value, ast.Name):
                return
            if isinstance(value, (ast.Tuple, ast.List)):
                for item in value.elts:
                    target(item)
                return
            raise CacheIneligible("Assignments to bound state are not cached")

        for value in node.targets:
            target(value)
        self.visit(node.value)

    def visit_For(self, node):
        if any(
            not isinstance(part, (ast.Name, ast.Tuple, ast.Store))
            for part in ast.walk(node.target)
        ):
            raise CacheIneligible("Unsupported loop target")
        self.visit(node.target)
        self.visit(node.iter)
        for statement in (*node.body, *node.orelse):
            self.visit(statement)

    def visit_Attribute(self, node):
        if not isinstance(node.ctx, ast.Load):
            raise CacheIneligible("Assignments to bound state are not cached")
        base = node.value
        while isinstance(base, ast.Attribute):
            base = base.value
        if isinstance(base, ast.Name) and base.id in self.arguments:
            return
        external = self._external(node)
        if external is not None:
            value, path = external
            if type(value) is types.ModuleType:
                raise CacheIneligible("Bare module attributes are not cached")
            self.module_members.append(self.scan.value(value, path))
            return
        if node.attr not in _METADATA:
            raise CacheIneligible(
                f"Unsupported captured attribute: {node.attr}"
            )
        self.visit(node.value)

    def visit_Call(self, node):
        # A device index written as an integer: torch.device("cuda", 1),
        # tensor.to(1) or device=1.
        if any(
            isinstance(argument, ast.Constant) and type(argument.value) is int
            for argument in (
                *node.args,
                *(k.value for k in node.keywords if k.arg == "device"),
            )
        ) and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "to")
            or any(k.arg == "device" for k in node.keywords)
            or (
                self._external(node.func) is not None
                and cast(Any, self._external(node.func))[0] is torch.device
            )
        ):
            self.scan.names_device = True
        external = self._external(node.func)
        if external is not None:
            value, path = external
            if (
                _primitive(value) is None
                and not _python_function(value)
                and _compiled_source(value) is None
            ):
                raise CacheIneligible("Unsupported external callable")
            self.module_members.append(self.scan.value(value, path))
        elif isinstance(node.func, ast.Attribute):
            from fhelium.eager import Engine

            receiver = self._external(node.func.value)
            if receiver is not None and type(receiver[0]) is Engine:
                if node.func.attr not in _engine_methods():
                    raise CacheIneligible(
                        f"Unsupported Engine operation: {node.func.attr}"
                    )
                self.visit(node.func.value)
            elif (
                node.func.attr == "append"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in self.local_lists
            ):
                pass
            elif node.func.attr in _TENSOR_METHODS:
                self.visit(node.func.value)
            elif (
                receiver is not None
                and node.func.attr in _VALUE_CONSTRUCTORS
                and receiver[0] in _value_classes()
            ):
                # The class belongs to fhelium, whose sources the environment
                # identity covers; its name identifies the call.
                self.module_members.append(
                    ["class", cast(type, receiver[0]).__qualname__]
                )
            else:
                raise CacheIneligible(
                    f"Unsupported method call: {node.func.attr}"
                )
        else:
            raise CacheIneligible("Dynamic call targets are not cached")
        for argument in node.args:
            self.visit(argument)
        for keyword in node.keywords:
            if keyword.arg is None:
                raise CacheIneligible(
                    "Dynamic keyword arguments are not cached"
                )
            self.visit(keyword.value)


@dataclass
class _Scan:
    seen: dict[object, int] = field(default_factory=dict)
    active: set[object] = field(default_factory=set)
    storages: dict[int, int] = field(default_factory=dict)
    reads_rank: bool = False
    names_device: bool = False

    def value(self, value: object, path: _Path) -> object:
        if (type(value) is str and _INDEXED_DEVICE.match(value)) or (
            type(value) is torch.device and value.index is not None
        ):
            self.names_device = True
        if type(value) in _SCALARS:
            scalar = value.hex() if type(value) is bytes else _scalar_key(value)
            return [type(value).__name__, scalar]
        primitive = _primitive(value)
        if primitive is not None:
            return ["primitive", primitive]
        if type(value) in (torch.dtype, torch.device):
            return [type(value).__name__, str(value)]
        if type(value) is types.ModuleType:
            # Every module use is checked separately by the syntax visitor.
            return ["module", value.__name__]
        # Bound methods are created on each attribute read; they are
        # identified by their function and instance.
        identity = (
            (id(value.__func__), id(value.__self__))
            if type(value) is types.MethodType
            else id(value)
        )
        if identity in self.active:
            raise CacheIneligible("Reference cycles are not cached")
        if identity in self.seen:
            return ["alias", self.seen[identity]]
        reference = self.seen.setdefault(identity, len(self.seen))
        self.active.add(identity)
        try:
            return ["object", reference, self._value(value, path)]
        finally:
            self.active.remove(identity)

    def _value(self, value, path):
        if type(value) in _LEAVES:
            layout = _leaf_layout(value)
            if type(value) is torch.Tensor:
                storage = value.untyped_storage()._cdata
                return [
                    "Tensor",
                    layout,
                    self.storages.setdefault(storage, len(self.storages)),
                ]
            return [
                type(value).__name__,
                layout,
                [
                    [
                        name,
                        self.value(tensor, _step(path, "field", name)),
                    ]
                    for name, tensor in _leaf_tensors(value).items()
                ],
            ]
        if type(value) in (tuple, list):
            return [
                type(value).__name__,
                [
                    self.value(v, _step(path, "index", i))
                    for i, v in enumerate(value)
                ],
            ]
        if type(value) is dict:
            if any(type(key) not in _SCALARS for key in value):
                raise CacheIneligible("Only scalar dictionary keys are cached")
            return [
                "dict",
                [
                    [
                        self.value(k, _step(path, "dict_key", i)),
                        self.value(v, _step(path, "dict_value", i)),
                    ]
                    for i, (k, v) in enumerate(value.items())
                ],
            ]
        from fhelium.eager import Engine
        from fhelium.config import CkksParameters

        if type(value) is Engine:
            # Evaluation keys that the function reaches through the Engine
            # are located by the material guard, which compares their layouts.
            return ["engine", engine_identity(value)]
        if type(value) is CkksParameters:
            return ["parameters", value.dumps()]
        distributed = _distributed_function(value)
        if distributed is not None:
            return distributed(self)
        if _python_function(value):
            return self.function(value, path)
        source = _compiled_source(value)
        if source is not None:
            # Capture inlines the source function of a nested compiled
            # function under the outer options, so its identity is that of
            # the source function.
            return self.function(source, _step(path, "compiled_source", None))
        raise CacheIneligible(
            f"{type(value).__name__} has no supported cache identity"
        )

    def function(
        self, function: types.FunctionType | types.MethodType, path: _Path
    ) -> object:
        # A bound method is its function with the instance attributes it
        # reads; the path steps below read through the method to its function.
        receiver = _NO_RECEIVER
        if type(function) is types.MethodType:
            receiver, function = function.__self__, function.__func__
        code = function.__code__
        members = _Eligibility(
            function,
            path,
            self,
            receiver,
            _parameters(code, receiver is not _NO_RECEIVER)
            if path == _ROOT
            else None,
        ).check()
        globals_ = function.__globals__
        entry = {
            "code": hashlib.blake2b(
                marshal.dumps(code), digest_size=16
            ).hexdigest(),
            "source": _source_file(code.co_filename),
            "defaults": [
                self.value(v, _step(path, "default", i))
                for i, v in enumerate(function.__defaults__ or ())
            ],
            "kwdefaults": [
                [k, self.value(v, _step(path, "kwdefault", k))]
                for k, v in (function.__kwdefaults__ or {}).items()
            ],
            "closure": [
                [
                    name,
                    self.value(
                        cell.cell_contents, _step(path, "closure", name)
                    ),
                ]
                for name, cell in zip(
                    code.co_freevars, function.__closure__ or ()
                )
            ],
            "globals": [
                [
                    name,
                    self.value(
                        globals_.get(name, function.__builtins__.get(name)),
                        _step(
                            path,
                            "global" if name in globals_ else "builtin",
                            name,
                        ),
                    ),
                ]
                for name in sorted(_global_reads(code))
            ],
            "members": members,
            "bound": receiver is not _NO_RECEIVER,
        }
        # A scope registered for the code names its captured operations.
        scope = registered(code)
        if scope is not None:
            entry["scope"] = scope
        return ["function", entry]


_ROOT: _Path = [["root", "fn"]]


def _parameters(code: types.CodeType, bound: bool) -> tuple[str, ...]:
    count = (
        code.co_argcount
        + code.co_kwonlyargcount
        + bool(code.co_flags & inspect.CO_VARARGS)
        + bool(code.co_flags & inspect.CO_VARKEYWORDS)
    )
    return code.co_varnames[bound:count]


def _distributed_function(value: object) -> Any:
    """Return the identity of a process-group query or captured collective function.

    Rank and group size enter the identity by their current values; the collectives that capture records are identified by name, and their sources are part of the environment identity. A process group is identified by its c10d registry name and global ranks, and a stored specialization binds the live group registered under that name.
    """
    import torch.distributed as torch_distributed

    from fhelium.distributed import all_reduce_ciphertext, reduce_ciphertext

    if (
        value is torch_distributed.get_rank
        or value is torch_distributed.get_world_size
    ):
        name = cast(Any, value).__name__

        def observed(scan: _Scan) -> object:
            if name == "get_rank":
                scan.reads_rank = True
            current = (
                cast(Any, value)()
                if torch_distributed.is_initialized()
                else None
            )
            return ["distributed", name, current]

        return observed
    if value is all_reduce_ciphertext or value is reduce_ciphertext:
        return lambda scan: ["collective", cast(Any, value).__name__]
    if isinstance(value, torch_distributed.ProcessGroup):
        return lambda scan: [
            "process-group",
            value.group_name,
            torch_distributed.get_process_group_ranks(value),
        ]
    return None


def _python_function(value: object) -> bool:
    return type(value) is types.FunctionType or (
        type(value) is types.MethodType
        and type(value.__func__) is types.FunctionType
    )


def _compiled_source(
    value: object,
) -> types.FunctionType | types.MethodType | None:
    """Return the source function or bound method of a compiled callable."""
    from ._callable import CompiledCallable

    if type(value) is CompiledCallable and _python_function(value._source):
        return cast(Any, value._source)
    return None


def _callable_root(function: Any) -> Any:
    """Identify a callable object as its class ``__call__`` bound to the object."""
    if _python_function(function):
        return function
    method = inspect.getattr_static(type(function), "__call__", None)
    if type(method) is types.FunctionType and _instance(function):
        return types.MethodType(method, function)
    return function


def _instance(value: object) -> bool:
    """Whether ``value`` is a user object whose attributes are read statically."""
    from fhelium.config import CkksParameters
    from fhelium.eager import Engine

    from ._callable import CompiledCallable

    kind = type(value)
    return (
        kind.__module__ != "builtins"
        and kind not in _LEAVES
        and kind not in (Engine, CkksParameters, CompiledCallable)
        and not isinstance(value, (types.ModuleType, torch.Tensor))
        and not _python_function(value)
        and isinstance(getattr(value, "__dict__", None), dict)
        and kind.__getattribute__ is object.__getattribute__
        and inspect.getattr_static(kind, "__getattr__", None) is None
    )


def _instance_attribute(owner: object, name: str) -> tuple[object, str]:
    """Read ``owner.name`` from the instance dictionary or bind a class function."""
    from ._callable import CompiledCallable

    member = inspect.getattr_static(type(owner), name, _NO_RECEIVER)
    if type(member) is CompiledCallable:
        # A compiled method is inlined as its source method.
        member = _compiled_source(member)
    elif hasattr(type(member), "__set__"):
        raise CacheIneligible(f"Data descriptors are not cached: {name}")
    elif name in vars(owner):
        return vars(owner)[name], "attr"
    if type(member) is types.FunctionType:
        return types.MethodType(member, owner), "method"
    raise CacheIneligible(f"Unsupported instance attribute: {name}")


def _global_reads(code: types.CodeType) -> set[str]:
    import dis

    names = {
        instruction.argval
        for instruction in dis.get_instructions(code)
        if instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME"}
    }
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= _global_reads(constant)
    return names


def _tensor_layout(tensor: torch.Tensor) -> list[object]:
    if (
        type(tensor) is not torch.Tensor
        or tensor.layout != torch.strided
        or tensor.is_quantized
    ):
        raise CacheIneligible("Only ordinary strided Tensors are cached")
    return [
        list(tensor.shape),
        list(tensor.stride()),
        str(tensor.dtype),
        str(tensor.device),
        tensor.requires_grad,
        tensor.storage_offset(),
        tensor.is_conj(),
        tensor.is_neg(),
    ]


def _leaf_layout(value: object) -> object:
    if type(value) not in _LEAVES:
        raise CacheIneligible("Custom material classes are not cached")
    if type(value) is torch.Tensor:
        return _tensor_layout(value)
    fields = (
        _KEY_FIELDS
        if isinstance(value, (SecretKey, PublicKey, KeySwitchKey))
        else _VALUE_FIELDS
    )
    layout: dict[str, object] = {
        name: getattr(value, name, None) for name in fields
    }
    layout["tensors"] = {
        name: _tensor_layout(tensor)
        for name, tensor in _leaf_tensors(value).items()
    }
    # Normalize tuples and enumerations identically before and after JSON persistence.
    return json.loads(json.dumps(layout, default=str))


_VALUE_FIELDS = (
    "prime_ids",
    "scale",
    "polynomial_domain",
    "residue_representation",
    "modulus_basis",
    "representation",
    "component_count",
    "batch_shape",
    "compression_layout",
    "unique_count",
)
_KEY_FIELDS = (
    "prime_ids",
    "digit_prime_ids",
    "polynomial_domain",
    "modulus_basis",
    "residue_representation",
    "rotation_step",
)


@lru_cache(maxsize=1)
def _engine_methods() -> frozenset[str]:
    from fhelium.eager import Engine

    return frozenset(
        name
        for name, member in vars(Engine).items()
        if not name.startswith("_") and callable(member)
    )


def engine_identity(engine: Any) -> dict[str, object]:
    if any(name in vars(engine) for name in _engine_methods()):
        raise CacheIneligible("Engine operation overrides are not cached")
    return {
        "parameters": engine.parameters.dumps(),
        "dtype": str(engine.dtype),
        "ntt_backend": engine._ntt_backend,
        "automatic_keys": engine.allow_automatic_key_generation,
        "automatic_replication": engine.allow_automatic_key_replication,
    }


@dataclass(frozen=True)
class SourceIdentity:
    """The digest of a source and the static values it reads."""

    key: str
    reads_rank: bool = False
    """The source reads the process rank, so its captured module may differ between ranks."""
    names_device: bool = False
    """The source names an indexed CUDA device (``"cuda:1"``, ``torch.device("cuda", 1)``, ``tensor.to(1)``, ``device=1``), so its key keeps absolute devices."""


def source_identity(
    function: Any,
    *,
    material_names: Mapping[str, object] | None,
    device: torch.device | None = None,
) -> SourceIdentity:
    """The identity of ``function`` and the static values it reads.

    With CUDA execution device ``device``, a source that names no indexed CUDA device digests the devices of the Tensors it reads relative to ``device`` (:func:`fhelium.compile.mlir._cache.relative`), so calls on another device of a process that holds the same values on that device share the identity.
    """
    function = _callable_root(function)
    if not _python_function(function):
        raise CacheIneligible(
            "Only ordinary Python functions, bound methods and callable objects are cached"
        )
    if material_names is not None and type(material_names) is not dict:
        raise CacheIneligible("Material names require an ordinary dictionary")
    scan = _Scan()
    root = scan.value(function, _ROOT)
    names = scan.value(material_names or {}, [["root", "names"]])
    payload: object = [environment_identity(), root, names]
    if device is not None and not scan.names_device:
        from .mlir._cache import relative

        payload = relative(
            json.dumps(payload, sort_keys=True, allow_nan=False), device
        )
    return SourceIdentity(_digest(payload), scan.reads_rank, scan.names_device)


def argument_reads(
    function: Any,
) -> dict[str, frozenset[tuple[str, ...]]] | None:
    """The attribute paths that ``function`` reads from each of its parameters, or None when its definition is unavailable.

    A path lists the attribute names of a chain such as ``layer.norm.scale``, read as ``("norm", "scale")``. A chain ends at the first operation other than an attribute read, so ``layer.weights[0]`` reads ``("weights",)``. Any other occurrence of a parameter's name in the function, including nested functions, lambdas and comprehensions, records the empty path, a read of the whole argument: passing it to a function, placing it in a container, subscripting it, assigning to its name or to one of its attributes, or binding the name again in a nested scope. The scan reads only the function's syntax and applies per parameter, so it covers functions outside the subset that :func:`source_identity` accepts.
    """
    function = _callable_root(function)
    if not _python_function(function):
        return None
    bound = type(function) is types.MethodType
    if bound:
        function = function.__func__
    try:
        definition = _function_definition(function)
    except CacheIneligible:
        return None
    reads: dict[str, set[tuple[str, ...]]] = {
        name: set() for name in _parameters(function.__code__, bound)
    }
    parents: dict[ast.AST, ast.AST] = {}
    for statement in definition.body:
        for node in ast.walk(statement):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
    for statement in definition.body:
        for node in ast.walk(statement):
            if isinstance(node, ast.arg) and node.arg in reads:
                reads[node.arg].add(())
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                for name in node.names:
                    if name in reads:
                        reads[name].add(())
            elif isinstance(node, ast.Name) and node.id in reads:
                chain: list[str] = []
                top: ast.AST = node
                while True:
                    parent = parents.get(top)
                    if (
                        not isinstance(parent, ast.Attribute)
                        or parent.value is not top
                    ):
                        break
                    chain.append(parent.attr)
                    top = parent
                load = isinstance(getattr(top, "ctx", None), ast.Load)
                reads[node.id].add(tuple(chain) if load else ())
    return {name: frozenset(paths) for name, paths in reads.items()}


def runtime_cacheable(arguments: Mapping[str, object]) -> bool:
    """Accept flat built-in scalars and ordinary Tensor/value arguments."""
    for value in arguments.values():
        if type(value) in _SCALARS:
            continue
        if type(value) not in _LEAVES:
            return False
        try:
            _leaf_layout(value)
        except CacheIneligible:
            return False
    return True


def _leaf_tensors(leaf: object) -> dict[str, torch.Tensor]:
    if type(leaf) not in _LEAVES:
        raise CacheIneligible("Unsupported material class")
    if type(leaf) is torch.Tensor:
        return {"": leaf}
    if type(leaf) is Plaintext:
        return {
            name: tensor
            for name in ("data", "message")
            if (tensor := getattr(leaf, name)) is not None
        }
    if type(leaf) is CompressedPlaintext:
        return {
            name: tensor
            for name in ("data", "implicit_data")
            if (tensor := getattr(leaf, name)) is not None
        }
    return {
        name: tensor
        for name in ("data", "seed")
        if (tensor := getattr(leaf, name, None)) is not None
    }

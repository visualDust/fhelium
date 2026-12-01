"""Compile Python functions over Eager CKKS values per call signature."""

from __future__ import annotations

import dataclasses
import enum
import inspect
import logging
import os
import threading
import time
import types
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from functools import update_wrapper
from typing import Any, Generic, Literal, ParamSpec, TypeVar, cast, overload

import torch

from fhelium import knobs
from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    EvaluationKeyRequirements,
    KeySwitchKey,
    Plaintext,
)

from ._context import execution_context
from ._errors import CaptureError
from ._source import (
    CacheIneligible,
    _callable_root,
    argument_reads,
    source_identity,
)
from ._specialization import (
    CallSignature,
    SpecializationMiss,
    _scalar_key,
    describe_call,
    prepare_match,
)
from ._streams import PreparedStreams
from ._timing import ExecutionTiming
from .mlir import _cache
from .mlir._capture import TracedValue
from .mlir._compile import (
    Lowered,
    Options,
    Specialization,
    lower,
    ready_categories,
    specialize,
)
from .mlir._pipeline import Pipeline

_P = ParamSpec("_P")
_R = TypeVar("_R")

_CONTAINERS = (tuple, list, dict)
# Argument values that are leaves even when their class is a dataclass.
_MATERIALS = (
    Ciphertext,
    Plaintext,
    CompressedPlaintext,
    KeySwitchKey,
    torch.Tensor,
    Engine,
    TracedValue,
)
# Field values that a specialization records as constants.
_CONSTANTS = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    enum.Enum,
    torch.dtype,
    torch.device,
)
# Registered argument classes: class to (flatten, unflatten).
_REGISTERED: dict[type, tuple[Callable, Callable]] = {}
# Field names of dataclass and registered argument classes, None for others.
_FIELDS: dict[type, tuple[str, ...] | None] = {}


def register_argument_type(
    cls: type,
    flatten: Callable[[Any], Mapping[str, object]],
    unflatten: Callable[[dict[str, object]], Any],
) -> None:
    """Let compiled functions take arguments of class ``cls`` and decompose them into named fields.

    ``flatten`` returns the fields of an instance by name, and ``unflatten`` builds an instance from fields for capture. Fields are treated as the fields of a dataclass argument (:class:`CompiledCallable`): CKKS values, keys and Tensors are leaves; tuples, lists, dictionaries, dataclasses and registered classes are decomposed; other values are constants. The field names are the attribute names under which the function reads them, and ``unflatten`` receives only the fields the function reads, or all of them when the function's reads are not known. Registration also replaces the default decomposition of a dataclass.
    """
    _REGISTERED[cls] = (flatten, unflatten)
    _FIELDS.pop(cls, None)


def _fields(kind: type) -> tuple[str, ...] | None:
    try:
        return _FIELDS[kind]
    except KeyError:
        pass
    names = None
    if kind in _REGISTERED:
        names = ()
    elif dataclasses.is_dataclass(kind) and not issubclass(kind, _MATERIALS):
        names = tuple(field.name for field in dataclasses.fields(kind))
    _FIELDS[kind] = names
    return names


class _Fields:
    """Marks the structure of a dataclass or registered argument object."""


class _Constant:
    """A constant field value in an argument structure, compared by type and value with floats by their bits."""

    __slots__ = ("value", "key")

    def __init__(self, value: object) -> None:
        self.value = value
        self.key = (type(value), _scalar_key(value))

    def __eq__(self, other: object) -> bool:
        return type(other) is _Constant and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __repr__(self) -> str:
        return repr(self.key)


def _flatten(
    value: object,
    leaves: list[object],
    reads: frozenset[tuple[str, ...]] | None = None,
) -> object:
    """The structure of ``value`` with its leaves appended to ``leaves``; a leaf is its index.

    A nonempty tuple or list whose items are all Plaintexts or all CompressedPlaintexts is one leaf, so that matching a call reads it as one sequence (:func:`~._specialization.describe_argument`). A dataclass or registered object is decomposed into its fields; ``reads`` are the attribute paths the function reads from it (:func:`~._source.argument_reads`), and None reads every field.
    """
    kind = type(value)
    if kind is tuple or kind is list:
        if _plaintext_sequence(cast(Sequence, value)):
            leaves.append(value)
            return len(leaves) - 1
        return (
            kind,
            tuple(_flatten(item, leaves) for item in cast(Sequence, value)),
        )
    if kind is dict:
        mapping = cast(dict, value)
        return (
            dict,
            tuple(mapping),
            tuple(_flatten(item, leaves) for item in mapping.values()),
        )
    names = _fields(kind)
    if names is not None:
        return _flatten_fields(value, names, leaves, reads)
    leaves.append(value)
    return len(leaves) - 1


def _flatten_fields(
    value: object,
    names: tuple[str, ...],
    leaves: list[object],
    reads: frozenset[tuple[str, ...]] | None,
) -> object:
    """The structure of an object's fields.

    Only the fields that ``reads`` reach are recorded, so values of other fields neither enter the call signature nor reach the function. A read of the whole object or of an attribute that is not a field, such as a property, records every field.
    """
    kind = type(value)
    registered = _REGISTERED.get(kind)
    fields = (
        dict(registered[0](value))
        if registered is not None
        else {name: getattr(value, name) for name in names}
    )
    if reads is not None and any(
        not path or path[0] not in fields for path in reads
    ):
        reads = None
    recorded: list[str] = []
    items: list[object] = []
    for name, item in fields.items():
        inner = None
        if reads is not None:
            inner = frozenset(path[1:] for path in reads if path[0] == name)
            if not inner:
                continue
        recorded.append(name)
        if isinstance(item, _CONSTANTS) and not isinstance(item, _MATERIALS):
            items.append(_Constant(item))
        elif (
            type(item) in _CONTAINERS
            or isinstance(item, _MATERIALS)
            or _fields(type(item)) is not None
        ):
            items.append(_flatten(item, leaves, inner))
        else:
            raise TypeError(
                f"Field {name!r} of compiled argument {kind.__name__} has "
                f"unsupported type {type(item).__name__}; fields are CKKS "
                "values, keys, Tensors, Python scalars, enumerations, "
                "dtypes, devices and tuples, lists, dictionaries, "
                "dataclasses and registered classes of them"
            )
    return (_Fields, kind, tuple(recorded), tuple(items))


def _plaintext_sequence(value: Sequence[object]) -> bool:
    if not value:
        return False
    kinds = set(map(type, value))
    return len(kinds) == 1 and kinds <= {Plaintext, CompressedPlaintext}


def _unflatten(structure: object, leaves: Sequence[object]) -> object:
    if type(structure) is int:
        return leaves[structure]
    kind, *parts = cast(tuple, structure)
    if kind is dict:
        keys, items = parts
        return {key: _unflatten(item, leaves) for key, item in zip(keys, items)}
    if kind is _Fields:
        cls, names, items = parts
        fields = {
            name: item.value
            if type(item) is _Constant
            else _unflatten(item, leaves)
            for name, item in zip(names, items)
        }
        registered = _REGISTERED.get(cls)
        if registered is not None:
            return registered[1](fields)
        # Set the recorded fields without running __init__ or
        # __post_init__; frozen dataclasses are set through object.
        instance = object.__new__(cls)
        for name, item in fields.items():
            object.__setattr__(instance, name, item)
        return instance
    return kind(_unflatten(item, leaves) for item in parts[0])


def _binding(signature: inspect.Signature) -> tuple[Callable, Callable]:
    """Functions that bind a call to the parameter values in order, and call a function with such values."""
    namespace: dict[str, object] = {}
    fields: list[str] = []
    calls: list[str] = []
    parameters = tuple(signature.parameters.values())
    starred = False
    for index, parameter in enumerate(parameters):
        name, kind = parameter.name, parameter.kind
        if kind is inspect.Parameter.VAR_POSITIONAL:
            fields.append("*" + name)
            calls.append("*" + name)
            starred = True
            continue
        if kind is inspect.Parameter.VAR_KEYWORD:
            fields.append("**" + name)
            calls.append("**" + name)
            continue
        if kind is inspect.Parameter.KEYWORD_ONLY and not starred:
            fields.append("*")
            starred = True
        field = name
        if parameter.default is not inspect.Parameter.empty:
            namespace[f"default{index}"] = parameter.default
            field += f"=default{index}"
        fields.append(field)
        calls.append(
            f"{name}={name}" if kind is inspect.Parameter.KEYWORD_ONLY else name
        )
        if kind is inspect.Parameter.POSITIONAL_ONLY and (
            index + 1 == len(parameters)
            or parameters[index + 1].kind
            is not inspect.Parameter.POSITIONAL_ONLY
        ):
            fields.append("/")
    names = ", ".join(parameter.name for parameter in parameters)
    values = "(" + names + ("," if len(parameters) == 1 else "") + ")"
    source = (
        f"def bind({', '.join(fields)}):\n    return {values}\n"
        f"def invoke(function, values):\n    {names}{',' if len(parameters) == 1 else ''} = values\n"
        f"    return function({', '.join(calls)})\n"
        if parameters
        else "def bind():\n    return ()\n"
        "def invoke(function, values):\n    return function()\n"
    )
    exec(compile(source, "<fhelium-argument-binding>", "exec"), namespace)
    return cast(Callable, namespace["bind"]), cast(
        Callable, namespace["invoke"]
    )


def _engines(root: object, leaves: Sequence[object]) -> list[Engine]:
    """The Engines among ``leaves``, bound to Ciphertext ``leaves``, and reachable from ``root`` through bound instances, closures, defaults, the globals the code reads, containers and object attributes."""
    found: dict[int, Engine] = {}
    for leaf in leaves:
        engine = (
            leaf
            if type(leaf) is Engine
            else leaf._engine
            if isinstance(leaf, Ciphertext)
            else None
        )
        if engine is not None:
            found.setdefault(id(engine), engine)
    seen: set[int] = set()
    pending: deque[tuple[object, int]] = deque([(_callable_root(root), 0)])
    while pending and len(seen) < 5000:
        value, depth = pending.popleft()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, Engine):
            found.setdefault(id(value), value)
            continue
        if depth == 6 or isinstance(
            value,
            (torch.Tensor, types.ModuleType, type, str, bytes, int, float),
        ):
            continue
        children: list[object] = []
        if isinstance(value, types.MethodType):
            children = [value.__self__, value.__func__]
        elif isinstance(value, types.FunctionType):
            code = value.__code__
            for cell in value.__closure__ or ():
                try:
                    children.append(cell.cell_contents)
                except ValueError:
                    pass
            children.extend(value.__defaults__ or ())
            names = set(code.co_names)
            for constant in code.co_consts:
                if isinstance(constant, types.CodeType):
                    names.update(constant.co_names)
            children.extend(
                value.__globals__[name]
                for name in names
                if name in value.__globals__
            )
        elif isinstance(value, (tuple, list)):
            children = list(value)
        elif isinstance(value, dict):
            children = list(value.values())
        elif isinstance(getattr(value, "__dict__", None), dict):
            children = list(vars(value).values())
        pending.extend((child, depth + 1) for child in children)
    return list(found.values())


def _cache_option(
    cache: bool | str | os.PathLike[str],
) -> _cache.DiskCache | None:
    if cache is False:
        return None
    if cache is True:
        root = knobs.cache_dir
        return None if root is None else _cache.DiskCache(root / "mlir")
    return _cache.DiskCache(cache)


_CACHE_LAYERS = {"source": "source", "trace": "trace", "compiled": "miss"}


def _compile_log() -> logging.Logger | None:
    """The ``fhelium.compile`` logger when :data:`fhelium.knobs.log` names ``compile``."""
    return knobs.logger("compile")


_GRAPH_STATS = (
    "segments",
    "captures",
    "replays",
    "staged_copies",
    "detached_outputs",
    "variants",
    "private_pool_bytes",
    "live_out_copies",
)
_SEGMENT_STATS = (
    "nodes",
    "capture_seconds",
    "instantiate_seconds",
    "direct_seconds",
    "replay_seconds",
    "variants",
    "choice",
    "decision_direct_seconds",
    "decision_replay_seconds",
)
_CHOICES = ("measuring", "graph", "direct")


class CompiledCallable(Generic[_P, _R]):
    """A Python function over Eager CKKS values, compiled per call signature.

    A call flattens tuples, lists and dictionaries of its arguments and describes the leaves (:class:`~fhelium.compile.CallSignature`): the type, value state and payload layout of each CKKS value, key and Tensor, the value of each Python scalar, the argument structure and the Torch execution modes. Ciphertext leaves are the arguments of the compiled function; Plaintexts, keys and Tensors it reads, from the arguments or from the function's closure, globals, defaults and bound objects, are its materials; Python scalars are constants. A call matching a resident specialization runs its planned schedule. Before the run, its :class:`~fhelium.compile.mlir.MaterialGuard` locates the materials again: a replaced material of the bound layout is rebound, rerunning the preparation function when it reads the material, and a material of another layout prepares a new specialization. The preparation function also reruns when a Tensor it reads was modified in place, as Tensor version counters report. A call without a matching specialization prepares one when ``on_miss="compile"`` and raises :class:`~fhelium.compile.SpecializationMiss` when ``on_miss="error"``.

    A dataclass argument, or an argument of a class registered with :func:`register_argument_type`, is decomposed into its fields: CKKS value, key and Tensor fields are leaves, tuples, lists, dictionaries and nested dataclasses are decomposed in turn, and other fields are constants that enter the signature by value. Only the fields that the source reads by attribute chains on the parameter, such as ``layer.weight`` or ``layer.norm.scale``, are recorded (:func:`~._source.argument_reads`), so fields it does not read, such as a layer index or name, do not distinguish specializations. Any other occurrence of the parameter or of a field anywhere in the source, including nested functions and comprehensions, such as passing it to a function, subscripting it, iterating over it or reading a property, records every field below it; this applies per parameter. When the source's definition is unavailable, every field of every argument is recorded. Capture rebuilds the object from the recorded fields without calling ``__init__`` or ``__post_init__``, setting fields of frozen dataclasses through ``object.__setattr__``; unrecorded fields are left unset. Dataclasses inside tuples, lists and dictionaries record every field.

    A specialization refers to the materials it reads from the call arguments weakly, so releasing them in the caller frees their memory and the memory of the prepared materials derived from them; the next call binds the materials it passes and reruns preparation before execution. Materials read from the function's closure, defaults, globals and bound objects, keys selected from the Engine and materials that capture does not locate stay held by the specialization until they are rebound or :meth:`clear` releases it.

    Called while another compiled function is captured, which the traced arguments show, the callable is a separate compilation unit: the call selects or prepares the specialization of the arguments' signature with the same signatures, guard and caches as a direct call, and the caller's program records one call of its linked function. Call sites of one signature share that specialization, whichever compiled function they belong to. The caller passes the Ciphertext arguments and the materials that vary between call sites, namely the plaintexts, keys and Tensors among the arguments and the prepared materials derived from them, and the specialization reads its other materials as bound when it was prepared. The caller holds the varying materials of its arguments weakly and owns the prepared materials it derives from them, as for its own preparation. The result states are those of the specialization; the caller's placement, fusion and hoisting do not cross the call. With ``inline=True`` the callable runs its source function instead, so its operations become part of the caller's program. A call whose non-Ciphertext arguments the caller computes during capture, such as an encoded plaintext or a Tensor result, or whose Ciphertext arguments have no assigned depth or scale, is also inlined. As a method decorator it compiles the bound method of each instance separately.
    """

    def __init__(
        self,
        source: Callable[_P, _R],
        *,
        engine: Engine | None = None,
        backend: Any = None,
        pipeline: Pipeline | Callable[[CallSignature], Pipeline] | None = None,
        lowering: Pipeline | Callable[[CallSignature], Pipeline] | None = None,
        on_miss: Literal["compile", "error"] = "compile",
        material_names: Mapping[str, object] | None = None,
        cache: bool | str | os.PathLike[str] = True,
        graph: Literal["auto"] | bool = "auto",
        inline: bool = False,
    ) -> None:
        """Record the source function and the options of its specializations.

        Args:
            source: Python function, bound method or callable object whose calls apply Engine operations to Ciphertext arguments.
            engine: The Engine whose operations are compiled. ``None`` selects the one Engine among the arguments and reachable from the source's bound instance, closure, defaults and globals.
            backend: :class:`~fhelium.backend.OperationBackend` whose implementation registry links the compiled operations. ``None`` selects the registry of the Engine's Backend.
            pipeline: The CKKS pass pipeline that precedes preparation outlining, or a function from the :class:`~fhelium.compile.CallSignature` to that pipeline. ``None`` selects :func:`~fhelium.compile.mlir.default_pipeline`.
            lowering: The pass pipeline that lowers the entry and its callees to RNS/NTT operations after preparation outlining, or a function from the :class:`~fhelium.compile.CallSignature` to that pipeline. ``None`` selects :func:`~fhelium.compile.default_lowering` of the call signature.
            on_miss: ``"compile"`` prepares a missing specialization on a call; ``"error"`` requires one prepared by :meth:`prepare`.
            material_names: Material symbols for objects the function reads, by symbol. Exported artifacts declare the materials under these symbols.
            cache: Persist specializations across processes. ``True`` uses the ``mlir`` directory under :data:`fhelium.knobs.cache_dir` (``FHELIUM_CACHE_DIR``, ``~/.cache/fhelium`` when unset), and no persistence when that setting disables the cache, a path selects a directory and ``False`` disables persistence. Entries are found by the source and the call signature before capture when the source lies within the statically checked subset (:mod:`fhelium.compile._source`), and otherwise by the captured module; material Tensors stay in the process.
            graph: Run CUDA specializations through CUDA Graphs of their schedules' capture-safe segments. With ``"auto"`` each segment keeps its graph only when its replays are faster than its direct execution; ``True`` keeps every graph and ``False`` runs directly.
            inline: Inline the source into an enclosing compiled function that calls it during capture. ``False`` compiles such calls as calls of this callable's own specializations, which every caller shares; ``True`` lets the caller's passes optimize across the call at the cost of compiling the source again within each caller.
        """
        if on_miss not in ("compile", "error"):
            raise ValueError("on_miss must be 'compile' or 'error'")
        if graph != "auto" and type(graph) is not bool:
            raise ValueError("graph must be 'auto', True, or False")
        if not callable(source):
            raise TypeError("compile source must be a Python callable")
        self._options: dict[str, Any] = dict(
            engine=engine,
            backend=backend,
            pipeline=pipeline,
            lowering=lowering,
            on_miss=on_miss,
            material_names=material_names,
            cache=cache,
            graph=graph,
            inline=inline,
        )
        self._source = source
        self.inline = inline
        self.reference: Callable[_P, _R] = source
        self.engine = engine
        self.backend = backend
        self.pipeline = pipeline
        self.lowering = lowering
        self.on_miss: Literal["compile", "error"] = on_miss
        self.graph: Literal["auto"] | bool = graph
        self._material_names = (
            None if material_names is None else dict(material_names)
        )
        self._names = {
            id(value): name for name, value in (material_names or {}).items()
        }
        self._cache = _cache_option(cache)
        self._name: str | None = None
        update_wrapper(self, cast(Any, source), updated=())
        self.__signature__ = inspect.signature(source)
        self._bind, self._invoke = _binding(self.__signature__)
        # Attribute paths the source reads from each parameter, scanned on
        # the first call with a dataclass or registered argument.
        self._reads: tuple[frozenset[tuple[str, ...]] | None, ...] | None = None
        self._specializations: dict[CallSignature, Specialization] = {}
        self._matches: dict[
            CallSignature, Callable[[tuple[object, ...]], bool]
        ] = {}
        self._streams: dict[CallSignature, PreparedStreams] = {}
        # Lowered programs of required_keys, consumed by the next compilation.
        self._lowered: dict[CallSignature, Lowered] = {}
        self._last: tuple[CallSignature, Specialization] | None = None
        self._lock = threading.RLock()
        self._timing = ExecutionTiming()
        self._resident_hits = 0
        self._cache_status: dict[str, object] = {}

    # Methods ---------------------------------------------------------------

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    @overload
    def __get__(
        self, instance: None, owner: type | None = None
    ) -> CompiledCallable[_P, _R]: ...

    @overload
    def __get__(
        self, instance: object, owner: type | None = None
    ) -> CompiledCallable[..., _R]: ...

    def __get__(
        self, instance: object | None, owner: type | None = None
    ) -> CompiledCallable[..., _R]:
        """Return the callable compiled for ``instance``'s bound method, or this callable on class access.

        Each instance keeps its own compiled callable, and therefore its own specializations, in its ``__dict__``. A copied instance whose ``__dict__`` holds the callable of another instance receives a new one.
        """
        if instance is None or type(self._source) is not types.FunctionType:
            return self
        try:
            stored = vars(instance)
        except TypeError:
            raise TypeError(
                "Compiled methods keep per-instance specializations in the instance __dict__"
            ) from None
        attribute = f"__fhelium_compiled_{self._name or f'{id(self):x}'}"
        bound = stored.get(attribute)
        if (
            type(bound) is not CompiledCallable
            or getattr(bound._source, "__self__", None) is not instance
        ):
            bound = CompiledCallable(
                types.MethodType(self._source, instance), **self._options
            )
            stored[attribute] = bound
        return bound

    def __set__(self, instance: object, value: object) -> None:
        raise AttributeError(
            "Compiled methods cannot be reassigned per instance"
        )

    # Calls -----------------------------------------------------------------

    def _leaves(
        self, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[tuple[object, ...], object]:
        values = self._bind(*args, **kwargs)
        if not any(
            type(value) in _CONTAINERS or _fields(type(value)) is not None
            for value in values
        ):
            return values, None
        leaves: list[object] = []
        reads = self._reads
        if reads is None:
            found = argument_reads(self._source)
            reads = self._reads = tuple(
                None if found is None else found.get(name, frozenset())
                for name in self.__signature__.parameters
            )
        structure = (
            tuple,
            tuple(
                _flatten(value, leaves, read)
                for value, read in zip(values, reads)
            ),
        )
        return tuple(leaves), structure

    def _call_source(self, structure: object) -> Callable[..., object]:
        """The source function of the argument leaves of one structure."""
        invoke, source = self._invoke, self._source
        if structure is None:
            return lambda *leaves: invoke(source, leaves)
        return lambda *leaves: invoke(source, _unflatten(structure, leaves))

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        """Run the matching specialization, preparing it on a miss when ``on_miss="compile"``.

        With :data:`fhelium.knobs.compile_disable` the call runs the source function, so its operations execute in Eager mode.
        """
        if knobs.compile_disable:
            return self._source(*args, **kwargs)
        leaves, structure = self._leaves(args, kwargs)
        traced = next(
            (leaf for leaf in leaves if type(leaf) is TracedValue), None
        )
        if traced is not None:
            # Called while an enclosing compiled function is captured.
            if not self.inline:
                result = traced._trace.call(self, leaves, structure)
                if result is not NotImplemented:
                    return cast(_R, result)
            return self._source(*args, **kwargs)
        with self._lock:
            key = (execution_context(), structure)
            found = self._find(leaves, key)
            if found is None:
                if self.on_miss == "error":
                    raise SpecializationMiss(
                        "No prepared specialization matches this invocation; "
                        "call prepare with these input conditions first"
                    )
                return cast(_R, self._specialize(leaves, structure, key)[1])
            return cast(_R, self._run(*found, leaves))

    def _find(
        self, leaves: tuple[object, ...], key: tuple[object, ...]
    ) -> tuple[CallSignature, Specialization] | None:
        """The resident specialization of a call with its guarded materials bound, or None."""
        candidates = ((self._last,) if self._last is not None else ()) + tuple(
            self._specializations.items()
        )
        for signature, specialization in candidates:
            if signature.context != key or not self._matches[signature](leaves):
                continue
            changed = specialization.guard.check(leaves)
            if changed is None:
                # A located material changed layout.
                self._drop(signature)
                return None
            before = (specialization.rebinds, specialization.refreshes)
            specialization.update(self._engine(leaves), changed)
            if (specialization.rebinds, specialization.refreshes) != before:
                self._record_streams(signature, specialization, leaves)
            self._last = (signature, specialization)
            self._resident_hits += 1
            return signature, specialization
        return None

    def _nested(
        self, leaves: tuple[object, ...], structure: object
    ) -> Specialization:
        """The specialization that a call from an enclosing compiled function with arguments of the signature of ``leaves`` runs, prepared without running it on a miss when ``on_miss="compile"``.

        The Ciphertext leaves are samples of the traced arguments' states and layouts. The materials of a resident specialization stay bound as they are.
        """
        with self._lock:
            key = (execution_context(), structure)
            signature = self._signature(leaves, key)
            found = self._specializations.get(signature)
            if found is not None:
                return found
            if self.on_miss == "error":
                raise SpecializationMiss(
                    "No prepared specialization matches this call from a "
                    "compiled function; call prepare with these input "
                    "conditions first"
                )
            return self._specialize(leaves, structure, key, execute=False)[0]

    def _drop(self, signature: CallSignature) -> None:
        self._specializations.pop(signature, None)
        self._matches.pop(signature, None)
        self._streams.pop(signature, None)
        if self._last is not None and self._last[0] == signature:
            self._last = None

    def _record_streams(
        self,
        signature: CallSignature,
        specialization: Specialization,
        leaves: Sequence[object],
    ) -> None:
        # Arguments other than the Ciphertexts at the schedule positions are
        # bound materials.
        self._streams[signature] = PreparedStreams.record(
            [leaves[i] for i in specialization.positions],
            specialization.materials.values(),
        )

    def _run(
        self,
        signature: CallSignature,
        specialization: Specialization,
        leaves: tuple[object, ...],
    ) -> object:
        self._streams[signature].use()
        payloads = tuple(
            cast(Ciphertext, leaves[i]).data for i in specialization.positions
        )
        token = self._timing.start(payloads)
        result = specialization.run(leaves)
        self._timing.finish(token, steady=specialization.calls > 2)
        return result

    # Specialization ----------------------------------------------------------

    def _engine(self, leaves: Sequence[object]) -> Engine:
        if self.engine is None:
            engines = _engines(self._source, leaves)
            if len(engines) != 1:
                raise CaptureError(
                    f"compile found {len(engines)} Engines reachable from the "
                    "source and its arguments; select one with engine="
                )
            self.engine = engines[0]
        return self.engine

    def _signature(
        self, leaves: tuple[object, ...], key: tuple[object, ...]
    ) -> CallSignature:
        signature = describe_call(
            {str(i): leaf for i, leaf in enumerate(leaves)}
        )
        return CallSignature(signature.arguments, key)

    def _specialize(
        self,
        leaves: tuple[object, ...],
        structure: object,
        key: tuple[object, ...],
        *,
        execute: bool = True,
    ) -> tuple[Specialization, object]:
        if not any(isinstance(leaf, Ciphertext) for leaf in leaves):
            raise CaptureError(
                "compiled functions take at least one Ciphertext argument"
            )
        engine = self._engine(leaves)
        signature = self._signature(leaves, key)
        options = self._compile_options(signature, self._cache)
        source = None
        started = time.perf_counter()
        if self._cache is not None:
            source = self._source_key(
                options,
                signature,
                next(
                    leaf.data.device
                    for leaf in leaves
                    if isinstance(leaf, Ciphertext)
                ),
            )
        identity_seconds = time.perf_counter() - started
        specialization, outputs = specialize(
            self._call_source(structure),
            engine,
            leaves,
            options,
            source=source,
            execute=execute,
            lowered=self._lowered.pop(signature, None),
        )
        specialization.timings["identity"] = identity_seconds
        log = _compile_log()
        if log is not None:
            self._log(log, specialization)
        self._specializations[signature] = specialization
        self._matches[signature] = prepare_match(
            signature, tuple(type(leaf) for leaf in leaves)
        )
        self._record_streams(signature, specialization, leaves)
        self._last = (signature, specialization)
        return specialization, outputs

    def _log(self, log: logging.Logger, specialization: Specialization) -> None:
        layer = _CACHE_LAYERS[specialization.path]
        if layer == "miss":
            reason = (
                "disabled"
                if self._cache is None
                else self._cache_status.get("ineligible")
            )
            if reason:
                layer = f"miss, {reason}"
        categories = ready_categories(specialization.timings)
        log.info(
            "%s ready %.3f s (cache %s): compile %.3f s, data %.3f s, environment %.3f s, compute %.3f s, guard %.3f s",
            getattr(self, "__qualname__", repr(self._source)),
            categories["ready"],
            layer,
            categories["compile"],
            categories["data"],
            categories["environment"],
            categories["compute"],
            categories["guard"],
        )

    def _compile_options(
        self, signature: CallSignature, cache: _cache.DiskCache | None
    ) -> Options:
        pipeline, lowering = self.pipeline, self.lowering
        if pipeline is not None and not isinstance(pipeline, Pipeline):
            pipeline = pipeline(signature)
        if lowering is not None and not isinstance(lowering, Pipeline):
            lowering = lowering(signature)
        return Options(
            pipeline=pipeline,
            lowering=lowering,
            graph=self.graph,
            registry=None if self.backend is None else self.backend.registry,
            names=self._names,
            root=_callable_root(self._source),
            cache=cache,
        )

    def required_keys(
        self, *args: _P.args, **kwargs: _P.kwargs
    ) -> EvaluationKeyRequirements:
        """The evaluation keys that a call with these arguments uses and the depths at which it uses them.

        The source is captured for the arguments' signature and the call's pass pipeline and lowering run as compilation runs them, without executing anything; the requirements are read from the key switches of the lowered program, including those of callee functions such as bootstrapping (:func:`fhelium.compile.mlir.required_keys`), so a custom pipeline changes them accordingly. Compiled callables that the source calls are captured inline for this purpose, so their keys are included without preparing their specializations. Each key the program selects from :attr:`fhelium.eager.Engine.keys` and does not find there is declared without data at the depth of the selecting operation, with the layout that :meth:`fhelium.eager.Engine.create_keys` generates for that depth. When the source calls no compiled callable, the lowered program is retained, and the next compilation of this signature reuses it when its program after placement is unchanged, which holds when the installed keys have the layouts that ``create_keys(requirements)`` generates. Ciphertexts of the right state and layout suffice as arguments; their contents are not read.
        """
        leaves, structure = self._leaves(args, kwargs)
        with self._lock:
            signature = self._signature(
                leaves, (execution_context(), structure)
            )
            lowered = lower(
                self._call_source(structure),
                self._engine(leaves),
                leaves,
                self._compile_options(signature, None),
                nested=False,
            )
            # A program with inlined compiled callables differs from the
            # one that compilation captures with their calls.
            if not lowered.captured.units:
                self._lowered[signature] = lowered
        return lowered.requirements

    def _compile(
        self, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[Specialization, tuple[object, ...], object]:
        """Compile a call without the caches or its execution and return the specialization and the argument leaves and structure."""
        leaves, structure = self._leaves(args, kwargs)
        key = (execution_context(), structure)
        signature = self._signature(leaves, key)
        specialization, _ = specialize(
            self._call_source(structure),
            self._engine(leaves),
            leaves,
            self._compile_options(signature, None),
            execute=False,
        )
        return specialization, leaves, structure

    def _source_key(
        self, options: Options, signature: CallSignature, device: torch.device
    ) -> str | None:
        """The source key of a call whose Ciphertext payloads lie on ``device``, or None when the source is not identified."""
        if options.registry is not None:
            from fhelium.backend._artifact import registry_identity

            registry = registry_identity(options.registry)
            if registry is None:
                self._cache_status = {
                    "ineligible": "custom implementation registry"
                }
                options.cache = None
                return None
            options.extra["registry"] = registry
        for stage, pipeline in (
            ("pipeline", options.pipeline),
            ("lowering", options.lowering),
        ):
            if pipeline is None:
                continue
            passes: list[object] = []
            for entry in pipeline.passes:
                if isinstance(entry, str):
                    passes.append(entry)
                    continue
                try:
                    passes.append(
                        source_identity(entry, material_names=None).key
                    )
                except CacheIneligible as error:
                    self._cache_status = {"ineligible": f"Python pass: {error}"}
                    options.cache = None
                    return None
            options.extra[stage] = passes
        try:
            identity = source_identity(
                self._source,
                material_names=self._material_names,
                device=device,
            )
        except CacheIneligible as error:
            self._cache_status = {"ineligible": str(error)}
            return None
        if identity.reads_rank:
            self._cache_status = {
                "ineligible": "the source reads the process rank"
            }
            return None
        self._cache_status = {}
        # A source that names a device index keeps absolute devices, since
        # the index may coincide with the execution device.
        relative = not identity.names_device
        modes, *rest = signature.context
        # The current CUDA device, relative when it is the execution device.
        current = cast(tuple[object, ...], modes)[-1]
        if relative and device.type == "cuda" and current == device.index:
            modes = (*cast(tuple[object, ...], modes)[:-1], "<execution>")
        call = [
            repr((modes, *rest)),
            [
                [argument.kind, repr(argument.properties)]
                for argument in signature.arguments
            ],
        ]
        return _cache.source_key(
            identity.key, call, options.key, device, relative=relative
        )

    def prepare(self, *args: _P.args, **kwargs: _P.kwargs) -> Specialization:
        """Prepare the specialization of a call without running it and return it; a resident match is returned directly.

        This populates the resident specializations under either ``on_miss`` policy. The arguments fix the call signature and the materials; keys may be declared without data (:meth:`fhelium.eager.Engine.declare_key`), and later calls bind keys of their layouts.
        """
        leaves, structure = self._leaves(args, kwargs)
        with self._lock:
            key = (execution_context(), structure)
            found = self._find(leaves, key)
            if found is not None:
                return found[1]
            return self._specialize(leaves, structure, key, execute=False)[0]

    def refresh_materials(
        self, *args: _P.args, **kwargs: _P.kwargs
    ) -> Specialization:
        """Rerun the preparation function of a call's specialization, for changes that Tensor version counters do not report."""
        specialization = self.prepare(*args, **kwargs)
        leaves, _ = self._leaves(args, kwargs)
        with self._lock:
            specialization.update(self._engine(leaves), force=True)
        return specialization

    @property
    def specializations(self) -> tuple[Specialization, ...]:
        """The resident specializations in preparation order."""
        return tuple(self._specializations.values())

    def clear(self) -> None:
        """Release the resident specializations with their Graphs and statistics.

        Call this after changing Python constants that the function reads, so the next call captures their new values. Persistent cache entries remain.
        """
        with self._lock:
            self._specializations.clear()
            self._lowered.clear()
            self._matches.clear()
            self._streams.clear()
            self._last = None
            self._resident_hits = 0
            self._timing.clear()

    # Statistics --------------------------------------------------------------

    def stats(self) -> dict[str, object]:
        """Snapshot preparation, cache, execution and Graph observations.

        ``specializations`` holds one record per resident specialization: its signature, how it was obtained (``path``: ``"compiled"``, ``"trace"`` or ``"source"``), the host seconds of its preparation stages (``timings``) and their ready-time ``categories`` (:func:`~fhelium.compile.mlir._compile.ready_categories`), its execution, rebinding and preparation-rerun counts and its located and unlocated materials. ``graphs`` holds the Graph state of each: ``"disabled"``, ``"fallback"`` with a reason, ``"warming"`` before its first capture and ``"captured"`` after, with the Runner's capture counts (``capture_stats``) and one record per Graph segment with its node count, capture costs and execution ``choice`` (``"graph"``, ``"direct"`` or ``"measuring"``). ``cache`` reports why the source is not identified before capture. With the ``compile`` component of :data:`fhelium.knobs.log` (``FHELIUM_LOG=compile``), each prepared specialization also logs its ready seconds, cache layer and categories on the ``fhelium.compile`` logger; the first call then synchronizes the device's current stream, so ``compute`` includes the device execution. Execution timing uses host completion on CPU and nonblocking CUDA event queries on the call's current stream; steady timing excludes each specialization's first two calls.
        """
        with self._lock:
            records = []
            graphs = []
            for signature, specialization in self._specializations.items():
                records.append(
                    {
                        "signature": signature,
                        "path": specialization.path,
                        "timings": dict(specialization.timings),
                        "categories": ready_categories(specialization.timings),
                        "executions": specialization.calls,
                        "rebinds": specialization.rebinds,
                        "preparations": specialization.refreshes,
                        "materials": len(specialization.materials),
                        "located": specialization.guard.located,
                        "unlocated": list(specialization.guard.unlocated),
                    }
                )
                graphs.append(self._graph_record(signature, specialization))
            timings = self._timing.stats()
            return {
                "specializations": records,
                "resident_cache_hits": self._resident_hits,
                "graphs": tuple(graphs),
                "prepare_seconds": sum(
                    sum(v for k, v in record["timings"].items() if "." not in k)
                    for record in records
                ),
                "graph_capture_seconds": sum(
                    float(segment["capture_seconds"])
                    + float(segment["instantiate_seconds"])
                    for record in graphs
                    for segment in record["segments"]
                ),
                "executions": sum(record["executions"] for record in records),
                "execute_seconds": timings["compiled"]["completed_seconds"],
                "timing": timings,
                "cache": dict(self._cache_status),
            }

    def _graph_record(
        self, signature: CallSignature, specialization: Specialization
    ) -> dict[str, object]:
        function = specialization.function
        record: dict[str, object] = {
            "signature": signature,
            "state": "disabled",
            "replays": 0,
            "fallback_reason": None,
            "capture_stats": None,
            "segments": [],
        }
        if not self.graph:
            return record
        if not getattr(function, "graphs", False):
            record["state"] = "fallback"
            record["fallback_reason"] = (
                "Prepared execution on a non-CUDA device"
            )
            return record
        runner = getattr(function, "_runner", None)
        if runner is None:
            record["state"] = "warming"
            return record
        counts: dict[str, int] = dict(
            zip(_GRAPH_STATS, runner.graph_stats(), strict=True)
        )
        counts["arena_bytes"] = runner.arena_bytes()
        counts["output_bytes"] = runner.output_bytes()
        segments = []
        for row in runner.segment_stats():
            segment: dict[str, object] = dict(
                zip(_SEGMENT_STATS, row, strict=True)
            )
            segment["choice"] = _CHOICES[int(row[6])]
            segments.append(segment)
        record.update(
            state="captured" if counts["captures"] else "warming",
            replays=counts["replays"],
            capture_stats=counts,
            segments=segments,
        )
        return record


__all__ = ["CompiledCallable"]

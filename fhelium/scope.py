"""Hierarchical names for regions of a program.

``with fh.scope("layer1"): ...`` names the operations of the enclosed code; ``@fh.scope("layer1")`` or ``@fh.scope`` (named after the function) names the operations of every call of a function in the same way. Scopes nest into ``/``-separated paths. While a compiled function is captured, the path relative to the function's entry becomes the MLIR location of every captured operation, which lowering carries to the operations derived from it, so the path does not depend on where the compiled function is called. Otherwise entering a scope checks one module-level flag and does nothing else. Decorating a function registers its code object and returns the function unchanged; only while a capture is active does :mod:`sys.monitoring` report the start and end of the registered code objects' calls, which enter and leave their scopes.
"""

from __future__ import annotations

import contextlib
import inspect
import sys
import threading
from collections.abc import Callable, Generator
from contextvars import ContextVar
from types import CodeType
from typing import Any, TypeVar, overload

_F = TypeVar("_F", bound=Callable[..., Any])

# Number of active captures; scopes do nothing while it is zero.
_users = 0
_path: ContextVar[tuple[str, ...]] = ContextVar("fhelium_scope", default=())
# The MLIR context of the capture running on this thread, if any.
_capture: ContextVar[Any] = ContextVar("fhelium_scope_capture", default=None)

# Scope names of decorated functions by code object.
_codes: dict[CodeType, str] = {}
# Scopes entered by the active calls of decorated functions, by frame.
_frames = threading.local()
_monitoring = sys.monitoring
_EVENTS = (
    _monitoring.events.PY_START
    | _monitoring.events.PY_RESUME
    | _monitoring.events.PY_RETURN
    | _monitoring.events.PY_YIELD
)
_tool: int | None = None


def _entered() -> dict[int, list[scope]]:
    found = getattr(_frames, "scopes", None)
    if found is None:
        found = _frames.scopes = {}
    return found


def _enter(code: CodeType, offset: int, *_: object) -> None:
    # Exceptions thrown into a generator are reported for every code object.
    if code not in _codes:
        return
    frame = sys._getframe(1)
    opened = scope(_codes[code])
    opened.__enter__()
    _entered().setdefault(id(frame), []).append(opened)


def _leave(
    code: CodeType,
    offset: int,
    *_: object,
    exception: BaseException | None = None,
    frame_id: int | None = None,
) -> None:
    # Exceptions leaving a function are reported for every code object.
    if code not in _codes:
        return
    frame_id = id(sys._getframe(1)) if frame_id is None else frame_id
    stack = _entered().get(frame_id)
    if stack:
        stack.pop().__exit__(
            type(exception) if exception is not None else None,
            exception,
            exception.__traceback__ if exception is not None else None,
        )
        if not stack:
            del _entered()[frame_id]


def _unwind(code: CodeType, offset: int, exception: BaseException) -> None:
    _leave(code, offset, exception=exception, frame_id=id(sys._getframe(1)))


def _watch(code: CodeType) -> None:
    global _tool
    if _tool is None:
        # Tool ids 0, 1, 2 and 5 are reserved for debuggers, coverage, profilers and optimizers.
        free = [i for i in (3, 4) if _monitoring.get_tool(i) is None]
        if not free:
            raise RuntimeError(
                "fhelium.scope needs sys.monitoring tool id 3 or 4; both are in use"
            )
        _tool = free[0]
        _monitoring.use_tool_id(_tool, "fhelium.scope")
        for event, callback in (
            (_monitoring.events.PY_START, _enter),
            (_monitoring.events.PY_RESUME, _enter),
            (_monitoring.events.PY_THROW, _enter),
            (_monitoring.events.PY_RETURN, _leave),
            (_monitoring.events.PY_YIELD, _leave),
            (_monitoring.events.PY_UNWIND, _unwind),
        ):
            _monitoring.register_callback(_tool, event, callback)
        _monitoring.set_events(
            _tool, _monitoring.events.PY_THROW | _monitoring.events.PY_UNWIND
        )
    _monitoring.set_local_events(_tool, code, _EVENTS)


def _activate() -> None:
    global _users
    _users += 1
    if _users == 1:
        for code in _codes:
            _watch(code)


def _deactivate() -> None:
    global _users, _tool
    _users -= 1
    if _users or _tool is None:
        return
    for code in _codes:
        _monitoring.set_local_events(_tool, code, 0)
    _monitoring.set_events(_tool, 0)
    _monitoring.free_tool_id(_tool)
    _tool = None
    _entered().clear()


class scope:
    """Name the operations of the enclosed code ``name`` within the enclosing scopes.

    As a decorator, ``scope(name)`` names every call of a function, and ``scope`` applied to a function directly uses the function's ``__name__``; the decorator registers the code object of the function, or of the function a wrapper such as a compiled callable wraps (``__wrapped__``), so functions that share one (closures of one definition) share the name of the last registration, and returns the function itself.
    """

    __slots__ = ("name", "_token", "_exit")

    @overload
    def __new__(cls, name: str) -> scope: ...

    @overload
    def __new__(cls, name: _F) -> _F: ...

    def __new__(cls, name: Any) -> Any:
        if callable(name):
            return cls(name.__name__)(name)
        return super().__new__(cls)

    def __init__(self, name: str) -> None:
        self.name = name
        self._token = None
        self._exit: Any = None

    def __enter__(self) -> scope:
        if not _users:
            return self
        path = (*_path.get(), self.name)
        self._token = _path.set(path)
        context = _capture.get()
        if context is not None:
            from fhelium._mlir import ir

            location = ir.Location.name("/".join(path), context=context)
            location.__enter__()
            self._exit = location.__exit__
        return self

    def __exit__(self, *exc: object) -> None:
        if self._token is None:
            return
        try:
            if self._exit is not None:
                self._exit(*exc)
        finally:
            _path.reset(self._token)
            self._token = self._exit = None

    def __call__(self, function: _F) -> _F:
        # Wrappers such as compiled callables name the function they wrap.
        code = inspect.unwrap(function).__code__
        _codes[code] = self.name
        if _users:
            _watch(code)
        return function


def registered(code: CodeType) -> str | None:
    """The scope name registered for the calls of ``code``, if any."""
    return _codes.get(code)


def path() -> str:
    """The ``/``-separated path of the active scopes; empty while scopes are inactive."""
    return "/".join(_path.get())


@contextlib.contextmanager
def capturing(context: Any) -> Generator[None, None, None]:
    """Write the scopes entered in this context into MLIR locations of ``context``, starting from an empty path and an unknown location."""
    from fhelium._mlir import ir

    _activate()
    path_token = _path.set(())
    capture_token = _capture.set(context)
    try:
        with ir.Location.unknown(context):
            yield
    finally:
        _capture.reset(capture_token)
        _path.reset(path_token)
        _deactivate()


__all__ = ["capturing", "path", "scope"]

"""Compile process: lowers, links and stores specializations away from the calling process.

A compiled callable with ``on_miss="eager"`` runs its missed calls in Eager mode while their specializations compile. Lowering, linking and storing run Python code that would hold the calling process's GIL; every Torch operator call of the Eager calls releases and reacquires the GIL, so each of them would wait for that code. The compile process runs these stages (:func:`~._compile.compile_request`) and writes each specialization as an entry of the compile cache, which the calling process loads.

One compile process serves the calling process. It starts at the first request, runs each request on a thread of its own, owns its own Triton compilation pool, holds a CUDA context on each device it compiles for and exits after a minute without requests. It runs this file as a script, at the scheduling priority that :data:`fhelium.knobs.compile_priority` selects when it starts; requests and replies are pickled over its standard input and output.
"""

from __future__ import annotations

import dataclasses
import os
import pickle
import subprocess
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import torch

# Seconds after which the compile process without requests exits.
_IDLE_SECONDS = 60


class ProcessExit(RuntimeError):
    """The compile process exited before it replied."""


class _Client:
    """The calling process's end of the compile process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._pending: dict[int, Future] = {}
        self._next = 0
        self._idle: threading.Timer | None = None

    def start(self) -> subprocess.Popen:
        """Start the process unless it runs, and keep it from exiting while idle; called with the lock held."""
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        if self._process is None:
            from fhelium import knobs

            self._process = subprocess.Popen(
                [sys.executable, __file__, knobs.compile_priority],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            threading.Thread(
                target=self._read, args=(self._process,), daemon=True
            ).start()
        return self._process

    def compile(self, request: bytes) -> dict[str, Any]:
        future: Future = Future()
        with self._lock:
            process = self.start()
            identifier = self._next
            self._next += 1
            self._pending[identifier] = future
            stdin = process.stdin
            assert stdin is not None
            try:
                stdin.write(pickle.dumps((identifier, request)))
                stdin.flush()
            except OSError:
                # The reader fails the pending requests.
                pass
        return future.result()

    def _read(self, process: subprocess.Popen) -> None:
        stdout = process.stdout
        assert stdout is not None
        while True:
            try:
                identifier, failed, result = pickle.load(stdout)
            except (EOFError, OSError, pickle.UnpicklingError):
                break
            with self._lock:
                future = self._pending.pop(identifier)
                self._idle_later(process)
            if failed:
                future.set_exception(result)
            else:
                future.set_result(result)
        status = process.wait()
        with self._lock:
            if self._process is process:
                self._process = None
            pending, self._pending = self._pending, {}
        for future in pending.values():
            future.set_exception(
                ProcessExit(f"the compile process exited with status {status}")
            )

    def _idle_later(self, process: subprocess.Popen) -> None:
        """Let ``process`` exit after the idle period unless requests are pending; called with the lock held."""
        if not self._pending and self._process is process:
            self._idle = threading.Timer(
                _IDLE_SECONDS, self._close, args=(process,)
            )
            self._idle.daemon = True
            self._idle.start()

    def _close(self, process: subprocess.Popen) -> None:
        with self._lock:
            if self._process is not process or self._pending:
                return
            self._process = None
            self._idle = None
        if process.stdin is not None:
            process.stdin.close()


_client = _Client()


def start() -> None:
    """Start the compile process ahead of a request, so that its startup overlaps the stages that precede the request."""
    with _client._lock:
        _client._idle_later(_client.start())


def compile(request: bytes) -> dict[str, Any]:
    """Run :func:`~._compile.compile_request` on ``request`` in the compile process and return its reply; errors of the compilation are raised, and :class:`ProcessExit` when the process exits first."""
    return _client.compile(request)


def layouts(value: Any) -> Any:
    """``value`` with each Tensor, and each Tensor field of a value such as a Ciphertext or key, replaced by a ``meta`` Tensor of its layout; containers are converted item by item, and an object reached more than once is converted once."""
    device = torch.device("meta")
    return _convert(value, lambda t: _empty(t, device), {})


def on_device(value: Any, device: torch.device) -> Any:
    """``value`` with each ``meta`` Tensor (:func:`layouts`) replaced by an uninitialized Tensor of its layout on ``device``."""
    return _convert(value, lambda t: _empty(t, device), {})


def _empty(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return torch.empty_strided(
        tuple(tensor.shape),
        tuple(tensor.stride()),
        dtype=tensor.dtype,
        device=device,
    )


def _convert(value: Any, tensor: Any, converted: dict[int, Any]) -> Any:
    found = converted.get(id(value))
    if found is not None:
        return found[1]
    if isinstance(value, torch.Tensor):
        result = tensor(value)
    elif isinstance(value, dict):
        result = {
            key: _convert(item, tensor, converted)
            for key, item in value.items()
        }
    elif isinstance(value, (list, tuple)) and type(value) in (list, tuple):
        result = type(value)(
            _convert(item, tensor, converted) for item in value
        )
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        changes = {
            field.name: _convert(item, tensor, converted)
            for field in dataclasses.fields(value)
            if field.init
            and isinstance(item := getattr(value, field.name), torch.Tensor)
        }
        result = dataclasses.replace(value, **changes) if changes else value
    else:
        return value
    # The source is kept with its result so that its id is not reused.
    converted[id(value)] = (value, result)
    return result


_engines: dict[Any, Any] = {}
_engines_lock = threading.Lock()


def engine_for(fields: dict[str, Any]) -> Any:
    """The compile process's Engine of the configuration and residue format ``fields``; it generates no keys."""
    from fhelium.eager import Engine

    key = pickle.dumps(fields)
    with _engines_lock:
        engine = _engines.get(key)
        if engine is None:
            engine = _engines[key] = Engine(
                **fields, allow_automatic_key_generation=False
            )
        return engine


def _lower_priority() -> None:
    if sys.platform == "win32":
        import ctypes

        BELOW_NORMAL_PRIORITY_CLASS = 0x4000
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(
            kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS
        )
    else:
        current = os.getpriority(os.PRIO_PROCESS, 0)
        if current < 10:
            os.nice(10 - current)


def _warm() -> None:
    """Import the modules that lowering and linking use, including those that fake Tensors load on first use, while the first request is still being prepared."""
    import fhelium.backend.runner  # noqa: F401
    import fhelium.backend.triton  # noqa: F401
    import fhelium.compile.cost  # noqa: F401
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        torch.ones(1).add_(1)


def _main() -> None:
    requests = sys.stdin.buffer
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    # Other output goes to standard error, apart from the replies.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    if sys.argv[1] == "low":
        _lower_priority()
    from fhelium.compile.mlir._compile import compile_request

    threading.Thread(target=_warm, daemon=True).start()

    lock = threading.Lock()

    def serve(identifier: int, request: bytes) -> None:
        try:
            reply = (identifier, False, compile_request(request))
        except BaseException as error:
            reply = (identifier, True, error)
        try:
            data = pickle.dumps(reply)
        except Exception:
            data = pickle.dumps(
                (identifier, True, RuntimeError(repr(reply[2])))
            )
        with lock:
            replies.write(data)
            replies.flush()

    threads = []
    while True:
        try:
            identifier, request = pickle.load(requests)
        except EOFError:
            break
        thread = threading.Thread(target=serve, args=(identifier, request))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    # The script's directory holds FHElium modules, not top-level ones.
    sys.path[0] = str(Path(__file__).resolve().parents[3])
    _main()

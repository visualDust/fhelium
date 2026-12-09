"""Process pool that compiles Triton kernels to loadable records.

Workers run :mod:`._worker` as a script: they import neither the caller's main module, its CUDA state, Torch nor the rest of FHElium. A worker starts when the pool has a call for it, at the scheduling priority that :data:`fhelium.knobs.compile_priority` selects then, and exits after a minute without calls.

Launches share a compilation when their kernel sources, options and Triton specializations agree, including a compilation that another thread submitted and that is still in progress. :func:`_specialization` classifies launch arguments as Triton 3.9 specializes them: integers by their type, by equality with one and by divisibility by 16 unless the parameter does not specialize; other scalars by type; constexpr values by value.
"""

from __future__ import annotations

import os
import pickle
import queue
import subprocess
import sys
import threading
from collections.abc import Iterable
from concurrent.futures import Future
from functools import cache
from pathlib import Path
from typing import Any

import torch

from fhelium import knobs

from ._jit import parameters
from ._launch import KernelRecord, PreparedKernel


_WORKER = str(Path(__file__).with_name("_worker.py"))
# Seconds after which a worker without calls exits.
_IDLE_SECONDS = 60


class _Pool:
    """Worker processes, each served by one thread that takes calls from a shared queue."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self._calls: queue.SimpleQueue[Any] = queue.SimpleQueue()
        # Workers read end of file and exit when this process exits.
        for _ in range(workers):
            threading.Thread(target=self._serve, daemon=True).start()

    def submit(self, request: tuple[object, ...]) -> Future:
        """Compile in a worker: ``request`` is the arguments of :func:`._jit.record` followed by the Triton target."""
        future: Future = Future()
        self._calls.put((future, pickle.dumps(request)))
        return future

    def _serve(self) -> None:
        process = None
        while True:
            try:
                future, call = self._calls.get(timeout=_IDLE_SECONDS)
            except queue.Empty:
                # An idle worker exits; the next call starts another.
                if process is not None:
                    process.communicate()
                    process = None
                continue
            if process is None or process.poll() is not None:
                process = subprocess.Popen(
                    [sys.executable, _WORKER, knobs.compile_priority],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            assert process.stdin is not None and process.stdout is not None
            try:
                process.stdin.write(call)
                process.stdin.flush()
                failed, result = pickle.load(process.stdout)
            except (OSError, EOFError, pickle.UnpicklingError) as error:
                process.kill()
                future.set_exception(
                    RuntimeError(f"Kernel compilation worker failed: {error}")
                )
                continue
            if failed:
                future.set_exception(result)
            else:
                future.set_result(result)


# Records compiled in this process by :func:`_specialization`.
_records: dict[Any, KernelRecord] = {}
# Compilations submitted to the pool and not yet recorded, by
# :func:`_specialization`; concurrent launches of the same specialization
# wait for them.
_pending: dict[Any, Future] = {}
# Guards the records, the pending compilations and the creation of the pool.
_lock = threading.Lock()


@cache
def _pool() -> _Pool:
    """The compilation pool, created at the first compilation with :data:`fhelium.knobs.compile_workers` processes."""
    return _Pool(
        knobs.compile_workers
        or getattr(os, "process_cpu_count", os.cpu_count)()
        or 1
    )


def _specialization(
    kernel: PreparedKernel, signature: tuple[object, ...]
) -> tuple[object, ...]:
    """The source, options and Triton specialization of a launch of ``kernel`` with ``signature``."""
    classes = []
    for (_, kind), value in zip(
        parameters(*kernel.source), signature, strict=True
    ):
        if kind == "constexpr" or isinstance(value, torch.dtype):
            classes.append(value)
        elif type(value) is int:
            size = (
                "i32"
                if -(2**31) <= value < 2**31
                else "u64"
                if value >= 2**63
                else "i64"
            )
            classes.append(
                size
                if kind == "scalar"
                else (size, value == 1, value % 16 == 0)
            )
        else:
            classes.append(type(value).__name__)
    return (
        kernel.source,
        kernel.num_warps,
        tuple(sorted(kernel.compile_options.items())),
        tuple(classes),
    )


def compile_records(
    launches: Iterable[tuple[PreparedKernel, tuple[object, ...]]],
) -> int:
    """Compile in the pool the records of ``launches`` that their kernels lack, on the current device's target; return their number."""
    from triton import knobs as triton_knobs
    from triton.runtime import driver

    if triton_knobs.runtime.interpret:
        return 0
    target = driver.active.get_current_target()
    # Launches of the same source and Triton specialization share one
    # compilation, including one that another thread submitted.
    waiting: dict[Any, tuple[list, Future]] = {}
    submitted = 0
    with _lock:
        for kernel, signature in launches:
            if signature in kernel._records:
                continue
            key = _specialization(kernel, signature)
            record = _records.get(key)
            if record is not None:
                kernel._records[signature] = record
                continue
            if key not in waiting:
                future = _pending.get(key)
                if future is None:
                    future = _pending[key] = _pool().submit(
                        (*kernel.request(signature), target)
                    )
                    submitted += 1
                waiting[key] = ([], future)
            waiting[key][0].append((kernel, signature))
    for key, (users, future) in waiting.items():
        try:
            result = future.result()
        except BaseException:
            # A later launch submits the failed compilation again.
            with _lock:
                if _pending.get(key) is future:
                    del _pending[key]
            raise
        with _lock:
            record = _records.get(key)
            if record is None:
                kernel, signature = users[0]
                record = _records[key] = kernel.checked(
                    KernelRecord(**result), signature
                )
                _pending.pop(key, None)
        for kernel, signature in users:
            kernel._records[signature] = record
    return submitted

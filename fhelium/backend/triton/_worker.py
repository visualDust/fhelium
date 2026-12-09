"""Compilation worker: compile kernel sources received on standard input.

The pool (:mod:`._warm`) runs this file as a script. It loads :mod:`._jit` and its sibling helpers as a package of their own, without Torch or the rest of FHElium, and lowers its scheduling priority when its argument is ``low`` (:data:`fhelium.knobs.compile_priority`), so that the processes it serves keep their CPU time. Each request is a pickled tuple of the arguments of :func:`._jit.record` and the Triton target to compile for; each reply is a pickled ``(failed, fields or error)`` pair.
"""

import os
import pickle
import sys
import types
from typing import Any


def _package():
    package = types.ModuleType("_fhelium_triton")
    package.__path__ = [os.path.dirname(os.path.abspath(__file__))]
    sys.modules[package.__name__] = package
    from importlib import import_module

    return import_module("_fhelium_triton._jit")


def _lower_priority():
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


def main():
    calls = sys.stdin.buffer
    results = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    # Output of the compilers goes to standard error, apart from the results.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    if sys.argv[1] == "low":
        _lower_priority()
    jit = _package()
    from triton.runtime import driver

    # The worker holds no device context: Triton 3.9's JITFunction.run reads
    # the current device, stream and target from the active driver, and the
    # request names the target.
    active: Any = driver.active
    active.get_current_device = lambda: 0
    active.get_current_stream = lambda device=None: 0
    while True:
        try:
            request = pickle.load(calls)
        except EOFError:
            return
        *arguments, target = request
        active.get_current_target = lambda: target
        try:
            reply = (False, jit.record(*arguments))
        except Exception as error:
            reply = (True, error)
        try:
            data = pickle.dumps(reply)
        except Exception:
            data = pickle.dumps((True, RuntimeError(repr(reply[1]))))
        results.write(data)
        results.flush()


if __name__ == "__main__":
    main()

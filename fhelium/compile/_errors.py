"""Errors raised while compiling a Python function."""


class CompileError(Exception):
    """Base error of :mod:`fhelium.compile`."""


class CaptureError(CompileError, RuntimeError):
    """A source function or its arguments cannot be captured as a compiled function."""


__all__ = ["CaptureError", "CompileError"]

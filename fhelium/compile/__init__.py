"""Compile Python functions over Eager CKKS values into linked Backend schedules.

:func:`compile` wraps a function, method or callable object as a :class:`CompiledCallable`. A call with a new :class:`CallSignature` captures the Engine operations the function applies to its Ciphertext arguments as an MLIR ``fhelium_ckks`` function, runs the CKKS :class:`Pipeline`, moves the ciphertext-independent work into a preparation function, lowers the entry to RNS/NTT operations, fuses them into generated kernels, links it against the Backend and plans its Runner schedule, optionally with CUDA Graph segments. :func:`export` stores named fixed programs as an artifact that :func:`load` and the C++ artifact loader run.
"""

from . import mlir
from ._callable import CompiledCallable, register_argument_type
from ._driver import compile
from ._errors import CaptureError, CompileError
from ._requirement import Requirement
from ._export import (
    ArtifactMaterial,
    EntryStates,
    ExportError,
    LoadedFunction,
    LoadedModule,
    export,
    load,
)
from ._source import CacheIneligible
from ._specialization import (
    ArgumentSignature,
    CallSignature,
    SpecializationMiss,
)
from .mlir._capture import CapturedFunction, capture
from .mlir._compile import Specialization, default_lowering
from .mlir._pipeline import Pipeline, default_pipeline
from .target import Platform, Target

__all__ = [
    "ArgumentSignature",
    "ArtifactMaterial",
    "CacheIneligible",
    "CallSignature",
    "CapturedFunction",
    "CaptureError",
    "CompileError",
    "CompiledCallable",
    "EntryStates",
    "ExportError",
    "LoadedFunction",
    "LoadedModule",
    "Pipeline",
    "Platform",
    "Requirement",
    "Specialization",
    "SpecializationMiss",
    "Target",
    "capture",
    "compile",
    "default_lowering",
    "default_pipeline",
    "export",
    "load",
    "mlir",
    "register_argument_type",
]

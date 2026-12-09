"""MLIR compiler for FHElium CKKS programs.

The ``fhelium_ckks`` dialect types record each value's basis, actual scale,
polynomial domain, residue representation and component count; operations
infer result state natively. :func:`capture` records Eager Engine calls and
the public Tensor work they consume as a ``fhelium_ckks`` function,
:class:`Pipeline` runs native and Python-defined passes, :func:`execute`
runs a function through the Engine, :class:`Preparation` runs its outlined
ciphertext-independent part, and :class:`MaterialGuard` decides whether a
later call can reuse the compiled function with rebound materials.

This package requires the compiler extension in ``fhelium._mlir``, built from
``csrc/compiler``.
"""

from ._capture import CapturedFunction, TracedValue, capture
from ._interpret import StateMismatch, execute
from ._eager_python import emit_eager_python
from ._visualize import render_svg
from ._svg_presentation import (
    SvgField,
    SvgNodeSection,
    SvgOperationContext,
    SvgPresentation,
    SvgTheme,
    default_svg_color_key,
)
from ._ir import (
    ValueState,
    chain_attribute,
    ciphertext_type,
    compressed_plaintext_type,
    create_context,
    key_type,
    plaintext_type,
    primes_attribute,
    set_module_parameters,
    value_state,
)
from ._cache import DiskCache
from ._compile import Specialization, compile_function
from ._pipeline import PassContext, Pipeline, default_pipeline, required_keys
from ._prepare import MaterialGuard, Preparation

__all__ = [
    "CapturedFunction",
    "DiskCache",
    "Specialization",
    "compile_function",
    "MaterialGuard",
    "Pipeline",
    "PassContext",
    "Preparation",
    "StateMismatch",
    "TracedValue",
    "ValueState",
    "capture",
    "chain_attribute",
    "ciphertext_type",
    "compressed_plaintext_type",
    "create_context",
    "default_pipeline",
    "execute",
    "emit_eager_python",
    "render_svg",
    "SvgField",
    "SvgNodeSection",
    "SvgOperationContext",
    "SvgPresentation",
    "SvgTheme",
    "default_svg_color_key",
    "key_type",
    "plaintext_type",
    "primes_attribute",
    "required_keys",
    "set_module_parameters",
    "value_state",
]

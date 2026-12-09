"""Compile Triton kernel sources to loadable records.

The module imports Triton and its sibling kernel helpers only, so compilation workers (:mod:`._worker`) load it without Torch or the rest of FHElium. A kernel source is a ``(kind, text)`` pair: ``"fused"`` and ``"endpoint"`` texts are generated pointwise and NTT kernels, and ``"static"`` texts are the undecorated sources (``JITFunction.src``) of kernels defined in FHElium modules.
"""

from __future__ import annotations

import ast
import hashlib
import linecache
from functools import lru_cache
from typing import Any

from . import _arithmetic

_HELPERS = (
    "add_lazy",
    "butterfly_sum",
    "canonicalize",
    "montgomery_mul",
    "montgomery_reduce",
    "narrow",
    "seeded_key_residue",
    "seeded_key_residue8",
    "shoup32_mul",
    "subtract_lazy",
)


@lru_cache(maxsize=1024)
def function(kind: str, text: str) -> Any:
    """The Triton function of a kernel source, with inspectable source lines."""
    import triton
    import triton.language as tl
    from triton import knobs

    digest = hashlib.sha256(text.encode()).hexdigest()
    filename = f"<fhelium-{kind}-{digest}>"
    namespace: dict[str, Any] = {
        "triton": triton,
        "tl": tl,
        "__name__": __name__,
        **{name: getattr(_arithmetic, name) for name in _HELPERS},
    }
    if kind == "static":
        linecache.cache[filename] = (
            len(text),
            None,
            text.splitlines(True),
            filename,
        )
        exec(compile(text, filename, "exec", dont_inherit=True), namespace)
        return triton.jit(namespace[_name(text)])
    name = f"fhelium_{kind}_{digest[:12]}"
    text = text.replace(f"def {_name(text)}(", f"def {name}(", 1)
    linecache.cache[filename] = (
        len(text),
        None,
        text.splitlines(True),
        filename,
    )
    exec(compile(text, filename, "exec", dont_inherit=True), namespace)
    # Pointer and scalar parameters never specialize on 16-byte alignment,
    # since Tensor views bound later may be unaligned. Integer scalars
    # (annotated ``tl.int64``) also never specialize on their value, so one
    # compiled kernel serves every row count and stride passed at launch.
    kinds = parameters(kind, text)
    scalars = [n for n, k in kinds if k == "scalar"]
    unaligned = [n for n, k in kinds if k != "constexpr"]
    generated = namespace.pop(name)
    if kind == "endpoint" and not knobs.runtime.interpret:
        from ._ntt_compiler import NttJITFunction

        return NttJITFunction(
            generated,
            do_not_specialize=scalars,
            do_not_specialize_on_alignment=unaligned,
        )
    return triton.jit(
        do_not_specialize=scalars, do_not_specialize_on_alignment=unaligned
    )(generated)


def _name(text: str) -> str:
    return text.split("def ", 1)[1].split("(", 1)[0]


@lru_cache(maxsize=1024)
def parameters(kind: str, text: str) -> tuple[tuple[str, str], ...]:
    """The parameters of a kernel source with their specialization kinds: ``"constexpr"``; ``"scalar"`` for generated ``tl.int64`` parameters, which do not specialize on their value; and ``"value"`` for the others."""
    start = text.index("def ")
    header = text[start : text.index("):", start) + 2]
    arguments = ast.parse(header + "\n    pass").body[0].args.args  # type: ignore[attr-defined]
    kinds = []
    for argument in arguments:
        annotation = (
            ""
            if argument.annotation is None
            else ast.unparse(argument.annotation)
        )
        if annotation.endswith("constexpr"):
            kinds.append((argument.arg, "constexpr"))
        elif kind != "static" and annotation == "tl.int64":
            kinds.append((argument.arg, "scalar"))
        else:
            kinds.append((argument.arg, "value"))
    return tuple(kinds)


class _Pointer:
    """Pointer placeholder of a launch signature: Triton reads its ``dtype``."""

    data_ptr = staticmethod(lambda: 0)

    def __init__(self, dtype: str) -> None:
        self.dtype = dtype

    def stride(self):
        return (1,)


def record(
    kind: str,
    text: str,
    grid: tuple[int, ...],
    num_warps: int,
    options: dict[str, Any],
    signature: tuple[object, ...],
    pointers: dict[int, str],
) -> dict[str, Any]:
    """Compile a kernel source for a launch signature, or read it from Triton's cache, and return the fields of its record.

    ``pointers`` names the element type (``torch.int64``, ...) of each pointer position of ``signature``.
    """
    import triton

    arguments = [
        _Pointer(pointers[i]) if i in pointers else value
        for i, value in enumerate(signature)
    ]
    binary = function(kind, text).run(
        *arguments, grid=grid, warmup=True, num_warps=num_warps, **options
    )
    metadata = binary.metadata
    if metadata.launch_cooperative_grid or metadata.launch_pdl:
        raise ValueError(
            f"Kernel {metadata.name} requires a cooperative or programmatic-dependent launch"
        )
    types = tuple(binary.src.signature.values())
    positions = tuple(i for i, t in enumerate(types) if t != "constexpr")
    image_kind = "hsaco" if metadata.backend_name == "hip" else "cubin"
    return dict(
        name=metadata.name,
        arch=str(metadata.target.arch),
        image_kind=image_kind,
        image=binary.asm[image_kind],
        ptx=binary.asm.get("ptx", ""),
        num_warps=metadata.num_warps,
        warp_size=metadata.target.warp_size,
        num_ctas=metadata.num_ctas,
        shared=metadata.shared,
        parameter_types=tuple(types[i] for i in positions),
        runtime_positions=positions,
        global_scratch_size=metadata.global_scratch_size,
        global_scratch_align=metadata.global_scratch_align,
        profile_scratch_size=metadata.profile_scratch_size,
        profile_scratch_align=metadata.profile_scratch_align,
        triton_version=triton.__version__,
    )

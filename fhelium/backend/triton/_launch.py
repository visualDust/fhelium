"""Prepare launchers for FHElium-generated Triton kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class KernelRecord:
    """Loadable image and launch facts of one compiled Triton kernel.

    ``image`` is the device binary (``cubin`` on CUDA, ``hsaco`` on ROCm) for ``arch``; ``ptx`` is the CUDA fallback source. ``parameter_types`` lists the kernel's runtime parameters in Triton type strings, and ``runtime_positions`` their positions among the call arguments, which also include ``constexpr`` values. Launches append the global and profile scratch pointers after the runtime parameters.
    """

    name: str
    arch: str
    image_kind: str
    image: bytes
    ptx: str
    num_warps: int
    warp_size: int
    num_ctas: int
    shared: int
    parameter_types: tuple[str, ...]
    runtime_positions: tuple[int, ...]
    global_scratch_size: int
    global_scratch_align: int
    profile_scratch_size: int
    profile_scratch_align: int
    triton_version: str

    def arguments(self) -> tuple[object, ...]:
        """Return the arguments of ``Runner.kernel`` for this record."""
        return (
            self.name,
            torch.frombuffer(bytearray(self.image), dtype=torch.uint8),
            self.image_kind,
            self.num_warps,
            self.warp_size,
            self.num_ctas,
            self.shared,
            list(self.parameter_types),
            [
                self.global_scratch_size,
                self.global_scratch_align,
                self.profile_scratch_size,
                self.profile_scratch_align,
            ],
            self.triton_version,
        )


class PreparedKernel:
    """Bind one kernel source while keeping launch operands and stream live.

    ``source`` is the ``(kind, text)`` pair of the kernel (:mod:`._jit`); the kernel holds no Triton function, so lowering and launch recording need no Triton compilation in this process. Generated kernels omit pointer-alignment specialization unless their data interface guarantees it. Layout and dtype requirements are checked by the owning operation preparation, rather than rediscovered by Triton on hits.

    Lowering records each call as a launch with its signature: pointer operands as ``torch.dtype`` placeholders and scalar and constexpr operands as their values. ``record`` returns the :class:`KernelRecord` of a signature, compiling it in this process or reading it from Triton's cache; linking compiles the records of a function's launches in the compilation pool (:func:`._warm.compile_records`).

    Floating-point multiply-add contraction is enabled unless ``enable_fp_fusion`` is supplied, which fixes the floating-point results of generated kernels across Triton releases with different defaults.
    """

    def __init__(
        self,
        source: tuple[str, str],
        grid: tuple[int, ...],
        *,
        num_warps: int = 4,
        **compile_options,
    ):
        self.source = source
        self.grid = tuple(grid) + (1,) * (3 - len(grid))
        self.num_warps = num_warps
        self.compile_options = {"enable_fp_fusion": True, **compile_options}
        self._records: dict[tuple[object, ...], KernelRecord] = {}

    def __reduce__(self):
        return (
            _restore,
            (self.source, self.grid, self.num_warps, self.compile_options),
        )

    @property
    def function(self) -> Any:
        """The Triton function of the source, compiled in this process."""
        from ._jit import function

        return function(*self.source)

    def request(
        self, signature: tuple[object, ...]
    ) -> tuple[
        str,
        str,
        tuple[int, ...],
        int,
        dict[str, Any],
        tuple[object, ...],
        dict[int, str],
    ]:
        """The arguments of :func:`._jit.record` for ``signature``, which name pointer element types instead of Torch dtypes."""
        pointers = {
            i: str(value)
            for i, value in enumerate(signature)
            if isinstance(value, torch.dtype)
        }
        values = tuple(
            None if i in pointers else value
            for i, value in enumerate(signature)
        )
        return (
            *self.source,
            self.grid,
            self.num_warps,
            self.compile_options,
            values,
            pointers,
        )

    def _binary(self, signature: tuple[object, ...]) -> Any:
        """Compile for ``signature`` in this process, or read it from Triton's cache."""
        from triton.runtime.jit import MockTensor

        return self.function.run(
            *map(MockTensor.wrap_dtype, signature),
            grid=self.grid,
            warmup=True,
            num_warps=self.num_warps,
            **self.compile_options,
        )

    def record(self, *signature) -> KernelRecord:
        """Return the loadable record of this kernel compiled for ``signature``."""
        record = self._records.get(signature)
        if record is None:
            from ._jit import record as compiled

            record = self._records[signature] = self.checked(
                KernelRecord(**compiled(*self.request(signature))), signature
            )
        return record

    @staticmethod
    def checked(
        record: KernelRecord, signature: tuple[object, ...]
    ) -> KernelRecord:
        """Return ``record`` after checking that its pointer parameters are the Tensor positions of ``signature``: the Runner passes Tensor buffers as pointers and other values as scalars."""
        launched = tuple(
            isinstance(signature[i], torch.dtype)
            for i in record.runtime_positions
        )
        if launched != tuple(t.startswith("*") for t in record.parameter_types):
            raise ValueError(
                f"Kernel {record.name} was compiled for another launch signature"
            )
        return record

    def __call__(self, *args, stream):
        from fhelium.backend.lowering import active_builder

        builder = active_builder()
        if builder is None:
            raise RuntimeError("Prepared kernels launch from lowered schedules")
        # Lowering records the launch; the Runner supplies its stream.
        builder.launch(
            self,
            args,
            device=next(a.device for a in args if hasattr(a, "device")),
        )
        return None


def _restore(source, grid, num_warps, compile_options):
    return PreparedKernel(source, grid, num_warps=num_warps, **compile_options)

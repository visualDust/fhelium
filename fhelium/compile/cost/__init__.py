"""Hardware-independent work descriptions and their cost on a Target.

:func:`describe` and :func:`describe_program` record the launches of an operation or a compiled program without executing them: per launch the kernel, implementation variant, launch configuration, kernel resources, modular multiplications, other integer operations and the bytes of each operand stream, stored as columns with launches of equal signature described once (:class:`Description`). :class:`CostModel` combines a description with a :class:`fhelium.compile.target.Target` into time and peak-memory estimates.
"""

from ._describe import Description, describe, describe_program, ptx_access
from ._collectives import (
    calibrate_collectives,
    fit_collectives,
    measure_collectives,
)
from ._calibrate import (
    calibrate_copies,
    calibrate_kernels,
    fit_families,
    measure_kernels,
)
from ._model import CostModel, family
from ._tables import (
    build_identity,
    cost_directory,
    cost_identity,
    kernel_families,
    save_kernel_families,
)
from ._records import (
    ROLES,
    Estimate,
    KernelRecord,
    Provenance,
    Stream,
)

__all__ = [
    "ROLES",
    "CostModel",
    "Description",
    "Estimate",
    "KernelRecord",
    "Provenance",
    "Stream",
    "calibrate_collectives",
    "fit_collectives",
    "measure_collectives",
    "calibrate_copies",
    "calibrate_kernels",
    "family",
    "fit_families",
    "build_identity",
    "cost_directory",
    "cost_identity",
    "kernel_families",
    "save_kernel_families",
    "measure_kernels",
    "describe",
    "describe_program",
    "ptx_access",
]

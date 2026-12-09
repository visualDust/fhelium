"""CKKS parameter, NTT-policy, and security-assessment interfaces.

Public modules are named for the configured subject: ``ckks`` owns the CKKS
parameter model, ``ntt`` owns NTT execution policies, and ``security`` assesses
complete modulus sets against the published table built into FHElium. Preset
data, NTT-prime search, and the budget table are compiled into libfhelium.
"""

from .ckks import (  # noqa: I001
    CkksParameters,
    KeyLayout,
    ModulusChain,
    Preset,
    Ring,
    assemble_chain,
    balanced_scales,
    ntt_primes,
)
from .ntt import (
    DEFAULT_CPU_NTT_BACKEND,
    DEFAULT_NTT_BACKEND,
    SUPPORTED_NTT_BACKENDS,
    compatible_ntt_backends,
)
from .security import (
    SecurityAssessment,
    assess_parameter_security,
    assess_security,
)


__all__ = [
    "DEFAULT_CPU_NTT_BACKEND",
    "DEFAULT_NTT_BACKEND",
    "SUPPORTED_NTT_BACKENDS",
    "CkksParameters",
    "KeyLayout",
    "ModulusChain",
    "Preset",
    "Ring",
    "SecurityAssessment",
    "assemble_chain",
    "assess_parameter_security",
    "assess_security",
    "balanced_scales",
    "compatible_ntt_backends",
    "ntt_primes",
]

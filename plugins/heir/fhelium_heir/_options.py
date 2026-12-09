r"""HEIR parameter files and ``heir-opt`` options for an FHElium parameter set.

Both systems count remaining rescale steps: a rescale lowers the level by one. :func:`level_range` selects the inclusive FHElium range ``(bottom, top)`` exposed to HEIR. HEIR level $h$ maps to FHElium level $h+\mathrm{bottom}$; the integer offset is zero when the complete application chain is exposed. Without a bootstrap plan, ``bottom`` is the lowest level with at least ``headroom_bits`` bits of modulus above its default scale, and ``top`` is the highest reachable level whose rescale ratios fit HEIR's 64-bit moduli. With a plan, ``bottom`` is one above the bootstrap source level, since HEIR's bootstrap model divides by its level-0 modulus; ``top`` is the refreshed output level. The translator rescales pending products or switches other inputs to the source basis before refreshing them.

HEIR's level-0 modulus represents the selected bottom basis without a plan, or the transition to the bootstrap source basis with one. Higher HEIR levels list dropped prime groups for suffix chains, or primes near the corresponding rescale ratios for other chains. The FHElium parameter set supplies the actual primes during execution. P is the auxiliary basis, and ``logDefaultScale`` is the rounded logarithm of the default scale at ``top``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import fhelium as fh
from fhelium.eager import Engine


@dataclass(frozen=True)
class HeirOptions:
    """A HEIR parameter file and the ``heir-opt`` arguments that use it."""

    parameters: str
    """YAML text of the CKKS parameter file."""
    parameter_file: str
    """Path named by the ``parameter-file`` pipeline option."""
    arguments: tuple[str, ...]
    """``heir-opt`` arguments before the input file."""
    levels: tuple[int, int]
    """Inclusive FHElium levels ``(bottom, top)``; HEIR level 0 maps to ``bottom``."""

    def command(self, heir_opt: str, source: str) -> list[str]:
        """The ``heir-opt`` command that prints the CKKS module of ``source`` in generic form."""
        return [
            heir_opt,
            *self.arguments,
            "--mlir-print-op-generic",
            "--mlir-print-local-scope",
            source,
        ]


def resolve_parameters(parameters: Any) -> fh.CkksParameters:
    """The :class:`fhelium.CkksParameters` of a parameter set, :class:`fhelium.Preset` or preset name."""
    if isinstance(parameters, str):
        parameters = fh.Preset(parameters)
    if isinstance(parameters, fh.Preset):
        return fh.CkksParameters.parse(parameters)
    return parameters


def bootstrap_plan(engine: Any, plan: Mapping[str, Any]) -> Any:
    """Construct the :class:`fhelium.bootstrap.BootstrapPlan` described by keyword arguments of :func:`fhelium.bootstrap.plan`; the key ``preset`` names the profile."""
    import fhelium.bootstrap as bootstrap

    arguments = dict(plan)
    preset = arguments.pop("preset", None)
    positional = () if preset is None else (preset,)
    return bootstrap.plan(engine, *positional, **arguments)


def _plan(parameters: fh.CkksParameters, plan: Any) -> Any:
    if plan is not None and isinstance(plan, Mapping):
        return bootstrap_plan(Engine(parameters), plan)
    return plan


def level_range(
    parameters: Any, plan: Any = None, *, headroom_bits: float = 20.0
) -> tuple[int, int]:
    """Inclusive FHElium levels ``(bottom, top)`` represented by HEIR; see the module documentation."""
    parameters = resolve_parameters(parameters)
    plan = _plan(parameters, plan)
    chain = parameters.chain
    if plan is not None:
        return chain.level(plan.source_basis) + 1, chain.level(
            plan.output_basis
        )
    log_q = [
        math.log2(math.prod(parameters.moduli_of(basis))) for basis in chain
    ]
    usable = [
        level
        for level in range(len(chain))
        if log_q[level] - math.log2(chain.scales[level]) >= headroom_bits
    ]
    if not usable:
        raise ValueError(
            f"no chain basis of the parameter set has {headroom_bits} bits of modulus above its scale"
        )
    bottom = min(usable)
    top = bottom
    while (
        top + 1 < len(chain)
        and parameters.rescale_divisor(chain[top + 1]) < 2**61
    ):
        top += 1
    return bottom, top


def _is_prime(n: int) -> bool:
    if n < 4:
        return n in (2, 3)
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1) or a % n == 0:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _levels(
    parameters: fh.CkksParameters, bottom: int, top: int, bootstrapped: bool
) -> tuple[list[int], list[int]]:
    chain = parameters.chain
    if chain.is_suffix_chain:
        groups = [parameters.moduli_of(chain[0])] + [
            parameters.moduli_of(
                sorted(set(chain[level]) - set(chain[level - 1]))
            )
            for level in range(1, len(chain))
        ]
        first = (
            list(groups[bottom])
            if bootstrapped
            else list(parameters.moduli_of(chain[bottom]))
        )
        levels = [first] + [
            list(groups[level]) for level in range(bottom + 1, top + 1)
        ]
        return [p for level in levels for p in level], [
            len(level) for level in levels
        ]
    targets = [
        round(parameters.rescale_divisor(chain[bottom]))
        if bootstrapped
        else min(math.prod(parameters.moduli_of(chain[bottom])), 2**60)
    ]
    targets += [
        round(parameters.rescale_divisor(chain[level]))
        for level in range(bottom + 1, top + 1)
    ]
    chosen: list[int] = []
    for target in targets:
        candidate = target | 1
        while candidate in chosen or not _is_prime(candidate):
            candidate += 2
        chosen.append(candidate)
    return chosen, [1] * len(chosen)


def heir_options(
    parameters: Any,
    plan: Any = None,
    *,
    parameter_file: str = "fhelium-params.yaml",
    backend: str = "openfhe",
    pipeline_options: Mapping[str, Any] | None = None,
    headroom_bits: float = 20.0,
) -> HeirOptions:
    """HEIR parameter file and ``heir-opt`` options that plan a program on ``parameters``.

    ``plan`` is a :class:`fhelium.bootstrap.BootstrapPlan` or keyword arguments of :func:`fhelium.bootstrap.plan` (``preset`` names the profile). ``headroom_bits`` selects the lowest usable level without a plan, as described in the module documentation. ``pipeline_options`` adds or replaces ``--mlir-to-ckks`` options.
    """

    parameters = resolve_parameters(parameters)
    plan = _plan(parameters, plan)
    bottom, top = level_range(parameters, plan, headroom_bits=headroom_bits)
    q, per_level = _levels(parameters, bottom, top, plan is not None)
    scale_bits = round(math.log2(parameters.chain.scales[top]))
    parameter_text = "\n".join(
        [
            f"logN: {parameters.ring.logN}",
            f"Q: [{', '.join(map(str, q))}]",
            f"P: [{', '.join(map(str, parameters.moduli_of(parameters.spare_prime_ids)))}]",
            f"logDefaultScale: {scale_bits}",
            f"moduliPerLevel: [{', '.join(map(str, per_level))}]",
            "",
        ]
    )
    options: dict[str, Any] = {
        "parameter-file": parameter_file,
        "ciphertext-management-style": "greedy",
        "greedy-level-budget": top - bottom,
        "scaling-mod-bits": scale_bits,
    }
    options.update(pipeline_options or {})
    overrides = [
        "bootstrapLevelsConsumed=0",
        "hasKernelLinearTransform=0",
        "hasKernelChebyshev=0",
    ]
    arguments = (
        f"--annotate-module=backend={backend} scheme=ckks",
        f"--apply-config-override=config={','.join(overrides)}",
        "--mlir-to-ckks=" + " ".join(f"{k}={v}" for k, v in options.items()),
    )
    return HeirOptions(parameter_text, parameter_file, arguments, (bottom, top))


__all__ = [
    "HeirOptions",
    "bootstrap_plan",
    "resolve_parameters",
    "level_range",
    "heir_options",
]

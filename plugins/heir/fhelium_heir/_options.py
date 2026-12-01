r"""HEIR parameter files and ``heir-opt`` options for an FHElium configuration.

HEIR plans a program over levels $\ell=0,\ldots,M$: fresh ciphertexts are at level $M$, a rescale lowers the level by one, and the greedy policy bootstraps a ciphertext at level 0. The plugin assigns these levels to the FHElium depths $d_0\le d\le d_1$ by $d=d_1-\ell$ with $M=d_1-d_0$, the depth range of :func:`depth_range`. With a bootstrap plan of source depth $s$, $d_1=s-1$ and $d_0$ is the plan's output depth, so HEIR's fresh and refreshed ciphertexts both start at depth $d_0$. HEIR bootstraps a level-0 ciphertext, possibly a product before its rescale; the translation rescales such a product to depth $s$ and switches other inputs to depth $s$ before the refresh. HEIR's target is configured to consume no levels in a bootstrap because the refresh raises into FHElium's separate bootstrap modulus segment. Without a plan, $d_1$ is the largest depth whose modulus $Q_{d_1}$ exceeds its default scale by at least ``headroom_bits`` bits, so a level-0 result decodes values with $|x|<2^{h-1}$ for headroom $h$, and $d_0$ is the smallest depth from which every rescale ratio up to $d_1$ is below $2^{61}$, the range of HEIR's 64-bit moduli.

Level $\ell\ge1$ represents the rescale from depth $d_1-\ell$: for a suffix chain it lists the dropped prime group, and for another chain it holds one prime near the rescale ratio $\rho_{d_1-\ell}$, so HEIR's scale arithmetic follows the configuration's scales. Without a plan, level 0 represents the modulus $Q_{d_1}$ (its primes for a suffix chain, otherwise one prime near $\min(Q_{d_1},2^{60})$). With a plan, level 0 represents the rescale from depth $d_1$ to the bootstrap source depth, because HEIR's bootstrap model divides a level-0 input by the level-0 modulus; the translator reads only the level count, and the configuration supplies the primes. P is the configuration's auxiliary basis and ``logDefaultScale`` the rounded $\log_2$ of the default scale at depth $d_0$.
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
    depths: tuple[int, int]
    """FHElium depths $(d_0, d_1)$ of HEIR's levels $M$ and 0."""

    def command(self, heir_opt: str, source: str) -> list[str]:
        """The ``heir-opt`` command that prints the CKKS module of ``source`` in generic form."""
        return [
            heir_opt,
            *self.arguments,
            "--mlir-print-op-generic",
            "--mlir-print-local-scope",
            source,
        ]


def configuration(config: Any) -> fh.CkksConfig:
    """The :class:`fhelium.CkksConfig` of a configuration, :class:`fhelium.Preset` or preset name."""
    if isinstance(config, str):
        config = fh.Preset(config)
    if isinstance(config, fh.Preset):
        return fh.CkksConfig.parse(config)
    return config


def bootstrap_plan(engine: Any, plan: Mapping[str, Any]) -> Any:
    """Construct the :class:`fhelium.bootstrap.BootstrapPlan` described by keyword arguments of :func:`fhelium.bootstrap.plan`; the key ``preset`` names the profile."""
    import fhelium.bootstrap as bootstrap

    arguments = dict(plan)
    preset = arguments.pop("preset", None)
    positional = () if preset is None else (preset,)
    return bootstrap.plan(engine, *positional, **arguments)


def _plan(config: fh.CkksConfig, plan: Any) -> Any:
    if plan is not None and isinstance(plan, Mapping):
        return bootstrap_plan(Engine(config), plan)
    return plan


def depth_range(
    config: Any, plan: Any = None, *, headroom_bits: float = 20.0
) -> tuple[int, int]:
    """FHElium depths $(d_0, d_1)$ that HEIR's levels $M$ and 0 represent; see the module documentation."""
    config = configuration(config)
    plan = _plan(config, plan)
    if plan is not None:
        return plan.stages()[-1].output_depth, plan.source_depth - 1
    log_q = [
        math.log2(math.prod(config.q_moduli[i] for i in config.q_prime_ids(d)))
        for d in range(config.max_depth + 1)
    ]
    usable = [
        d
        for d in range(config.max_depth + 1)
        if log_q[d] - math.log2(config.scale_at(d)) >= headroom_bits
    ]
    if not usable:
        raise ValueError(
            f"no depth of the configuration has {headroom_bits} bits of modulus above its scale"
        )
    top = max(usable)
    bottom = top
    while bottom > 0 and config.rescale_divisor(bottom - 1) < 2**61:
        bottom -= 1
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
    config: fh.CkksConfig, bottom: int, top: int, bootstrapped: bool
) -> tuple[list[int], list[int]]:
    if config.is_suffix_chain:
        groups = config.suffix_groups
        first = (
            list(groups[top])
            if bootstrapped
            else [p for g in groups[top:] for p in g]
        )
        levels = [first] + [
            list(groups[top - level]) for level in range(1, top - bottom + 1)
        ]
        return [p for level in levels for p in level], [
            len(level) for level in levels
        ]
    if bootstrapped:
        targets = [round(config.rescale_divisor(top))]
    else:
        targets = [
            min(
                math.prod(config.q_moduli[i] for i in config.q_prime_ids(top)),
                2**60,
            )
        ]
    targets += [
        round(config.rescale_divisor(top - level))
        for level in range(1, top - bottom + 1)
    ]
    chosen: list[int] = []
    for target in targets:
        candidate = target | 1
        while candidate in chosen or not _is_prime(candidate):
            candidate += 2
        chosen.append(candidate)
    return chosen, [1] * len(chosen)


def heir_options(
    config: Any,
    plan: Any = None,
    *,
    parameter_file: str = "fhelium-params.yaml",
    backend: str = "openfhe",
    pipeline_options: Mapping[str, Any] | None = None,
    headroom_bits: float = 20.0,
) -> HeirOptions:
    """HEIR parameter file and ``heir-opt`` options that plan a program on ``config``.

    ``plan`` is a :class:`fhelium.bootstrap.BootstrapPlan` or keyword arguments of :func:`fhelium.bootstrap.plan` (``preset`` names the profile). ``headroom_bits`` selects the deepest depth without a plan, as described in the module documentation. ``pipeline_options`` adds or replaces ``--mlir-to-ckks`` options.
    """

    config = configuration(config)
    plan = _plan(config, plan)
    bottom, top = depth_range(config, plan, headroom_bits=headroom_bits)
    q, per_level = _levels(config, bottom, top, plan is not None)
    scale_bits = round(math.log2(config.scale_at(bottom)))
    parameters = "\n".join(
        [
            f"logN: {config.logN}",
            f"Q: [{', '.join(map(str, q))}]",
            f"P: [{', '.join(map(str, config.p_moduli))}]",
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
    return HeirOptions(parameters, parameter_file, arguments, (bottom, top))


__all__ = [
    "HeirOptions",
    "bootstrap_plan",
    "configuration",
    "depth_range",
    "heir_options",
]

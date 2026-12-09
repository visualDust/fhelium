r"""Polynomials, evaluation plans and homomorphic polynomial evaluation.

A :class:`Polynomial` stores ascending power or Chebyshev coefficients over an
interval. A plan object (for example :class:`BlockedChebyshevPlan`) selects the
evaluation schedule and reports ``consumed_levels(p)`` and
``operation_inventory(p)``. :func:`evaluate` executes a plan on a ciphertext;
:func:`prepare` encodes its scalar constants and selects its relinearization
keys once so repeated :func:`evaluate` calls and Compile capture only read the
prepared materials.

A plan, built-in or custom, provides:

- ``consumed_levels(p)``: the levels $L$ consumed by every execution path;
- ``evaluate(arithmetic, ciphertext, p, *, relinearization_key=None)``:
  return $p(x)$ for an input at level $d$ at level $d-L$, with two
  components and the scale reached through ``arithmetic``
  (:class:`~fhelium.algorithms.Arithmetic`). ``relinearization_key`` is a
  key, an ``EvaluationKeySet`` or a level-to-key mapping and is passed
  unchanged to ``arithmetic.relinearize`` or
  ``arithmetic.multiply_relinearize_rescale``;
- optionally ``relinearization_levels(p, *, input_level)``: the levels of its
  ciphertext products, which key provisioning uses; without it, keys covering
  every level are provisioned;
- optionally ``operation_inventory(p)``.

The input coordinate is the polynomial's normalized coordinate $x$.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from fhelium.algorithms.polynomial._approximation import (
    ChebyshevInterpolator,
    Polynomial,
)
from fhelium.algorithms.polynomial._blocked import BlockedChebyshevPlan
from fhelium.algorithms.polynomial._chebyshev import BinaryChebyshevPlan
from fhelium.algorithms.polynomial._even import EvenChebyshevPlan
from fhelium.algorithms.polynomial._recursive import RecursiveChebyshevPlan
from fhelium.algorithms.polynomial._power import (
    BalancedPowerPlan,
    HornerPlan,
    PatersonStockmeyerPlan,
)


def chebyshev_fit(
    function: Callable[[np.ndarray], np.ndarray],
    degree: int,
    *,
    domain: tuple[float, float] = (-1.0, 1.0),
    name: str = "polynomial",
) -> Polynomial:
    r"""Interpolate ``function`` at the $\text{degree}+1$ first-kind Chebyshev nodes.

    The returned coefficients are in the Chebyshev basis of the normalized
    coordinate $x=(2t-a-b)/(b-a)$ for ``domain=(a, b)``; ``max_error`` records
    the sampled maximum deviation on the interval.
    """

    return ChebyshevInterpolator(degree=degree).approximate(
        function, domain=domain, name=name
    )


def plan(p: Polynomial):
    """Return the default plan: blocked evaluation for Chebyshev, balanced powers otherwise."""

    return (
        BlockedChebyshevPlan()
        if p.basis == "chebyshev"
        else BalancedPowerPlan()
    )


@dataclass
class PreparedPolynomial:
    """Encoded scalar constants and selected relinearization keys owned by the caller.

    The object is produced by :func:`prepare` for one input level, scale and
    device. Passing it to :func:`evaluate` reuses its materials without
    encoding or key selection; drop the object to release them.
    """

    polynomial: Polynomial
    plan: Any
    output_scale: float | None
    _constants: dict = field(default_factory=dict, repr=False)
    _relinearization_keys: dict = field(default_factory=dict, repr=False)


def _run(engine, ciphertext, prepared, keys, *, prepare_materials):
    from fhelium.algorithms._arithmetic import Arithmetic

    selected, p = prepared.plan, prepared.polynomial
    level = engine.parameters.chain.level(
        ciphertext.prime_ids
    ) - selected.consumed_levels(p)
    scales = list(engine.parameters.chain.scales)
    if prepared.output_scale is not None:
        scales[level] = float(prepared.output_scale)
    arithmetic = Arithmetic(
        engine,
        prepared._constants,
        _prepare_materials=prepare_materials,
        _scales=tuple(scales),
        _relinearization_bindings=prepared._relinearization_keys,
    )
    return selected.evaluate(
        arithmetic, ciphertext, p, relinearization_key=keys
    )


def prepare(
    engine,
    like,
    p: Polynomial,
    plan=None,
    *,
    keys=None,
    output_scale: float | None = None,
) -> PreparedPolynomial:
    """Encode scalar constants and select relinearization keys for inputs with the state of ``like``.

    The preparation evaluates the plan once on ``like`` (any ciphertext with
    the intended level, scale, batch shape and device). Each distinct scalar
    plaintext is encoded once, drawing stochastic-rounding samples;
    keys are selected per product level from ``keys``, by default
    ``engine.keys``, and recorded by level. ``keys`` can also supply a key or a
    level-to-key mapping. The result does not retain ``like``.
    """

    selected = globals()["plan"](p) if plan is None else plan
    prepared = PreparedPolynomial(p, selected, output_scale)
    keys = engine.keys if keys is None else keys
    _run(engine, like, prepared, keys, prepare_materials=True)
    return prepared


def evaluate(
    engine,
    ciphertext,
    p: Polynomial | None = None,
    plan=None,
    *,
    keys=None,
    output_scale: float | None = None,
    prepared: PreparedPolynomial | None = None,
):
    r"""Evaluate $p(x)$ slot-wise on a ciphertext at level $d$.

    The result is at level $d-L$ with $L=$ ``plan.consumed_levels(p)`` and
    actual scale ``output_scale`` (default $\Delta_{d-L}$ of the configuration).
    Intermediate basis values follow $s_{k-1}=s_k^2/\rho_k$ from the input's
    actual scale; coefficient products select plaintext scales that reach the
    configured scale of their output level. The input polynomial domain is
    retained.

    Without ``prepared``, every scalar constant is encoded for this call,
    consuming stochastic-rounding samples, and ``keys`` supplies the
    relinearization key, either directly or through an ``EvaluationKeySet``,
    by default ``engine.keys``; degree-one polynomials need none. With
    ``prepared``, its polynomial, plan, output scale, plaintexts and selected
    keys are used: the call encodes nothing, consumes no stochastic-rounding
    samples and does not consult ``keys``. The input must have the level and
    scale of the ciphertext used for :func:`prepare`.
    """

    if prepared is not None:
        return _run(
            engine,
            ciphertext,
            prepared,
            prepared._relinearization_keys,
            prepare_materials=False,
        )
    selected = globals()["plan"](cast(Polynomial, p)) if plan is None else plan
    return _run(
        engine,
        ciphertext,
        PreparedPolynomial(cast(Polynomial, p), selected, output_scale),
        engine.keys if keys is None else keys,
        prepare_materials=True,
    )


__all__ = [
    "BalancedPowerPlan",
    "BinaryChebyshevPlan",
    "BlockedChebyshevPlan",
    "ChebyshevInterpolator",
    "EvenChebyshevPlan",
    "HornerPlan",
    "PatersonStockmeyerPlan",
    "Polynomial",
    "PreparedPolynomial",
    "RecursiveChebyshevPlan",
    "chebyshev_fit",
    "evaluate",
    "plan",
    "prepare",
]

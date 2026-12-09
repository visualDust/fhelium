r"""Bootstrap plans: component choices, chain placement and key requirements."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from fhelium.algorithms.linear import BsgsPlan, LinearTransform, radix2_dft
from fhelium.algorithms.linear._radix2 import _balanced_layer_groups
from fhelium.algorithms.polynomial import (
    BinaryChebyshevPlan,
    BlockedChebyshevPlan,
    ChebyshevInterpolator,
    EvenChebyshevPlan,
    RecursiveChebyshevPlan,
)
from fhelium.bootstrap._modulus_raise import Encapsulated
from fhelium.config.ckks import ModulusChain
from fhelium.bootstrap.periodic import CosineDoubleAngle, CosineExpansion
from fhelium.utils.rotation import decompose_signed_power_of_two_rotation
from fhelium.values import EvaluationKeyRequirements, RotationKey

Profile = Literal["7/44", "8/28", "8/28-s2c3", "3/30", "3/38"]
_PROFILES: dict[str, tuple[int, int, int, str]] = {
    "7/44": (7, 44, 2, "aggregate"),
    "3/30": (3, 30, 3, "aggregate"),
    "3/38": (3, 38, 3, "aggregate"),
    "8/28": (8, 28, 2, "independent"),
    "8/28-s2c3": (8, 28, 3, "independent"),
}

DEFAULT_INTERMEDIATE_WEIGHT = 48
"""Intermediate secret weight of the default :class:`Encapsulated` raise."""


@dataclass(frozen=True)
class BootstrapStage:
    """One step of a plan: its name, input and output Q bases and output scale."""

    name: str
    input_basis: tuple[int, ...]
    output_basis: tuple[int, ...]
    output_scale: float


@dataclass(frozen=True)
class BootstrapPlan:
    r"""Bootstrap composition for one CKKS configuration and message period.

    The message has period $n$ (``slots``) in the $S=N/2$ slots:
    $m_i=m_{i\bmod n}$, so its plaintext is a polynomial in $Y=X^{N/(2n)}$;
    $n=S$ is the full-slot case. The refresh evaluates, in order: modulus
    raise from ``source_basis`` to ``raise_basis``, both bases of ``chain``;
    for $n<S$, the SubSum $x\leftarrow x+\operatorname{Rot}_r(x)$ for each
    step $r$ of ``sub_sum_steps`` $=(n,2n,\ldots,S/2)$, which keeps the basis and maps the
    raised polynomial $a$ to $(S/n)\,a'$, where $a'$ keeps the coefficients
    of $a$ at powers of $Y$; CoeffsToSlots stages $C$ over $n$ slots; multiplication by the
    normalization factor $1/S$ ($S=N/2$; one rescale, or none when folded into the
    last stage and ``normalization_factor`` is one);
    real/imaginary split by conjugation; EvalMod ``eval_mod`` on each branch;
    merge with the monomial $X^{S}$; SlotsToCoeffs stages $T$ over $n$ slots. With
    $\Delta_0=$ ``input_scale``, source basis product $q_b$ and EvalMod bound
    $B$, the transforms carry the factors
    $\alpha_C=\Delta_0/(q_bD)$ and $\alpha_T=q_b/(2\Delta_0)$ where $D=B$ when
    input normalization is fused into $C$ and $1$ otherwise. If $a$ is the
    raised coefficient vector at scale $\Delta_0$,
    $w=\Delta_0C(a)/(Sq_b)$, $r_R=2\Re w$, $r_I=2\Im w$, and
    $\rho(r)=\sin(\pi r)/\pi$, the idealized result is
    $\alpha_TT(\rho(r_R)+i\rho(r_I))$. For $n<S$, $C$ and $T$ are the
    $n$-slot transforms ($T(C(x))=nx$) applied to each period, $a$ is
    replaced by the SubSum output $(S/n)a'$, and $1/S$ remains the complete
    normalization; the output again has period $n$. An input without period
    $n$ is refreshed as the average of its $S/n$ blocks
    $\frac{n}{S}\sum_j m_{i+jn}$. ``message_domain="real"`` evaluates only
    $r_R$ and reconstructs $z+\bar z$ after a modified first STC stage.

    The raised value satisfies $a=m+q_bI$ with integer overflow polynomial $I$;
    EvalMod requires $|I|+|m/q_b|\le B$. ``modulus_raise_bound`` reports the
    deterministic worst case of $|I|+1$ when the raise declares a secret
    weight.

    Plaintext constants are encoded so each multiplication from level
    $d$ reaches ``target_scales[d-1]``; the default schedule is
    $s_L=\Delta_L$, $s_d=\sqrt{\rho_d s_{d-1}}$. The plan holds no Tensor data
    and no Engine; :func:`fhelium.bootstrap.bootstrap` evaluates it.

    ``coeffs_to_slots_plan``, ``slots_to_coeffs_plan`` and ``eval_mod`` may be
    any objects following the linear-plan protocol of
    :mod:`fhelium.algorithms.linear` and the reduction protocol of
    :mod:`fhelium.bootstrap.periodic`. The plan reads their declared
    ``consumed_levels`` for chain placement and their rotation offsets and
    relinearization levels for key requirements; it calls their
    ``evaluate`` methods with one :class:`~fhelium.algorithms.Arithmetic`
    on ``target_scales``. :func:`fhelium.bootstrap.prepare` runs these calls
    once to record keys and encoded materials, and the prepared object
    repeats the same calls on the recorded entries.
    """

    chain: ModulusChain
    source_basis: tuple[int, ...]
    raise_basis: tuple[int, ...]
    input_scale: float
    coeffs_to_slots: tuple[LinearTransform, ...]
    coeffs_to_slots_plan: Any
    eval_mod: Any
    slots_to_coeffs: tuple[LinearTransform, ...]
    slots_to_coeffs_plan: Any
    target_scales: tuple[float, ...]
    normalization_factor: float = 1.0
    modulus_raise: Any = field(
        default_factory=lambda: Encapsulated(
            intermediate_weight=DEFAULT_INTERMEDIATE_WEIGHT
        )
    )
    message_domain: Literal["complex", "real"] = "complex"
    batch_branches: bool = True
    compress_diagonals: bool = True
    basis_conversion: Literal["exact", "crt", "normalized_crt"] = "exact"
    sub_sum_steps: tuple[int, ...] = ()

    @property
    def slots(self) -> int:
        """Message period $n$: the slot count of the transforms."""
        return self.coeffs_to_slots[0].slots

    @property
    def num_slots(self) -> int:
        """Ciphertext slot count $S=n\\,2^{|\\mathrm{sub\\_sum\\_steps}|}$."""
        return self.slots << len(self.sub_sum_steps)

    @property
    def cts_levels(self) -> int:
        return sum(
            self.coeffs_to_slots_plan.consumed_levels(stage)
            for stage in self.coeffs_to_slots
        )

    @property
    def stc_levels(self) -> int:
        return sum(
            self.slots_to_coeffs_plan.consumed_levels(stage)
            for stage in self.slots_to_coeffs
        )

    @property
    def normalization_levels(self) -> int:
        """Rescales of the separate $1/S$ multiplication (zero when folded)."""
        return int(self.normalization_factor != 1.0)

    @property
    def consumed_levels(self) -> int:
        """Rescales consumed after the modulus raise."""
        return (
            self.cts_levels
            + self.normalization_levels
            + self.eval_mod.consumed_levels
            + self.stc_levels
        )

    @property
    def _source_level(self) -> int:
        return self.chain.level(self.source_basis)

    @property
    def _raise_level(self) -> int:
        return self.chain.level(self.raise_basis)

    @property
    def _output_level(self) -> int:
        return self._raise_level - self.consumed_levels

    @property
    def output_basis(self) -> tuple[int, ...]:
        """Q basis of the refreshed ciphertext."""
        return self.chain[self._output_level]

    @property
    def refresh_window(self) -> int:
        """Rescales available between the output and the next bootstrap input."""
        return self._output_level - self._source_level

    @property
    def modulus_raise_bound(self) -> float | None:
        r"""Worst-case $|I|+1$ for the declared raise secret weight $h$: $(h+1)/2+1$.

        Typical coefficients of $I$ are of order $\sqrt{h}$; the worst case is
        reported next to ``eval_mod.input_bound`` for comparison.
        """
        weight = getattr(self.modulus_raise, "intermediate_weight", None)
        return None if weight is None else (weight + 1) / 2 + 1

    def stages(self) -> tuple[BootstrapStage, ...]:
        """Return each step's basis transition and output scale."""
        result = []
        level = self._raise_level
        result.append(
            BootstrapStage(
                "modulus_raise",
                self.source_basis,
                self.raise_basis,
                self.input_scale,
            )
        )
        for name, width in (
            ("coeffs_to_slots", self.cts_levels),
            ("normalize", self.normalization_levels),
            ("eval_mod", self.eval_mod.consumed_levels),
            ("slots_to_coeffs", self.stc_levels),
        ):
            result.append(
                BootstrapStage(
                    name,
                    self.chain[level],
                    self.chain[level - width],
                    self.target_scales[level - width],
                )
            )
            level -= width
        return tuple(result)

    @property
    def required_rotations(self) -> tuple[int, ...]:
        r"""Normalized signed $\operatorname{Rot}_r$ steps of SubSum and both transforms.

        A transform step is reduced modulo the period $n$ to $[-n/2,n/2)$,
        which rotates an $n$-periodic message identically.
        """
        steps = {
            RotationKey.normalize_step(step, ring_dimension=2 * self.num_slots)
            for step in self.sub_sum_steps
        }
        for stages, plan in (
            (self.coeffs_to_slots, self.coeffs_to_slots_plan),
            (self.slots_to_coeffs, self.slots_to_coeffs_plan),
        ):
            ring = 2 * stages[0].slots
            for stage in stages:
                steps.update(
                    RotationKey.normalize_step(step, ring_dimension=ring)
                    for step in plan.required_rotation_offsets(stage)
                    if step
                )
        return tuple(sorted(steps))

    def key_steps(self, strategy: str = "all_required") -> tuple[int, ...]:
        """Rotation steps provisioned by a key strategy.

        ``all_required`` stores one key per transform rotation;
        ``signed_power_of_two`` stores signed powers of two that compose them;
        ``signed_power_of_two_with_baby_steps`` adds direct BSGS baby keys.
        """
        if strategy == "all_required":
            return self.required_rotations
        if strategy not in {
            "signed_power_of_two",
            "signed_power_of_two_with_baby_steps",
        }:
            raise ValueError(f"Unknown rotation key strategy {strategy!r}")
        slots = self.num_slots
        steps = {
            digit
            for step in self.required_rotations
            for digit in decompose_signed_power_of_two_rotation(step, slots)
        }
        if strategy == "signed_power_of_two_with_baby_steps":
            for stages, plan in (
                (self.coeffs_to_slots, self.coeffs_to_slots_plan),
                (self.slots_to_coeffs, self.slots_to_coeffs_plan),
            ):
                babies = getattr(plan, "baby_rotation_offsets", None)
                if babies is not None:
                    for stage in stages:
                        steps.update(
                            RotationKey.normalize_step(
                                step, ring_dimension=2 * stage.slots
                            )
                            for step in babies(stage)
                        )
        steps.discard(0)
        return tuple(sorted(steps))

    def key_requirements(
        self, strategy: str = "all_required"
    ) -> EvaluationKeyRequirements:
        """Rotation, relinearization and conjugation keys of the plan and the Q bases on which the refresh uses them.

        Rotations are the steps of ``strategy`` (:meth:`key_steps`) on the input basis of each transform's baby and giant rotations; a custom transform evaluator without declared rotation levels uses the highest-level chain basis. Relinearization follows the levels that the modular reduction declares, or the highest-level chain basis, and conjugation the reduction input basis, plus the output basis for real messages. The encapsulation keys of the modulus raise are generated by :func:`fhelium.bootstrap.create_evaluation_keys` and are not listed.
        """
        from fhelium.bootstrap._keys import (
            _consumers,
            _declared_relinearization_levels,
        )

        bound = _Bound(None, self)
        consumers, reduction_start, _ = _consumers(bound, strategy)
        slots = self.num_slots
        rotations: dict[int, set[int]] = {}
        for level, offsets, _, direct in consumers:
            for offset in offsets:
                steps = (
                    (offset,)
                    if offset in direct
                    else decompose_signed_power_of_two_rotation(offset, slots)
                )
                for step in steps:
                    rotations.setdefault(
                        RotationKey.normalize_step(
                            step, ring_dimension=2 * slots
                        ),
                        set(),
                    ).add(len(self.chain) - 1 if level is None else level)
        relinearization = (
            _declared_relinearization_levels(bound, input_level=reduction_start)
            or (len(self.chain) - 1,)
            if self.eval_mod.requires_relinearization
            else ()
        )
        chain = self.chain
        return EvaluationKeyRequirements(
            rotations={
                step: frozenset(chain[d] for d in levels)
                for step, levels in rotations.items()
            },
            relinearization=frozenset(chain[d] for d in relinearization),
            conjugation=frozenset(
                chain[d]
                for d in (
                    (reduction_start, self._output_level)
                    if self.message_domain == "real"
                    else (reduction_start,)
                )
            ),
        )


def _default_target_scales(engine) -> tuple[float, ...]:
    parameters = engine.parameters
    chain = parameters.chain
    scales = [chain.scales[0]] * len(chain)
    for level in range(1, len(chain)):
        scales[level] = math.sqrt(
            parameters.rescale_divisor(chain[level]) * scales[level - 1]
        )
    return tuple(scales)


_ENCODING_BITS = 61


def _held_target_scales(
    engine,
    input_scale: float,
    cts_bounds: tuple[float, ...],
    eval_mod_end: int,
    output: int,
):
    r"""Scales that keep EvalMod near its product fixed point $s=\rho$.

    EvalMod follows $s_i=\sqrt{\rho_i s_{i-1}}$ from the output target $s_e=\rho_{e+1}$. CoeffsToSlots starts at the maximum level $L$ with ``input_scale``. A stage at level $i$ and diagonal bound $M_i$ selects $s_{i-1}=\min(s_c,2^{61}s_i/(\rho_iM_i))$, where $s_c$ is the EvalMod input target, keeping encoded integer coefficients below $2^{61}$. SlotsToCoeffs holds $s_e$ until its output level, where the default scale applies.
    """

    parameters = engine.parameters
    chain = parameters.chain
    top = len(chain) - 1
    cts_end = top - len(cts_bounds)
    scales = list(_default_target_scales(engine))
    scales[eval_mod_end] = float(
        parameters.rescale_divisor(chain[eval_mod_end + 1])
    )
    for level in range(eval_mod_end + 1, cts_end + 1):
        scales[level] = math.sqrt(
            float(parameters.rescale_divisor(chain[level])) * scales[level - 1]
        )
    scales[top] = input_scale
    for consumed, bound in enumerate(cts_bounds):
        level = top - consumed
        limit = math.ldexp(scales[level], _ENCODING_BITS) / (
            float(parameters.rescale_divisor(chain[level])) * bound
        )
        scales[level - 1] = min(scales[cts_end], limit)
    for level in range(eval_mod_end - 1, output, -1):
        scales[level] = scales[eval_mod_end]
    return tuple(scales)


def plan(
    engine,
    preset: Profile = "3/38",
    *,
    intermediate_weight: int | None = None,
    modulus_raise: Any = None,
    message_domain: Literal["complex", "real"] = "complex",
    eval_mod: Any = None,
    polynomial_plan: Any = None,
    coeffs_to_slots_plan: Any = None,
    slots_to_coeffs_plan: Any = None,
    giant_step_reduction: Literal["aggregate", "independent"] | None = None,
    product_implementation: str | None = None,
    product_chunk_size: int | None = 16,
    batch_branches: bool = True,
    compress_diagonals: bool = True,
    input_scale: float | None = None,
    target_scales: tuple[float, ...] | None = None,
    basis_conversion: Literal["exact", "crt", "normalized_crt"] | None = None,
    slots: int | None = None,
) -> BootstrapPlan:
    r"""Construct the default plan of a cosine EvalMod profile for ``engine``'s chain.

    The input is on the level-0 basis, and the raise targets the maximum level $L$. The output level is $L$ minus the plan's consumed levels. The default input scale is $\Delta_{\mathrm{in}}=\Delta_0 2^e$, where $\Delta_0$ is the level-0 default scale and $e=\max(0,\operatorname{round}(\log_2(q_b/\Delta_0)))$. The entry lift therefore puts $m\Delta_{\mathrm{in}}/q_b$ within a factor $\sqrt{2}$ of $m$, as on a chain whose terminal prime equals its default scale. Profiles name
    ``iterations/seed degree``: ``"7/44"`` ($B=1024$, two CTS and two
    STC stages, blocked seed evaluation), ``"8/28"`` and ``"8/28-s2c3"``
    (binary seed evaluation, independent giant-step quotients, two or three STC
    stages) and ``"3/30"`` ($B=32$, four CTS and three STC stages, even seed).
    ``"3/38"`` (default, $B=33$), which the ``-boot`` presets are built for, has four CTS stages with the normalization folded into
    the last, a degree-38 seed expanded analytically in Chebyshev form
    (:class:`~fhelium.bootstrap.periodic.CosineExpansion`) and evaluated by
    :class:`~fhelium.algorithms.polynomial.RecursiveChebyshevPlan`, three
    STC stages, ``basis_conversion="normalized_crt"``, ``input_scale`` equal to
    $\Delta_L$, and target scales that hold EvalMod near its product fixed
    point; it consumes 16 rescales. Other profiles use
    ``basis_conversion="exact"``. The raise is :class:`Encapsulated` with
    intermediate secret weight $h$ given by ``intermediate_weight``
    (default 48), which bounds the overflow polynomial by
    $|I|\le(h+1)/2$ for any main secret; the security of this
    construction depends on the sparse intermediate secret and its two
    published encapsulation keys. ``modulus_raise=Centered()`` raises under
    the main secret $s$ with $|I|\le(\lVert s\rVert_1+1)/2$ and needs no
    encapsulation keys; it suits a main secret whose weight keeps $|I|+1$
    within the profile's $B$, such as a sparse $s$, or ``"7/44"`` with
    $B=1024$. A uniform ternary $s$ gives coefficients of $I$ of order
    $\sqrt{N/18}$, which exceed $B=33$ at practical ring dimensions.
    ``product_implementation`` names the weighted-product implementation of
    the linear transforms; ``None`` selects the native kernel. The default
    ``product_chunk_size=16`` sets the terms per launch and takes effect only
    when the Triton implementation is named.
    ``slots`` declares the message period $n$, a power of two dividing
    ``engine.num_slots`` (default). The input must satisfy $m_i=m_{i\bmod n}$;
    the refresh prepends $\log_2(S/n)$ SubSum rotations on the raise target
    basis, keeps the CoeffsToSlots and SlotsToCoeffs stage counts and rescale
    consumption, and evaluates each stage over $n$ slots. The output has
    period $n$. An input without that period is refreshed as the average of
    its $S/n$ blocks of $n$ slots. Each period needs its own plan, and
    :func:`fhelium.bootstrap.create_evaluation_keys` adds only the keys
    missing from the supplied inventory.
    Keyword arguments replace individual choices; ``dataclasses.replace``
    on the result changes any field afterwards.
    """

    try:
        iterations, degree, inverse_stages, default_reduction = _PROFILES[
            preset
        ]
    except KeyError:
        raise ValueError(
            f"Unknown cosine bootstrap preset {preset!r}"
        ) from None
    parameters = engine.parameters
    num_slots = engine.num_slots
    period = num_slots if slots is None else slots
    if period <= 0 or period & (period - 1) or num_slots % period:
        raise ValueError(
            f"slots must be a power of two dividing {num_slots}, got {slots!r}"
        )
    log_period = period.bit_length() - 1
    sparse = period < num_slots
    folded = preset in {"3/30", "3/38"}
    if basis_conversion is None:
        basis_conversion = "normalized_crt" if preset == "3/38" else "exact"
    if intermediate_weight is not None:
        if modulus_raise is not None:
            raise ValueError(
                "intermediate_weight and modulus_raise are alternatives"
            )
        modulus_raise = Encapsulated(intermediate_weight=intermediate_weight)
    chain = parameters.chain
    source_basis = chain[0]
    structural = math.prod(parameters.moduli_of(source_basis))
    if input_scale is None:
        terminal: float = chain.scales[0]
        input_scale = (
            terminal
            if preset == "3/38"
            else terminal
            * 2.0 ** max(0, round(math.log2(structural / terminal)))
        )
    scale = float(input_scale)
    if eval_mod is None:
        if polynomial_plan is None:
            polynomial_plan = (
                RecursiveChebyshevPlan()
                if preset == "3/38"
                else EvenChebyshevPlan(BlockedChebyshevPlan(baby_step=8))
                if preset == "3/30"
                else BlockedChebyshevPlan(baby_step=8)
                if preset == "7/44"
                else BinaryChebyshevPlan(skip_near_zero=1e-15)
            )
        bound = {"3/30": 32, "3/38": 33}.get(preset, 1024)
        eval_mod = CosineDoubleAngle(
            input_bound=bound,
            seed_shift=-1 / (2 * bound) if folded else 0.0,
            double_angle_iterations=iterations,
            approximator=CosineExpansion(degree)
            if preset == "3/38"
            else ChebyshevInterpolator(degree=degree),
            polynomial_plan=polynomial_plan,
            fuse_input_normalization=True,
            retain_ntt=True,
        )
    common: dict[str, Any] = {
        "baby_step": 16,
        "hoist_baby_rotations": True,
        "giant_step_reduction": giant_step_reduction or default_reduction,
        "product_implementation": product_implementation,
        "product_chunk_size": product_chunk_size,
    }
    if coeffs_to_slots_plan is None:
        forward_steps = {"coeffs_to_slots_stage_0": 2048}
        schedule = "auto"
        if sparse:
            # Stage i spans layers [start, start+w) from the top stride down.
            forward_steps = {}
            remaining = log_period
            for index, width in enumerate(
                _balanced_layer_groups(log_period, 4 if folded else 2)
            ):
                remaining -= width
                forward_steps[f"coeffs_to_slots_stage_{index}"] = 1 << (
                    remaining + (width + int(index != 0) + 1) // 2
                )
            schedule = "group_major" if folded else "auto"
        elif folded:
            remaining = parameters.ring.logN - 1
            forward_steps = {}
            for index, width in enumerate(_balanced_layer_groups(remaining, 4)):
                remaining -= width
                span = width + int(index != 0)
                forward_steps[f"coeffs_to_slots_stage_{index}"] = 1 << (
                    remaining + (span + 1) // 2
                )
            schedule = "group_major"
        coeffs_to_slots_plan = BsgsPlan(
            **common,
            baby_steps_by_transform=forward_steps,
            rotation_schedule=schedule,
        )
    if slots_to_coeffs_plan is None:
        if sparse:
            # Stage i spans layers [start, start+w); the last one wraps
            # modulo n and has 2^w rather than 2^(w+1)-1 diagonals.
            inverse_steps = {}
            start = 0
            groups = _balanced_layer_groups(log_period, inverse_stages)
            for index, width in enumerate(groups):
                last = index == len(groups) - 1
                inverse_steps[f"slots_to_coeffs_stage_{index}"] = 1 << (
                    start + (width if last else width + 1) // 2
                )
                start += width
        else:
            inverse_steps = (
                {"slots_to_coeffs_stage_1": 4096}
                if inverse_stages == 2
                else {
                    "slots_to_coeffs_stage_0": 8,
                    "slots_to_coeffs_stage_1": 256,
                    "slots_to_coeffs_stage_2": 4096,
                }
            )
        slots_to_coeffs_plan = BsgsPlan(
            **common, baby_steps_by_transform=inverse_steps
        )
    cts = radix2_dft(
        period,
        direction="coeffs_to_slots",
        stages=4 if folded else 2,
        scale=scale / structural / eval_mod.fused_input_divisor,
        scale_stage=-1 if folded else None,
    )
    # 1/n of the n-slot inverse times n/S of the SubSum gain.
    normalization = 1.0 / num_slots
    if folded:
        last = cts[-1]
        cts = (
            *cts[:-1],
            replace(
                last,
                diagonals={
                    k: np.asarray(v) / num_slots
                    for k, v in last.diagonals.items()
                },
            ),
        )
        normalization = 1.0
    stc = radix2_dft(
        period,
        direction="slots_to_coeffs",
        stages=inverse_stages,
        scale=structural / (2.0 * scale),
    )
    if message_domain == "real":
        # T(Ha) with H[0]=1/2 keeps the constant coefficient once in z+conj(z).
        mask = np.ones(period)
        mask[0] = 0.5
        first = stc[0]
        stc = (
            replace(
                first,
                diagonals={
                    k: np.asarray(d) * np.roll(mask, k)
                    for k, d in first.diagonals.items()
                },
            ),
            *stc[1:],
        )
    result = BootstrapPlan(
        chain=chain,
        source_basis=source_basis,
        raise_basis=chain[-1],
        input_scale=scale,
        coeffs_to_slots=cts,
        coeffs_to_slots_plan=coeffs_to_slots_plan,
        eval_mod=eval_mod,
        slots_to_coeffs=stc,
        slots_to_coeffs_plan=slots_to_coeffs_plan,
        target_scales=(
            _default_target_scales(engine)
            if target_scales is None
            else tuple(float(x) for x in target_scales)
        ),
        normalization_factor=normalization,
        modulus_raise=(
            Encapsulated(intermediate_weight=DEFAULT_INTERMEDIATE_WEIGHT)
            if modulus_raise is None
            else modulus_raise
        ),
        message_domain=message_domain,
        batch_branches=batch_branches,
        compress_diagonals=compress_diagonals,
        basis_conversion=basis_conversion,
        sub_sum_steps=tuple(
            period << j for j in range((num_slots // period).bit_length() - 1)
        ),
    )
    if result.consumed_levels >= len(chain):
        raise ValueError(
            f"Bootstrap consumes {result.consumed_levels} rescales but the chain "
            f"provides {len(chain) - 1}"
        )
    if preset == "3/38" and target_scales is None:
        bounds = tuple(
            max(float(np.abs(d).max()) for d in stage.diagonals.values())
            for stage in cts
        )
        result = replace(
            result,
            target_scales=_held_target_scales(
                engine,
                scale,
                bounds,
                len(chain) - 1 - len(cts) - eval_mod.consumed_levels,
                result._output_level,
            ),
        )
    return result


@dataclass(frozen=True)
class _Bound:
    """Engine-bound view used by key derivation and core execution."""

    engine: Any
    plan: BootstrapPlan

    def __getattr__(self, name: str) -> Any:
        plan = object.__getattribute__(self, "plan")
        alias = {
            "coeffs_to_slots_evaluator": "coeffs_to_slots_plan",
            "slots_to_coeffs_evaluator": "slots_to_coeffs_plan",
            "modular_reduction": "eval_mod",
        }.get(name, name)
        if name == "requires_relinearization":
            return plan.eval_mod.requires_relinearization
        return getattr(plan, alias)


__all__ = ["BootstrapPlan", "BootstrapStage", "plan"]

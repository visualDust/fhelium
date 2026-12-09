r"""CKKS bootstrapping of full-slot and periodic (sparse-slot) messages composed from ordinary Eager operations.

:func:`plan` returns a :class:`BootstrapPlan` holding every component choice
(modulus raise, SubSum, CoeffsToSlots, EvalMod, SlotsToCoeffs) and its chain
placement for a message period $n$ (``slots``) dividing the $S=N/2$ slots;
$n<S$ refreshes messages with $m_i=m_{i\bmod n}$ in $\log_2(S/n)$
additional rotations and the same rescales.
:func:`create_evaluation_keys` provisions the keys the plan requires,
:func:`bootstrap` refreshes a ciphertext, and :func:`prepare` returns a
caller-owned :class:`PreparedBootstrap` for repeated execution and capture.
Key arguments default to ``engine.keys``.
The step functions (:func:`modulus_raise`, :func:`sub_sum`, :func:`coeffs_to_slots`,
:func:`split_real_imag`, :func:`eval_mod`, :func:`merge_real_imag`,
:func:`slots_to_coeffs`) evaluate one step each for custom compositions.
"""

from __future__ import annotations

import torch

from fhelium.bootstrap import periodic
from fhelium.bootstrap._core import (
    PreparedBootstrap,
    _CoreAlgorithm,
    _CoreMaterials,
    _entry,
)
from fhelium.bootstrap._modulus_raise import Centered, Encapsulated
from fhelium.bootstrap._plan import BootstrapPlan, BootstrapStage, _Bound, plan
from fhelium.runtime.signature import ValueSignature


def create_evaluation_keys(
    engine,
    plan: BootstrapPlan,
    secret_key,
    *,
    into=None,
    rotation_key_strategy: str = "all_required",
    device=None,
):
    """Add the keys required by ``plan`` to an inventory and return it.

    ``into`` defaults to ``engine.keys``. Rotation keys follow ``rotation_key_strategy`` (see
    :meth:`BootstrapPlan.key_steps`); keys already present in ``into`` with a
    compatible layout are reused. Relinearization and conjugation keys are
    added when missing. An :class:`Encapsulated` raise also adds its low and
    return key-switch keys, sampling the intermediate secret internally, unless
    ``into`` already holds a pair for the plan's source basis and device, so
    plans of different periods share one pair.
    """

    from fhelium.bootstrap._keys import _create_evaluation_keys

    inventory = _create_evaluation_keys(
        _Bound(engine, plan),
        secret_key,
        into=engine.keys if into is None else into,
        rotation_key_strategy=rotation_key_strategy,
        device=device,
    )
    if isinstance(plan.modulus_raise, Encapsulated):
        from fhelium.bootstrap._encapsulation import (
            _add_encapsulation_keys,
            _matching_keys,
        )

        selected = torch.device(secret_key.device if device is None else device)
        if selected.type == "cuda" and selected.index is None:
            selected = torch.device("cuda", torch.cuda.current_device())
        if not all(_matching_keys(engine, plan, inventory, selected).values()):
            _add_encapsulation_keys(
                engine, plan, secret_key, inventory, device=device
            )
    return inventory


def prepare(
    engine, plan: BootstrapPlan, like, *, keys=None
) -> PreparedBootstrap:
    """Encode the plan's constants and diagonals and select its keys once.

    Keys are selected from ``keys``, by default ``engine.keys``. ``like`` fixes the input state (Q basis, scale, components, limb and ring extents, dtype, device); inputs of any batch shape in that state share the prepared object. Preparation refreshes ``like`` once and discards the output. Call before CUDA Graph capture.
    """

    if like.device.type == "cuda":
        with torch.cuda.device(like.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Prepare a bootstrap before CUDA Graph capture"
                )
    algorithm = _CoreAlgorithm(engine, plan)
    materials = _CoreMaterials()
    signature = ValueSignature.from_value(like)
    coordinate, _ = _entry(engine, plan, like)
    algorithm.evaluate(
        coordinate, engine.keys if keys is None else keys, materials
    )
    del coordinate
    return PreparedBootstrap(algorithm, materials, signature, like.device)


def bootstrap(
    engine,
    ciphertext,
    plan: BootstrapPlan | None = None,
    *,
    keys=None,
    prepared=None,
):
    r"""Refresh a coefficient-domain ciphertext on a chain basis no later than ``plan.source_basis``.

    An input earlier on the chain first reaches the source basis with
    ``mod_switch``. The source-basis value $(c,\Delta_b)$ is evaluated
    in coordinates of scale $\Delta_0=$ ``plan.input_scale``; the output on
    ``plan.output_basis`` records actual scale $s_{out}\Delta_b/\Delta_0$ so
    that it represents the input message. With ``prepared``, its materials are
    used and ``plan``/``keys`` are not consulted; otherwise constants and
    diagonals are encoded and keys selected from ``keys`` (default
    ``engine.keys``) for this call.
    """

    if prepared is not None:
        return prepared(ciphertext)
    if plan is None:
        raise TypeError("bootstrap requires a plan or prepared materials")
    algorithm = _CoreAlgorithm(engine, plan)
    coordinate, ratio = _entry(engine, plan, ciphertext)
    output = algorithm.evaluate(
        coordinate, engine.keys if keys is None else keys, _CoreMaterials()
    )
    return engine.reinterpret_at_scale(output, output.scale * ratio)


def _step(engine, plan):
    algorithm = _CoreAlgorithm(engine, plan)
    materials = _CoreMaterials()
    return algorithm, materials, algorithm.arithmetic(materials)


def modulus_raise(engine, ciphertext, plan: BootstrapPlan, *, keys=None):
    """Raise a source-basis ciphertext to ``plan.raise_basis``."""
    return plan.modulus_raise._raise(
        engine,
        ciphertext,
        plan=plan,
        basis=plan.raise_basis,
        keys=engine.keys if keys is None else keys,
    )


def sub_sum(engine, ciphertext, plan: BootstrapPlan, *, keys=None):
    r"""Return $\sum_{j<S/n}\operatorname{Rot}_{jn}(c)$ for a raised ciphertext; the basis and scale are preserved and $n=S$ returns ``ciphertext``."""
    if not plan.sub_sum_steps:
        return ciphertext
    algorithm, materials, ops = _step(engine, plan)
    return algorithm.sub_sum(
        ops, ciphertext, engine.keys if keys is None else keys, materials, True
    )


def coeffs_to_slots(engine, ciphertext, plan: BootstrapPlan, *, keys=None):
    r"""Apply $\alpha_C C$ and the $1/S$ normalization to a raised ciphertext."""
    algorithm, materials, ops = _step(engine, plan)
    return algorithm.coeffs_to_slots(
        ops, ciphertext, engine.keys if keys is None else keys, materials, True
    )


def split_real_imag(engine, ciphertext, plan: BootstrapPlan, *, keys=None):
    r"""Return $(z+\bar z, X^{3S}(z-\bar z))$; the second item is ``None`` for real messages.

    Multiplication by $X^{3S}$ maps the imaginary branch $2i\Im z$ to the real
    slot vector $2\Im z$. Basis and scale are preserved.
    """
    algorithm, materials, ops = _step(engine, plan)
    return algorithm.split(
        ops, ciphertext, engine.keys if keys is None else keys, materials, True
    )


def eval_mod(engine, real, imaginary, plan: BootstrapPlan, *, keys=None):
    """Apply ``plan.eval_mod`` to one or both branches (batched when ``plan.batch_branches``)."""
    algorithm, materials, ops = _step(engine, plan)
    return algorithm.eval_mod(
        ops,
        real,
        imaginary,
        engine.keys if keys is None else keys,
        materials,
        True,
    )


def merge_real_imag(engine, real, imaginary, plan: BootstrapPlan):
    r"""Return $r+X^{S}i$ after aligning the branch levels."""
    algorithm, _, ops = _step(engine, plan)
    return algorithm.merge(ops, real, imaginary)


def slots_to_coeffs(engine, ciphertext, plan: BootstrapPlan, *, keys=None):
    r"""Apply $\alpha_T T$ (and the real-message reconstruction $z+\bar z$)."""
    algorithm, materials, ops = _step(engine, plan)
    return algorithm.slots_to_coeffs(
        ops, ciphertext, engine.keys if keys is None else keys, materials, True
    )


__all__ = [
    "BootstrapPlan",
    "BootstrapStage",
    "Centered",
    "Encapsulated",
    "PreparedBootstrap",
    "bootstrap",
    "coeffs_to_slots",
    "create_evaluation_keys",
    "eval_mod",
    "merge_real_imag",
    "modulus_raise",
    "periodic",
    "plan",
    "prepare",
    "slots_to_coeffs",
    "split_real_imag",
    "sub_sum",
]

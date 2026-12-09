r"""Ciphertext operators with managed relinearization, rescaling and scale alignment.

The operators of :class:`~fhelium.values.Ciphertext` (``+``, ``-``, ``*``,
unary ``-``, :meth:`~fhelium.values.Ciphertext.roll`,
:meth:`~fhelium.values.Ciphertext.sum` and ``torch.roll``/``torch.sum``) act
on slot vectors with PyTorch semantics and run through the Engine that
produced the operand. Their results are *managed*: this module decides where
relinearization, rescaling and basis or scale alignment happen.

A managed result may hold a *pending* state: an unrescaled product, possibly
with three components in the NTT domain. A pending value reports the scale
and Q rows it has after its pending steps; any other access to its
fields applies them in place (:func:`materialize`), so explicit Engine
methods, decryption and serialization see an ordinary two-component
coefficient-domain ciphertext. Managed operands lie on bases of the Engine's
modulus chain, and a rescale moves to the next chain basis. Operations run the
following CKKS steps, with $B$ the operand basis and $\Delta_B$ the chain's
default scale of $B$:

- ``a * b`` on ciphertexts: both operands are materialized, the operand
  earlier on the chain is ModSwitched to the basis of the other, and both are
  transformed to the NTT domain and multiplied; the three-component product
  is pending and has scale $s_a s_b$.
- ``a * t`` on a Tensor: ``t`` is encoded on $B$ at scale $\Delta_B$
  and multiplied in the NTT domain; ``a * x`` on a float multiplies by
  $\operatorname{RandRound}(x\Delta_B)$. Both products are pending.
- ``a * k`` on an int multiplies every residue by $k$ in any state.
- ``-a`` negates in any state.
- ``a + b`` and ``a - b`` on ciphertexts add directly when both have the same
  component count, pending state, basis and scale; otherwise both are
  materialized and aligned first.
- ``a + t`` and ``a + x`` materialize ``a`` and add ``t`` encoded, or ``x``
  rounded, at the actual scale of ``a``; ``a - t`` is $-(-a+t)$ and
  ``t - a`` is $-a+t$, so that ``t`` is encoded as given.
- ``roll`` and ``sum`` relinearize a three-component value and keep a pending
  rescale; ``sum`` adds $\log_2 S$ rotations by $1,2,\ldots,S/2$ for $S$ slots
  and leaves the total in every slot.

Materialization relinearizes a three-component value with the fused rescale
or rescales a two-component value with nearest rounding. The compiler's
placement pass implements the same sequence, so a compiled function and its
Eager execution produce equal ciphertexts for operations that draw no
stochastic-rounding samples; encodings of a public Tensor that a compiled
function prepares once draw their samples at preparation. The default
pipeline also rewrites $\operatorname{roll}(a,k) \pm \operatorname{roll}(b,k)$
as $\operatorname{roll}(a \pm b,k)$; such a result uses one key switch fewer
than Eager and differs from it, usually with lower noise.
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import TYPE_CHECKING, Any, cast

import torch

from fhelium import knobs
from fhelium.errors import ScaleMismatchError
from fhelium.ir.ckks_state import quotient_scale
from fhelium.values import Ciphertext, RotationKey

if TYPE_CHECKING:
    from fhelium.eager import Engine


class Pending:
    """The unapplied state of a managed value and the fields it has once applied."""

    __slots__ = ("raw", "scale", "prime_ids")

    def __init__(self, engine: Engine, raw: Ciphertext) -> None:
        parameters = engine.parameters
        self.raw = raw
        self.prime_ids = parameters.chain.next(raw.prime_ids)
        self.scale = quotient_scale(
            raw.scale, parameters.rescale_divisor(raw.prime_ids)
        )


def _engine(*values: object) -> Engine:
    engine = None
    for value in values:
        if isinstance(value, Ciphertext):
            other = value._engine
            if other is None:
                raise ValueError(
                    "This Ciphertext has no Engine; bind it with "
                    "engine.attach(ciphertext) before using operators"
                )
            if engine is not None and other is not engine:
                raise ValueError(
                    "Operator operands belong to different Engines"
                )
            engine = other
    return cast("Engine", engine)


def _managed(engine: Engine, raw: Ciphertext, pending: bool) -> Ciphertext:
    if not pending:
        raw._engine = engine
        return raw
    result: Ciphertext = object.__new__(Ciphertext)
    result._pending = Pending(engine, raw)
    result._engine = engine
    return result


def _raw(value: Ciphertext) -> tuple[Ciphertext, bool]:
    """The stored state of ``value`` and whether a rescale is pending."""

    pending = value.__dict__.get("_pending")
    if pending is not None:
        return pending.raw, True
    return value, False


def _ordinary(engine: Engine, value: Ciphertext) -> Ciphertext:
    """A two-component coefficient-domain Q value for a written operand."""

    if value.component_count == 3:
        value = engine.relinearize(value)
    if value.polynomial_domain == "ntt":
        value = engine.ntt_domain_to_coefficient_domain(value)
    return value


def materialize(value: Ciphertext) -> Ciphertext:
    """Apply the pending relinearization and rescale of ``value`` in place and return it."""

    pending = value.__dict__.get("_pending")
    if pending is None:
        return value
    engine = cast("Engine", value._engine)
    raw = pending.raw
    if raw.component_count == 3:
        applied = engine.relinearize(raw, rescale=True)
    else:
        applied = engine.rescale(raw)
    fields = vars(value)
    del fields["_pending"]
    for name in (
        "data",
        "scale",
        "prime_ids",
        "polynomial_domain",
        "modulus_basis",
        "residue_representation",
    ):
        fields[name] = getattr(applied, name)
    return value


def _full(engine: Engine, value: Ciphertext) -> Ciphertext:
    if value.__dict__.get("_pending") is not None:
        return materialize(value)
    return _ordinary(engine, value)


def _relinearized(engine: Engine, value: Ciphertext) -> tuple[Ciphertext, bool]:
    """The stored state of ``value`` with two components; a pending value is updated in place."""

    raw, pending = _raw(value)
    if not pending:
        return _ordinary(engine, raw), False
    if raw.component_count == 3:
        raw = engine.relinearize(raw)
        vars(value)["_pending"].raw = raw
    return raw, True


def _mod_switch_scale(engine: Engine, value: Ciphertext, target: int) -> float:
    basis = engine.parameters.chain[target]
    if set(basis) <= set(value.prime_ids):
        return value.scale
    return engine.parameters.chain.scales[target]


def align(
    engine: Engine, lhs: Ciphertext, rhs: Ciphertext
) -> tuple[Ciphertext, Ciphertext]:
    r"""Bring two materialized operands to one chain basis and actual scale.

    The operand at the higher level (``lhs`` at equal levels) moves to the other's level $t$ and scale $S$. A ModSwitch suffices when it reaches $S$. Otherwise the operand moves to level $t+1$ when needed, is multiplied by $k=\operatorname{round}(S\rho/s)$ for its actual scale $s$ and the rescale ratio of $B_{t+1}\to B_t$, and is rescaled; the result records $S$. At equal levels with different scales, $t$ is one level lower and the other operand is ModSwitched there first.
    """

    chain = engine.parameters.chain
    lhs_level, rhs_level = (
        chain.level(lhs.prime_ids),
        chain.level(rhs.prime_ids),
    )
    if lhs_level == rhs_level and lhs.scale == rhs.scale:
        return lhs, rhs
    swapped = rhs_level > lhs_level
    low, high = (rhs, lhs) if swapped else (lhs, rhs)
    low_level, high_level = (
        (rhs_level, lhs_level) if swapped else (lhs_level, rhs_level)
    )
    parameters = engine.parameters
    if low_level > high_level:
        target = high_level
        if _mod_switch_scale(engine, low, target) == high.scale:
            low = engine.mod_switch(low, chain[target])
            return (high, low) if swapped else (low, high)
    else:
        target = high_level - 1
        if target < 0:
            raise ScaleMismatchError(
                operation="align",
                lhs_name="lhs",
                lhs_scale=lhs.scale,
                rhs_name="rhs",
                rhs_scale=rhs.scale,
            )
        high = engine.mod_switch(high, chain[target])
    if target + 1 < low_level:
        low = engine.mod_switch(low, chain[target + 1])
    multiplier = round(
        Fraction(high.scale)
        * parameters.transition_ratio(chain[target + 1], chain[target])
        / Fraction(low.scale)
    )
    if multiplier < 1:
        raise ScaleMismatchError(
            operation="align",
            lhs_name="lhs",
            lhs_scale=lhs.scale,
            rhs_name="rhs",
            rhs_scale=rhs.scale,
        )
    low = engine.rescale(engine.multiply_integer_scalar(low, multiplier))
    low.scale = high.scale
    return (high, low) if swapped else (low, high)


# ---------------------------------------------------------------------------
# Shadow execution
# ---------------------------------------------------------------------------


def _shadow(engine: Engine, value: object) -> object:
    if not isinstance(value, Ciphertext):
        return value
    shadow = value.__dict__.get("_shadow")
    if shadow is None:
        shadow = _decrypt_copy(engine, value)
        value._shadow = shadow
    return shadow


def _decrypt_copy(engine: Engine, value: Ciphertext) -> torch.Tensor:
    raw, pending = _raw(value)
    if pending:
        raw = (
            engine.relinearize(raw, rescale=True)
            if raw.component_count == 3
            else engine.rescale(raw)
        )
    return engine.decrypt_message(raw)


def _shadowed(name: str, function, *operands: object, **options: object):
    result = function(*operands, **options)
    engine = _engine(*operands)
    from fhelium.testing import _record

    reference = _reference(
        name, [_shadow(engine, operand) for operand in operands], options
    )
    result._shadow = reference
    _record(name, result, reference, _decrypt_copy(engine, result))
    return result


def _reference(name: str, operands: list[Any], options: dict) -> torch.Tensor:
    lhs = operands[0]
    if name == "add":
        return lhs + operands[1]
    if name == "subtract":
        return lhs - operands[1]
    if name == "rsubtract":
        return operands[1] - lhs
    if name == "multiply":
        return lhs * operands[1]
    if name == "negate":
        return -lhs
    if name == "roll":
        return torch.roll(lhs, cast(int, options["shifts"]), -1)
    return lhs.sum(-1, keepdim=True).expand_as(lhs)


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


def _public_tensor(value: object) -> bool:
    return isinstance(value, torch.Tensor)


def add(lhs: Ciphertext, rhs: object) -> Ciphertext:
    if knobs.shadow:
        return _shadowed("add", _add, lhs, rhs)
    return _add(lhs, rhs)


def subtract(lhs: Ciphertext, rhs: object) -> Ciphertext:
    if knobs.shadow:
        return _shadowed("subtract", _subtract, lhs, rhs)
    return _subtract(lhs, rhs)


def rsubtract(value: Ciphertext, other: object) -> Ciphertext:
    """``other - value`` for a public ``other``."""

    if knobs.shadow:
        return _shadowed("rsubtract", _rsubtract, value, other)
    return _rsubtract(value, other)


def multiply(lhs: Ciphertext, rhs: object) -> Ciphertext:
    if knobs.shadow:
        return _shadowed("multiply", _multiply, lhs, rhs)
    return _multiply(lhs, rhs)


def negate(value: Ciphertext) -> Ciphertext:
    if knobs.shadow:
        return _shadowed("negate", _negate, value)
    return _negate(value)


def roll(value: Ciphertext, shifts: int) -> Ciphertext:
    if knobs.shadow:
        return _shadowed("roll", _roll, value, shifts=shifts)
    return _roll(value, shifts=shifts)


def slot_sum(value: Ciphertext) -> Ciphertext:
    if knobs.shadow:
        return _shadowed("sum", _sum, value)
    return _sum(value)


def _add(
    lhs: Ciphertext, rhs: object, *, negate_rhs: bool = False
) -> Ciphertext:
    engine = _engine(lhs, rhs)
    if isinstance(rhs, Ciphertext):
        a, pending_a = _raw(lhs)
        b, pending_b = _raw(rhs)
        if not (
            pending_a == pending_b
            and a.component_count == b.component_count
            and a.prime_ids == b.prime_ids
            and a.scale == b.scale
            and a.polynomial_domain == b.polynomial_domain
        ):
            a, b = align(engine, _full(engine, lhs), _full(engine, rhs))
            pending_a = False
        combined = engine.subtract(a, b) if negate_rhs else engine.add(a, b)
        return _managed(engine, combined, pending_a)
    a = _full(engine, lhs)
    if _public_tensor(rhs):
        # x - t is evaluated as -(-x + t), so that t is encoded as given.
        if negate_rhs:
            a = engine.negate(a)
        plaintext = engine.prepare_plaintext_for_addition(
            engine.encode(cast(torch.Tensor, rhs), basis=a, scale=a.scale)
        )
        total = engine.add_plaintext(a, plaintext)
        if negate_rhs:
            total = engine.negate(total)
        return _managed(engine, total, False)
    scalar = cast(float, rhs)
    return _managed(
        engine,
        engine.add_scalar(
            a, -scalar if negate_rhs else scalar, scalar_scale=a.scale
        ),
        False,
    )


def _subtract(lhs: Ciphertext, rhs: object) -> Ciphertext:
    return _add(lhs, rhs, negate_rhs=True)


def _rsubtract(value: Ciphertext, other: object) -> Ciphertext:
    return _add(_negate(value), other)


def _negate(value: Ciphertext) -> Ciphertext:
    engine = _engine(value)
    raw, pending = _raw(value)
    return _managed(engine, engine.negate(raw), pending)


def _multiply(lhs: Ciphertext, rhs: object) -> Ciphertext:
    engine = _engine(lhs, rhs)
    if isinstance(rhs, Ciphertext):
        a, b = _full(engine, lhs), _full(engine, rhs)
        chain = engine.parameters.chain
        a_level, b_level = (
            chain.level(a.prime_ids),
            chain.level(b.prime_ids),
        )
        if a_level > b_level:
            a = engine.mod_switch(a, b.prime_ids)
        elif b_level > a_level:
            b = engine.mod_switch(b, a.prime_ids)
        a_ntt = engine.coefficient_domain_to_ntt_domain(a)
        b_ntt = (
            a_ntt if rhs is lhs else engine.coefficient_domain_to_ntt_domain(b)
        )
        return _managed(engine, engine.multiply(a_ntt, b_ntt), True)
    if isinstance(rhs, int) and not isinstance(rhs, bool):
        raw, pending = _raw(lhs)
        return _managed(
            engine, engine.multiply_integer_scalar(raw, rhs), pending
        )
    a = _full(engine, lhs)
    scale = engine.parameters.chain.scale(a.prime_ids)
    if _public_tensor(rhs):
        plaintext = engine.prepare_plaintext_for_multiplication(
            engine.encode(cast(torch.Tensor, rhs), basis=a, scale=scale)
        )
        product = engine.ntt_domain_to_coefficient_domain(
            engine.multiply_plaintext(
                engine.coefficient_domain_to_ntt_domain(a), plaintext
            )
        )
        return _managed(engine, product, True)
    return _managed(
        engine,
        engine._multiply_scalar(a, cast(float, rhs), scalar_scale=scale),
        True,
    )


def _rotation_key(engine: Engine, value: Ciphertext, step: int) -> RotationKey:
    return cast(
        RotationKey,
        engine._evaluation_key(
            RotationKey, step, value.prime_ids, value.device
        ),
    )


def _roll(value: Ciphertext, *, shifts: int) -> Ciphertext:
    engine = _engine(value)
    step = RotationKey.normalize_step(
        int(shifts), ring_dimension=engine.ring_dimension
    )
    if step == 0:
        return value
    raw, pending = _relinearized(engine, value)
    return _managed(
        engine,
        engine.rotate_with_key(raw, _rotation_key(engine, raw, step)),
        pending,
    )


def _sum(value: Ciphertext) -> Ciphertext:
    engine = _engine(value)
    raw, pending = _relinearized(engine, value)
    total = raw
    for exponent in range(int(math.log2(engine.num_slots))):
        step = RotationKey.normalize_step(
            1 << exponent, ring_dimension=engine.ring_dimension
        )
        total = engine.add(
            total,
            engine.rotate_with_key(total, _rotation_key(engine, total, step)),
        )
    return _managed(engine, total, pending)


__all__ = [
    "Pending",
    "add",
    "align",
    "materialize",
    "multiply",
    "negate",
    "roll",
    "rsubtract",
    "slot_sum",
    "subtract",
]

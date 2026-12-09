r"""Encrypted evaluators for power-basis polynomials."""

from __future__ import annotations

from collections.abc import Mapping

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fhelium.values import EvaluationKeySet, Ciphertext, RelinearizationKey
from fhelium.algorithms._arithmetic import Arithmetic
from fhelium.algorithms.polynomial._evaluation import (
    _inventory,
    _validate_encrypted_evaluation,
)
from fhelium.algorithms.polynomial._approximation import (
    Polynomial,
)

if TYPE_CHECKING:
    pass


@dataclass(frozen=True)
class BalancedPowerPlan:
    r"""Evaluate a power series through a shared balanced product tree.

    To construct $x^n$, the evaluator recursively multiplies
    $x^{\lfloor n/2\rfloor}$ by $x^{\lceil n/2\rceil}$. Every exponent is
    cached for one call, so terms share intermediate ciphertexts. Terms are
    level-aligned using a basis scale recurrence anchored at the input.
    Each active coefficient multiplication
    consumes one final level.

    `evaluate` consumes a two-component coefficient-domain, standard-RNS Q
    ciphertext representing the basis coordinate $x$. Its dense payload axes
    are `[component, *batch, limb, coefficient]`; all batch members share level,
    scale, and `prime_ids`. The method is functional. Each ciphertext
    product converts operands to NTT/Montgomery form, multiplies to three
    components, relinearizes back to two coefficient-domain standard
    components, and rescales by the complete Q group product while retaining
    actual scale. The final result is coefficient-domain
    standard RNS over Q at `arithmetic.level(ciphertext) - consumed_levels(polynomial)`,
    with the corresponding `prime_ids`, unchanged batch shape, two components,
    and the coefficient-product target scale.
    """

    skip_near_zero: float = 0.0

    def _schedule(
        self, polynomial: Polynomial
    ) -> tuple[dict[int, int], dict[str, int]]:
        """Return multiplying operations executed by :meth:`evaluate`.

        Coefficient multiplication counts only active nonconstant terms.
        Alignment multiplication counts every multiply-by-one consumed_levels advance,
        including advances used inside the shared power tree and before term
        addition. Additions and plaintext encoding are not multiplications.
        """

        if polynomial.basis != 'power':
            raise ValueError('BalancedPowerPlan requires power basis')
        degrees = [
            index
            for index, coefficient in enumerate(polynomial.coefficients)
            if index and abs(coefficient) > self.skip_near_zero
        ]
        if not degrees:
            return {1: 0}, _inventory(
                ciphertext_multiplications=0,
                coefficient_multiplications=1,
                alignment_multiplications=0,
            )

        ciphertext_multiplications = 0
        alignment_multiplications = 0
        power_consumed_levels: dict[int, int] = {1: 0}

        def power_cost(exponent: int) -> int:
            nonlocal ciphertext_multiplications, alignment_multiplications
            cached = power_consumed_levels.get(exponent)
            if cached is not None:
                return cached
            left = power_cost(exponent // 2)
            right = power_cost(exponent - exponent // 2)
            alignment_multiplications += abs(left - right)
            consumed_levels = max(left, right) + 1
            ciphertext_multiplications += 1
            power_consumed_levels[exponent] = consumed_levels
            return consumed_levels

        result_consumed_levels: int | None = None
        for degree in degrees:
            term_consumed_levels = power_cost(degree) + 1
            if result_consumed_levels is None:
                result_consumed_levels = term_consumed_levels
            else:
                alignment_multiplications += abs(
                    result_consumed_levels - term_consumed_levels
                )
                result_consumed_levels = max(
                    result_consumed_levels, term_consumed_levels
                )
        return power_consumed_levels, _inventory(
            ciphertext_multiplications=ciphertext_multiplications,
            coefficient_multiplications=len(degrees),
            alignment_multiplications=alignment_multiplications,
        )

    def operation_inventory(self, polynomial: Polynomial) -> dict[str, int]:
        """Return multiplying operations in the shared power schedule."""
        return self._schedule(polynomial)[1]

    def consumed_levels(self, polynomial: Polynomial) -> int:
        """Count the deepest shared power node plus its coefficient rescale."""
        return max(self._schedule(polynomial)[0].values()) + 1

    def relinearization_levels(
        self, polynomial: Polynomial, *, input_level: int
    ) -> tuple[int, ...]:
        """Return product-input levels of the required shared power nodes."""
        return tuple(
            sorted(
                {
                    input_level - level + 1
                    for degree, level in self._schedule(polynomial)[0].items()
                    if degree > 1
                },
                reverse=True,
            )
        )

    def evaluate(
        self,
        arithmetic: Arithmetic,
        ciphertext: Ciphertext,
        polynomial: Polynomial,
        *,
        relinearization_key: RelinearizationKey
        | EvaluationKeySet
        | Mapping[int, RelinearizationKey]
        | None = None,
    ) -> Ciphertext:
        r"""Evaluate $p(x)=\sum_n a_nx^n$ at a common CKKS level.

        Coefficients with magnitude at or below `skip_near_zero` are omitted.
        A constant-only polynomial still consumes one level by multiplying the
        input by zero; this keeps the execution behavior equal to the declared
        one-level cost. Inputs are not mutated and output storage does not alias
        an input.
        """

        if polynomial.basis != 'power':
            raise ValueError('BalancedPowerPlan requires power basis')
        engine = arithmetic.engine
        ops = arithmetic
        basis_ops = arithmetic.for_input(
            ciphertext, self.consumed_levels(polynomial) - 1
        )

        coefficients = polynomial.coefficients
        degrees = [
            degree
            for degree, value in enumerate(coefficients)
            if degree and abs(value) > self.skip_near_zero
        ]
        if not degrees:
            zero = ops.multiply_scalar(ciphertext, 0.0)
            return ops.add_scalar(zero, coefficients[0])
        powers: dict[int, Ciphertext] = {1: ciphertext}

        def power(exponent: int) -> Ciphertext:
            pending = [exponent]
            while pending:
                current = pending[-1]
                if current in powers:
                    pending.pop()
                    continue
                left = current // 2
                right = current - left
                if left not in powers:
                    pending.append(left)
                    continue
                if right not in powers:
                    pending.append(right)
                    continue
                if relinearization_key is None:
                    raise ValueError(
                        'nonlinear power evaluation requires relinearization key'
                    )
                powers[current] = basis_ops.multiply_relinearize_rescale(
                    powers[left],
                    powers[right],
                    relinearization_key=relinearization_key,
                )
                pending.pop()
            return powers[exponent]

        result: Ciphertext | None = None
        for degree in degrees:
            term = ops.multiply_scalar(power(degree), coefficients[degree])
            if result is None:
                result = term
            else:
                result, term = ops.align_levels(result, term)
                if not math.isclose(result.scale, term.scale, rel_tol=1e-9):
                    raise ValueError(
                        'polynomial terms have incompatible scales'
                    )
                result = engine.add(result, term)
        if result is None:
            raise RuntimeError('polynomial evaluation produced no ciphertext')
        if abs(coefficients[0]) > self.skip_near_zero:
            result = ops.add_scalar(result, coefficients[0])
        return result


@dataclass(frozen=True)
class HornerPlan:
    r"""Evaluate a power polynomial by a corrected level-aware Horner chain.

    For degree $d\geq 1$, evaluation starts with

    $$
    r=c_dx+c_{d-1}
    $$

    and then applies $r\leftarrow rx+c_i$ for $i=d-2,\ldots,0$.
    Thus the leading term remains $c_dx^d$. A level-specific copy of $x$ is
    advanced once per ciphertext product and retained for that iteration,
    avoiding repeated advancement from the entry level. The evaluator does
    not omit zero coefficients: the declared algebraic degree and execution
    schedule are stable properties of the coefficient tuple.

    A constant polynomial consumes one level by multiplying the
    input by zero. A linear polynomial consumes one coefficient-multiplication
    level and requires no relinearization key. Degree $d\geq2$ consumes exactly
    $d$ levels and requires one compatible QP relinearization key.
    """

    def consumed_levels(self, polynomial: Polynomial) -> int:
        """Return one level for constants or the declared power degree."""

        if polynomial.basis != 'power':
            raise ValueError('HornerPlan requires power basis')
        return max(1, polynomial.degree)

    def relinearization_levels(
        self, polynomial: Polynomial, *, input_level: int
    ) -> tuple[int, ...]:
        """Return Horner product levels after the leading coefficient rescale."""
        self.consumed_levels(polynomial)
        return tuple(
            range(input_level - 1, input_level - polynomial.degree, -1)
        )

    def operation_inventory(self, polynomial: Polynomial) -> dict[str, int]:
        """Return the corrected-Horner multiplication inventory."""

        consumed_levels = self.consumed_levels(polynomial)
        del consumed_levels
        degree = polynomial.degree
        if degree == 0:
            return _inventory(
                ciphertext_multiplications=0,
                coefficient_multiplications=1,
                alignment_multiplications=0,
            )
        return _inventory(
            ciphertext_multiplications=max(0, degree - 1),
            coefficient_multiplications=1,
            alignment_multiplications=max(0, degree - 1),
        )

    def evaluate(
        self,
        arithmetic: Arithmetic,
        ciphertext: Ciphertext,
        polynomial: Polynomial,
        *,
        relinearization_key: RelinearizationKey
        | EvaluationKeySet
        | Mapping[int, RelinearizationKey]
        | None = None,
    ) -> Ciphertext:
        r"""Evaluate a power polynomial with a corrected Horner recurrence.

        The input must be a complete two-component coefficient-domain,
        standard-RNS Q ciphertext at its recorded actual scale. The method
        validates all context, key, scale, and available-level requirements
        before allocating encrypted temporaries. The functional output is in
        the same arithmetic state at
        ``arithmetic.level(ciphertext) - consumed_levels(polynomial)`` and the arithmetic owner's target scale.
        """

        engine = arithmetic.engine
        ops = arithmetic
        consumed_levels = self.consumed_levels(polynomial)
        degree = polynomial.degree
        _validate_encrypted_evaluation(
            engine,
            ciphertext,
            polynomial,
            consumed_levels=consumed_levels,
            relinearization_key=relinearization_key,
            requires_relinearization=degree >= 2,
            evaluator_name=type(self).__name__,
        )
        coefficients = polynomial.coefficients
        if degree == 0:
            result = ops.multiply_scalar(ciphertext, 0.0)
            return ops.add_scalar(result, coefficients[0])

        result = ops.multiply_scalar(ciphertext, coefficients[degree])
        result = ops.add_scalar(result, coefficients[degree - 1])
        level_x = ciphertext
        for coefficient_index in range(degree - 2, -1, -1):
            assert relinearization_key is not None
            level_x = ops.consume_level(level_x)
            result = ops.multiply_relinearize_rescale(
                result,
                level_x,
                relinearization_key=relinearization_key,
            )
            result = ops.add_scalar(result, coefficients[coefficient_index])
        expected_level = arithmetic.level(ciphertext) - consumed_levels
        if arithmetic.level(result) != expected_level:
            raise RuntimeError(
                'HornerPlan produced an unexpected output level: '
                f'{arithmetic.level(result)} != {expected_level}'
            )
        return result


@dataclass(frozen=True)
class PatersonStockmeyerPlan:
    r"""Evaluate a power polynomial with one fixed baby-step size.

    ``baby_step=k`` is part of the evaluator identity and is never selected at
    runtime. The evaluator writes

    $$
    p(x)=\sum_g q_g(x)(x^k)^g,
    \qquad \deg q_g<k.
    $$

    Balanced shared powers $x,\ldots,x^k$ are constructed once. Baby powers
    are advanced to one common level before coefficient multiplication, then
    the $q_g$ values are combined by Horner evaluation in $x^k$. Level-specific
    copies of shared powers are cached for the invocation. If the highest
    group is a constant, its first giant step is the plaintext product
    $c_dx^k$, not an encrypted-zero seed followed by a ciphertext product.

    Basis powers follow the input's actual scale recurrence. Coefficient
    accumulators use a common multiple of those scales chosen so the final
    product reaches the requested output scale. This keeps additions coherent
    without changing the polynomial's coefficients or its input coordinate.

    The declared coefficient tuple, including zero entries, fixes the schedule.
    ``baby_step`` determines the product DAG and its required levels.
    """

    baby_step: int

    def __post_init__(self) -> None:
        if type(self.baby_step) is not int:
            raise TypeError('baby_step must be an integer')
        if self.baby_step < 2:
            raise ValueError('baby_step must be at least two')

    def _schedule(
        self, polynomial: Polynomial
    ) -> tuple[int, dict[str, int], tuple[int, ...]]:
        """Return output consumed_levels, operation counts and relinearization consumers."""

        if polynomial.basis != 'power':
            raise ValueError('PatersonStockmeyerPlan requires power basis')
        degree = polynomial.degree
        if degree == 0:
            return (
                1,
                _inventory(
                    ciphertext_multiplications=0,
                    coefficient_multiplications=1,
                    alignment_multiplications=0,
                ),
                (),
            )

        relinearization_consumed_levels: set[int] = set()
        ciphertext_multiplications = 0
        coefficient_multiplications = 0
        alignment_multiplications = 0
        base_consumed_levels: dict[int, int] = {1: 0}
        cached_consumed_levels: dict[int, set[int]] = {1: {0}}

        def at_consumed_levels(exponent: int, target: int) -> int:
            nonlocal alignment_multiplications
            cached = cached_consumed_levels[exponent]
            candidates = [
                consumed_levels
                for consumed_levels in cached
                if consumed_levels <= target
            ]
            if not candidates:
                raise RuntimeError('power cache cannot move backwards')
            source = max(candidates)
            alignment_multiplications += target - source
            cached.update(range(source + 1, target + 1))
            return target

        def power(exponent: int) -> int:
            nonlocal ciphertext_multiplications
            cached = base_consumed_levels.get(exponent)
            if cached is not None:
                return cached
            left_exponent = exponent // 2
            right_exponent = exponent - left_exponent
            left = power(left_exponent)
            right = power(right_exponent)
            target = max(left, right)
            at_consumed_levels(left_exponent, target)
            at_consumed_levels(right_exponent, target)
            result = target + 1
            relinearization_consumed_levels.add(target)
            ciphertext_multiplications += 1
            base_consumed_levels[exponent] = result
            cached_consumed_levels[exponent] = {result}
            return result

        maximum_power = min(self.baby_step, degree)
        for exponent in range(2, maximum_power + 1):
            power(exponent)

        baby_maximum = min(self.baby_step - 1, degree)
        baby_target = max(
            power(exponent) for exponent in range(1, baby_maximum + 1)
        )
        for exponent in range(1, baby_maximum + 1):
            at_consumed_levels(exponent, baby_target)
        group_consumed_levels = baby_target + 1
        group_count = degree // self.baby_step + 1

        def count_group(group: int) -> int:
            nonlocal coefficient_multiplications
            start = group * self.baby_step
            upper = min(self.baby_step - 1, degree - start)
            if upper <= 0:
                raise RuntimeError('constant group must use the top shortcut')
            coefficient_multiplications += upper
            return group_consumed_levels

        if group_count == 1:
            result_consumed_levels = count_group(0)
        else:
            xk_consumed_levels = power(self.baby_step)
            highest_group = group_count - 1
            highest_remainder = degree - highest_group * self.baby_step
            if highest_remainder == 0:
                coefficient_multiplications += 1
                result_consumed_levels = xk_consumed_levels + 1
                group = highest_group - 1
                term_consumed_levels = count_group(group)
                alignment_multiplications += abs(
                    result_consumed_levels - term_consumed_levels
                )
                result_consumed_levels = max(
                    result_consumed_levels, term_consumed_levels
                )
                group -= 1
            else:
                result_consumed_levels = count_group(highest_group)
                group = highest_group - 1

            while group >= 0:
                if xk_consumed_levels < result_consumed_levels:
                    at_consumed_levels(self.baby_step, result_consumed_levels)
                    product_input_consumed_levels = result_consumed_levels
                else:
                    alignment_multiplications += (
                        xk_consumed_levels - result_consumed_levels
                    )
                    product_input_consumed_levels = xk_consumed_levels
                ciphertext_multiplications += 1
                relinearization_consumed_levels.add(
                    product_input_consumed_levels
                )
                result_consumed_levels = product_input_consumed_levels + 1
                term_consumed_levels = count_group(group)
                alignment_multiplications += abs(
                    result_consumed_levels - term_consumed_levels
                )
                result_consumed_levels = max(
                    result_consumed_levels, term_consumed_levels
                )
                group -= 1

        return (
            result_consumed_levels,
            _inventory(
                ciphertext_multiplications=ciphertext_multiplications,
                coefficient_multiplications=coefficient_multiplications,
                alignment_multiplications=alignment_multiplications,
            ),
            tuple(sorted(relinearization_consumed_levels)),
        )

    def consumed_levels(self, polynomial: Polynomial) -> int:
        """Return the critical-path level cost for this fixed ``k``."""

        return self._schedule(polynomial)[0]

    def operation_inventory(self, polynomial: Polynomial) -> dict[str, int]:
        """Return ciphertext, coefficient, and alignment counts."""

        return self._schedule(polynomial)[1]

    def relinearization_levels(
        self, polynomial: Polynomial, *, input_level: int
    ) -> tuple[int, ...]:
        """Return basis and aligned giant-product levels from the fixed schedule."""
        return tuple(
            input_level - level for level in self._schedule(polynomial)[2]
        )

    def evaluate(
        self,
        arithmetic: Arithmetic,
        ciphertext: Ciphertext,
        polynomial: Polynomial,
        *,
        relinearization_key: RelinearizationKey
        | EvaluationKeySet
        | Mapping[int, RelinearizationKey]
        | None = None,
    ) -> Ciphertext:
        r"""Evaluate with the fixed baby/giant schedule and level caches."""

        engine = arithmetic.engine
        ops = arithmetic
        consumed_levels = self.consumed_levels(polynomial)
        degree = polynomial.degree
        _validate_encrypted_evaluation(
            engine,
            ciphertext,
            polynomial,
            consumed_levels=consumed_levels,
            relinearization_key=relinearization_key,
            requires_relinearization=degree >= 2,
            evaluator_name=type(self).__name__,
        )
        power_ops = arithmetic.for_input(ciphertext, consumed_levels)
        output_level = arithmetic.level(ciphertext) - consumed_levels
        ops = power_ops.scaled_targets(
            arithmetic.target_scales[output_level]
            / power_ops.target_scales[output_level]
        )
        coefficients = polynomial.coefficients
        if degree == 0:
            result = ops.multiply_scalar(ciphertext, 0.0)
            return ops.add_scalar(result, coefficients[0])

        base_powers: dict[int, Ciphertext] = {1: ciphertext}
        level_powers: dict[int, dict[int, Ciphertext]] = {
            1: {arithmetic.level(ciphertext): ciphertext}
        }

        def at_level(exponent: int, target: int) -> Ciphertext:
            levels = level_powers[exponent]
            candidates = [level for level in levels if level >= target]
            if not candidates:
                raise RuntimeError('power cache cannot move backwards')
            source_level = min(candidates)
            value = levels[source_level]
            while arithmetic.level(value) > target:
                value = power_ops.consume_level(value)
                levels[arithmetic.level(value)] = value
            return value

        maximum_power = min(self.baby_step, degree)
        for exponent in range(2, maximum_power + 1):
            assert relinearization_key is not None
            left_exponent = exponent // 2
            right_exponent = exponent - left_exponent
            target = min(
                arithmetic.level(base_powers[left_exponent]),
                arithmetic.level(base_powers[right_exponent]),
            )
            value = power_ops.multiply_relinearize_rescale(
                at_level(left_exponent, target),
                at_level(right_exponent, target),
                relinearization_key=relinearization_key,
            )
            base_powers[exponent] = value
            level_powers[exponent] = {arithmetic.level(value): value}

        baby_maximum = min(self.baby_step - 1, degree)
        baby_target = min(
            arithmetic.level(base_powers[exponent])
            for exponent in range(1, baby_maximum + 1)
        )
        for exponent in range(1, baby_maximum + 1):
            at_level(exponent, baby_target)
        group_count = degree // self.baby_step + 1

        def build_group(group: int) -> Ciphertext:
            start = group * self.baby_step
            upper = min(self.baby_step - 1, degree - start)
            if upper <= 0:
                raise RuntimeError('constant group must use the top shortcut')
            terms = [
                ops.multiply_scalar(
                    at_level(exponent, baby_target),
                    coefficients[start + exponent],
                )
                for exponent in range(1, upper + 1)
            ]
            result = terms[0]
            for term in terms[1:]:
                result = engine.add(result, term)
            return ops.add_scalar(result, coefficients[start])

        if group_count == 1:
            result = build_group(0)
        else:
            xk = base_powers[self.baby_step]
            highest_group = group_count - 1
            highest_remainder = degree - highest_group * self.baby_step
            if highest_remainder == 0:
                result = ops.multiply_scalar(
                    xk,
                    coefficients[highest_group * self.baby_step],
                )
                group = highest_group - 1
                term = build_group(group)
                result, term = ops.align_levels(result, term)
                result = engine.add(result, term)
                group -= 1
            else:
                result = build_group(highest_group)
                group = highest_group - 1

            while group >= 0:
                assert relinearization_key is not None
                if arithmetic.level(xk) > arithmetic.level(result):
                    xk = at_level(self.baby_step, arithmetic.level(result))
                elif arithmetic.level(result) > arithmetic.level(xk):
                    result, xk = ops.align_levels(result, xk)
                result = ops.multiply_relinearize_rescale(
                    result,
                    xk,
                    relinearization_key=relinearization_key,
                )
                term = build_group(group)
                result, term = ops.align_levels(result, term)
                result = engine.add(result, term)
                group -= 1

        expected_level = arithmetic.level(ciphertext) - consumed_levels
        if arithmetic.level(result) != expected_level:
            raise RuntimeError(
                'PatersonStockmeyerPlan produced an unexpected '
                f'output level: {arithmetic.level(result)} != {expected_level}'
            )
        return result

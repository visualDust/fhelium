r"""Binary-decomposition evaluation of encrypted Chebyshev series."""

from __future__ import annotations

from collections.abc import Mapping

from collections import Counter
from dataclasses import dataclass

from fhelium.values import EvaluationKeySet, Ciphertext, RelinearizationKey
from fhelium.algorithms._arithmetic import (
    Arithmetic,
    _prepare_multiply_scalar,
    _rescale,
)
from fhelium.algorithms.polynomial._evaluation import _inventory
from fhelium.algorithms.polynomial._approximation import (
    Polynomial,
)


@dataclass(frozen=True)
class BinaryChebyshevPlan:
    r"""Evaluate a Chebyshev series through shared doubling identities.

    The evaluator builds only basis elements required by nonzero terms.  It
    recursively uses

    $$
    T_{2n}(x)=2T_n(x)^2-1,\qquad
    T_{2n+1}(x)=2T_n(x)T_{n+1}(x)-T_1(x),
    $$

    Shared basis nodes are retained until their last polynomial or recurrence
    consumer. Level-specific $T_1$ copies serve the odd recurrences.
    Basis-node scales follow the input scale through each product and group
    rescale; the advanced copies of $T_1$ use that same recurrence.
    Coefficient products built from basis values at one level are accumulated
    before one shared rescale; the resulting level groups are then aligned and
    added. This keeps intermediate inputs near the approximation's bounded
    domain and exposes the critical-path level.

    The coordinate, tensor axes, arithmetic-state preconditions, functional
    behavior, per-product transitions, output level, active `prime_ids`, and
    level-dependent scale schedule match `BalancedPowerPlan`; only the
    polynomial basis and multiplication DAG differ.
    """

    skip_near_zero: float = 0.0

    def _schedule(
        self, polynomial: Polynomial
    ) -> tuple[dict[int, int], dict[str, int]]:
        """Return multiplying operations executed by :meth:`evaluate`.

        Alignment includes operand advancement within odd recurrences, the
        shared consumed_levels chain for $T_1=x$, and advancement between coefficient
        consumed_levels groups. ``rescale_operations`` counts one coefficient rescale per
        occupied basis consumed_levels rather than one per coefficient product.
        """

        if polynomial.basis != 'chebyshev':
            raise ValueError('BinaryChebyshevPlan requires Chebyshev basis')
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
        basis_alignment_multiplications = 0
        maximum_linear_consumed_levels = 0
        basis_consumed_levels: dict[int, int] = {1: 0}

        def basis_cost(degree: int) -> int:
            nonlocal ciphertext_multiplications
            nonlocal basis_alignment_multiplications
            nonlocal maximum_linear_consumed_levels
            cached = basis_consumed_levels.get(degree)
            if cached is not None:
                return cached
            half = degree // 2
            left = basis_cost(half)
            right = left if degree % 2 == 0 else basis_cost(half + 1)
            basis_alignment_multiplications += abs(left - right)
            consumed_levels = max(left, right) + 1
            ciphertext_multiplications += 1
            if degree % 2:
                maximum_linear_consumed_levels = max(
                    maximum_linear_consumed_levels, consumed_levels
                )
            basis_consumed_levels[degree] = consumed_levels
            return consumed_levels

        term_consumed_levels = {basis_cost(degree) + 1 for degree in degrees}
        grouped_term_alignment = max(term_consumed_levels) - min(
            term_consumed_levels
        )
        alignment_multiplications = (
            basis_alignment_multiplications
            + maximum_linear_consumed_levels
            + grouped_term_alignment
        )
        return basis_consumed_levels, _inventory(
            ciphertext_multiplications=ciphertext_multiplications,
            coefficient_multiplications=len(degrees),
            alignment_multiplications=alignment_multiplications,
            coefficient_rescales=len(term_consumed_levels),
        )

    def operation_inventory(self, polynomial: Polynomial) -> dict[str, int]:
        """Return multiplying operations in the shared basis schedule."""
        return self._schedule(polynomial)[1]

    def consumed_levels(self, polynomial: Polynomial) -> int:
        """Count the deepest shared basis node plus its coefficient rescale."""
        return max(self._schedule(polynomial)[0].values()) + 1

    def relinearization_levels(
        self, polynomial: Polynomial, *, input_level: int
    ) -> tuple[int, ...]:
        """Return product-input levels of the required shared basis nodes."""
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
        r"""Build required $T_n(x)$ values, align term levels, and sum them.

        Terms at or below `skip_near_zero` are omitted. A constant-only polynomial consumes one level, as reported by `consumed_levels`. The method is functional
        and returns a two-component coefficient-domain standard-RNS Q value at
        the arithmetic owner's target scale.
        """

        if polynomial.basis != 'chebyshev':
            raise ValueError('BinaryChebyshevPlan requires Chebyshev basis')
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
        consumers: Counter[int] = Counter(degrees)
        nodes: set[int] = {1}

        def count_dependencies(degree: int) -> None:
            if degree in nodes:
                return
            nodes.add(degree)
            half = degree // 2
            right = half if degree % 2 == 0 else half + 1
            consumers.update((half, right))
            count_dependencies(half)
            count_dependencies(right)

        for degree in degrees:
            count_dependencies(degree)
        basis_values: dict[int, Ciphertext] = {1: ciphertext}

        def consume(degree: int) -> None:
            consumers[degree] -= 1
            if consumers[degree] == 0:
                del basis_values[degree]

        linear_levels: dict[int, Ciphertext] = {
            arithmetic.level(ciphertext): ciphertext
        }

        def linear_at_level(target_level: int) -> Ciphertext:
            cached = linear_levels.get(target_level)
            if cached is not None:
                return cached
            source_level = min(
                level for level in linear_levels if level > target_level
            )
            value = linear_levels[source_level]
            while arithmetic.level(value) > target_level:
                value = basis_ops.consume_level(value)
                linear_levels[arithmetic.level(value)] = value
            return value

        def basis(degree: int) -> Ciphertext:
            pending = [degree]
            while pending:
                current = pending[-1]
                if current in basis_values:
                    pending.pop()
                    continue
                half = current // 2
                right = half if current % 2 == 0 else half + 1
                if half not in basis_values:
                    pending.append(half)
                    continue
                if right not in basis_values:
                    pending.append(right)
                    continue
                if relinearization_key is None:
                    raise ValueError(
                        'nonlinear Chebyshev evaluation requires '
                        'relinearization key'
                    )
                product = basis_ops.multiply_relinearize_rescale(
                    basis_values[half],
                    basis_values[right],
                    relinearization_key=relinearization_key,
                )
                doubled = engine.add(product, product)
                basis_values[current] = (
                    ops.add_scalar(doubled, -1.0)
                    if current % 2 == 0
                    else engine.subtract(
                        doubled,
                        linear_at_level(arithmetic.level(doubled)),
                    )
                )
                consume(half)
                consume(right)
                del product, doubled
                pending.pop()
            return basis_values[degree]

        pending_terms: dict[int, Ciphertext] = {}
        domains: dict[int, str] = {}
        for degree in degrees:
            value = basis(degree)
            level = arithmetic.level(value)
            domains[level] = value.polynomial_domain
            value_ntt = (
                value
                if value.polynomial_domain == 'ntt'
                else engine.coefficient_domain_to_ntt_domain(value)
            )
            term = engine.multiply_plaintext(
                value_ntt,
                _prepare_multiply_scalar(
                    ops,
                    value,
                    coefficients[degree],
                    constant_cache=ops.constant_cache,
                ),
            )
            accumulator = pending_terms.get(level)
            if accumulator is not None and term.scale != accumulator.scale:
                term.scale = accumulator.scale
            pending_terms[level] = (
                term if accumulator is None else engine.add(accumulator, term)
            )
            consume(degree)
            del value, value_ntt, term, accumulator
        ordered_levels = sorted(pending_terms, reverse=True)
        grouped_terms: dict[int, Ciphertext] = {}
        for level in ordered_levels:
            term = pending_terms.pop(level)
            term = _rescale(engine, term, retain_ntt=ops.retain_ntt)
            if domains[level] == 'coefficient' and ops.retain_ntt:
                term = engine.ntt_domain_to_coefficient_domain(term)
            grouped_terms[level] = term
        del term
        result = grouped_terms.pop(ordered_levels[0])
        for level in ordered_levels[1:]:
            result, term = ops.align_levels(
                result,
                grouped_terms.pop(level),
            )
            # Fresh products targeting one level agree up to binary64 rounding.
            if term.scale != result.scale:
                term.scale = result.scale
            result = engine.add(result, term)
            del term
        if abs(coefficients[0]) > self.skip_near_zero:
            result = ops.add_scalar(result, coefficients[0])
        return result

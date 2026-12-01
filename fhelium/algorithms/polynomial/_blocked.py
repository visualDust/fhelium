r"""Block-factorized Chebyshev evaluation with a shared binary basis."""

from __future__ import annotations

from collections.abc import Mapping

from dataclasses import dataclass
import math

import torch

from fhelium.values import EvaluationKeySet, Ciphertext, RelinearizationKey
from fhelium.algorithms._arithmetic import (
    Arithmetic,
    _cached_constant,
    _prepare_scalar,
    _store_constant,
)
from fhelium.algorithms.polynomial._approximation import (
    Polynomial,
)
from fhelium.algorithms.polynomial._chebyshev import (
    BinaryChebyshevPlan,
)
from fhelium.algorithms.polynomial._evaluation import (
    _validate_encrypted_evaluation,
    _validate_polynomial_coefficients,
)


@dataclass(frozen=True)
class _BlockSchedule:
    """Coefficient blocks, shared binary nodes and their depth schedule.

    ``coefficients[j][i]`` multiplies ``T_i(x) T_(j*m)(x)``. A baby step of
    zero denotes the direct low-degree schedule. ``basis_depths`` records
    each node's depth relative to the input, in dependency order.
    """

    polynomial: Polynomial
    baby_step: int
    coefficients: tuple[tuple[complex, ...], ...]
    basis_depths: tuple[tuple[int, int], ...]
    required_depths: int
    inventory: tuple[tuple[str, int], ...]


def _plan(polynomial: Polynomial, baby_step: int | None) -> _BlockSchedule:
    degree = polynomial.degree
    direct = BinaryChebyshevPlan()
    if degree < 4 or (baby_step is not None and baby_step > degree):
        return _BlockSchedule(
            polynomial,
            0,
            (polynomial.coefficients,),
            (),
            direct.required_depths(polynomial),
            tuple(direct.operation_inventory(polynomial).items()),
        )
    m = (
        baby_step
        if baby_step is not None
        else 1 << ((degree - 1).bit_length() + 1) // 2
    )
    count = degree // m
    work = list(polynomial.coefficients)
    blocks = [[0j] * m for _ in range(count + 1)]
    for n in range(degree, m - 1, -1):
        j, i = divmod(n, m)
        value = work[n]
        work[n] = 0j
        if i:
            blocks[j][i] += 2 * value
            work[j * m - i] -= value
        else:
            blocks[j][0] += value
    blocks[0] = work[:m]
    nodes = {1}
    pending = [*range(2, m), *(j * m for j in range(1, count + 1))]
    while pending:
        n = pending.pop()
        if n in nodes:
            continue
        nodes.add(n)
        pending.extend((n // 2, n // 2 + n % 2))
    depths = {1: 0}
    advances: set[tuple[int, int]] = set()
    for n in sorted(nodes - {1}):
        left, right = n // 2, n // 2 + n % 2
        depths[n] = max(depths[left], depths[right]) + 1
        for operand in (left, right):
            advances.update(
                (operand, depth)
                for depth in range(depths[operand] + 1, depths[n])
            )
        if n % 2:
            advances.update((1, depth) for depth in range(1, depths[n] + 1))
    final = max(
        max(depths[k] for k in range(1, m)) + 2,
        max(depths[j * m] for j in range(1, count + 1)) + 1,
    )
    for j in range(1, count + 1):
        advances.update(
            (j * m, depth) for depth in range(depths[j * m] + 1, final)
        )
    alignment = len(advances)
    basis_products = len(nodes) - 1
    coefficient_products = (count + 1) * (m - 1) + 1
    inventory = {
        'ciphertext_multiplications': basis_products + count,
        'coefficient_multiplications': coefficient_products,
        'alignment_multiplications': alignment,
        'relinearizations': basis_products + 1,
        'rescale_operations': basis_products + alignment + count + 3,
        'total_multiplications': basis_products
        + count
        + coefficient_products
        + alignment,
    }
    return _BlockSchedule(
        polynomial,
        m,
        tuple(tuple(row) for row in blocks),
        tuple(sorted(depths.items())),
        final,
        tuple(inventory.items()),
    )


@dataclass(frozen=True)
class BlockedChebyshevPlan:
    r"""Evaluate $P(x)=\sum_j A_j(x)T_{jm}(x)$ with shared binary nodes.

    Descending elimination uses $T_{jm+i}=2T_{jm}T_i-T_{jm-i}$ without
    refitting the polynomial. Giants use the original-coordinate binary
    recurrence. With ``baby_step=None``, $m$ is the smallest power of two
    satisfying $m^2\geq\deg P$. The plan determines the actual depth cost;
    constants and low degrees use the direct binary schedule.

    At final depth $f$, babies move to $f-2$ with their resulting actual
    scales $S_k$. Coefficient plaintext scales are $p_k=C/S_k$, with
    $C=\Delta_{out}M_{f-2}M_{f-1}/G$ determined by the requested output scale.
    With real coefficients whose rounded weights fit signed int64, the block
    sums $A_j-a_{j0}=\sum_{k=1}^{m-1}a_{jk}T_k$ are one
    :meth:`~fhelium.eager.Engine.sum_integer_scalar_products` with integer
    weights $\lfloor a_{jk}C/S_k\rceil$. Larger real weights and complex
    coefficients use constant plaintext products of scale $p_k$ instead,
    retaining $C$ and the coefficient precision. Products are labeled with
    the common scale $C$ to absorb binary64 division/multiplication rounding.
    One block rescale produces
    $A=C/M_{f-2}$. Giants retain common scale $G$ at $f-1$; nonconstant giant
    products are summed as CT3 before one relinearization/rescale. The $j=0$
    block is multiplied by encoded one at scale $G$. All output terms have
    actual scale $(AG)/M_{f-1}$. Constants are added after block rescale at
    scale $A$. $M_d$ is the source-to-target modulus ratio for depth $d$.
    The final scale is labeled with $\Delta_{out}$, absorbing only binary64
    rounding from these scale products and quotients.

    Input and output are CT2 over Q with the same batch axes. The input
    domain is preserved when retaining NTT; otherwise output is coefficient
    form. NTT intermediates follow ``Arithmetic.retain_ntt``.
    The approximation's domain remains caller-owned; complex inputs are
    evaluated as $P(z)$ and are never projected to their real part.
    """

    baby_step: int | None = None
    skip_near_zero: float = 0.0

    def __post_init__(self) -> None:
        if self.baby_step is not None and self.baby_step < 2:
            raise ValueError('baby_step must be at least two')
        if self.skip_near_zero < 0 or not math.isfinite(self.skip_near_zero):
            raise ValueError('skip_near_zero must be finite and nonnegative')

    def plan(self, polynomial: Polynomial) -> _BlockSchedule:
        """Return the shared coefficient, basis, depth and operation plan."""
        if polynomial.basis != 'chebyshev':
            raise ValueError('BlockedChebyshevPlan requires Chebyshev basis')
        _validate_polynomial_coefficients(polynomial)
        coefficients = [
            c if i == 0 or abs(c) > self.skip_near_zero else 0j
            for i, c in enumerate(polynomial.coefficients)
        ]
        while len(coefficients) > 1 and coefficients[-1] == 0:
            coefficients.pop()
        effective = Polynomial(
            polynomial.basis,
            tuple(coefficients),
            polynomial.domain,
            polynomial.name,
            polynomial.max_error,
        )
        # Recomputing the schedule (microseconds) keeps the plan immutable,
        # so a plan can be passed into a captured function.
        return _plan(effective, self.baby_step)

    def required_depths(self, polynomial: Polynomial) -> int:
        """Return the depth consumed by this polynomial's selected plan."""
        return self.plan(polynomial).required_depths

    def operation_inventory(self, polynomial: Polynomial) -> dict[str, int]:
        """Count products, relinearizations and group rescales in the plan."""
        return dict(self.plan(polynomial).inventory)

    def relinearization_depths(
        self, polynomial: Polynomial, *, input_depth: int = 0
    ) -> tuple[int, ...]:
        """Return basis-product depths and the single delayed giant-sum depth."""
        plan = self.plan(polynomial)
        if plan.baby_step == 0:
            return BinaryChebyshevPlan().relinearization_depths(
                plan.polynomial, input_depth=input_depth
            )
        depths = {
            input_depth + depth - 1
            for degree, depth in plan.basis_depths
            if degree > 1
        }
        depths.add(input_depth + plan.required_depths - 1)
        return tuple(sorted(depths))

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
        """Execute the plan, retaining actual scales and the input domain."""
        plan = self.plan(polynomial)
        _validate_encrypted_evaluation(
            arithmetic.engine,
            ciphertext,
            plan.polynomial,
            required_depths=plan.required_depths,
            relinearization_key=relinearization_key,
            requires_relinearization=plan.polynomial.degree > 1,
            evaluator_name=type(self).__name__,
        )
        e = arithmetic.engine
        original_domain = ciphertext.polynomial_domain
        x = ciphertext
        if arithmetic.retain_ntt and original_domain == 'coefficient':
            x = e.coefficient_domain_to_ntt_domain(x)
        elif not arithmetic.retain_ntt and original_domain == 'ntt':
            x = e.ntt_domain_to_coefficient_domain(x)
        if plan.baby_step == 0:
            result = BinaryChebyshevPlan().evaluate(
                arithmetic,
                x,
                plan.polynomial,
                relinearization_key=relinearization_key,
            )
        else:
            assert relinearization_key is not None
            result = self._evaluate_blocks(
                arithmetic, x, plan, relinearization_key
            )
        if (
            original_domain == 'coefficient'
            and result.polynomial_domain == 'ntt'
        ):
            result = e.ntt_domain_to_coefficient_domain(result)
        elif (
            original_domain == 'ntt'
            and arithmetic.retain_ntt
            and result.polynomial_domain != 'ntt'
        ):
            result = e.coefficient_domain_to_ntt_domain(result)
        return result

    @staticmethod
    def _evaluate_blocks(
        arithmetic: Arithmetic,
        x: Ciphertext,
        plan: _BlockSchedule,
        key: RelinearizationKey
        | EvaluationKeySet
        | Mapping[int, RelinearizationKey],
    ) -> Ciphertext:
        e = arithmetic.engine
        ops = arithmetic.for_input(x, plan.required_depths - 1)
        final = x.depth + plan.required_depths
        m = plan.baby_step
        count = len(plan.coefficients) - 1
        values = {1: x}
        advanced: dict[tuple[int, int], Ciphertext] = {}

        def at_depth(index: int, target_depth: int) -> Ciphertext:
            value = values[index]
            while value.depth < target_depth:
                key = (index, value.depth + 1)
                cached = advanced.get(key)
                if cached is None:
                    cached = ops.advance_depth(value)
                    advanced[key] = cached
                value = cached
            return value

        for n, _ in plan.basis_depths:
            if n == 1:
                continue
            left, right = n // 2, n // 2 + n % 2
            depth = max(values[left].depth, values[right].depth)
            product = ops.multiply_relinearize_rescale(
                at_depth(left, depth),
                at_depth(right, depth),
                relinearization_key=key,
            )
            doubled = e.add(product, product)
            if n % 2:
                values[n] = e.subtract(doubled, at_depth(1, doubled.depth))
            else:
                values[n] = ops.add_scalar(doubled, -1.0)
        babies = {
            k: e.mod_switch_to_depth(values[k], final - 2) for k in range(1, m)
        }
        giants = {j: at_depth(j * m, final - 1) for j in range(1, count + 1)}
        values.clear()
        advanced.clear()
        for mapping in (babies, giants):
            for k, value in mapping.items():
                mapping[k] = (
                    value
                    if value.polynomial_domain == 'ntt'
                    else e.coefficient_domain_to_ntt_domain(value)
                )
        real = all(
            complex(c).imag == 0 for row in plan.coefficients for c in row[1:m]
        )
        giant_scale = giants[1].scale
        block_target = (
            arithmetic.target_scales[final]
            * e.config.rescale_divisor(final - 1)
            / giant_scale
        )
        product_scale = block_target * float(
            e.config.rescale_divisor(final - 2)
        )
        integer_weights = real and all(
            abs(complex(row[k]).real) * (product_scale / babies[k].scale)
            < 2**63
            for row in plan.coefficients
            for k in range(1, m)
        )
        pending: Ciphertext | None = None
        zero_term: Ciphertext | None = None
        if integer_weights:
            # All block sums A_j - a_j0 = sum_k a_jk T_k in one integer
            # matrix product at the common product scale, then one rescale.
            terms = [babies[k] for k in range(1, m)]
            scales = tuple(term.scale for term in terms)
            cache_key = (
                'blocked-integer-weights',
                e,
                terms[0].device,
                product_scale,
                scales,
                tuple(tuple(row[1:m]) for row in plan.coefficients),
            )
            prepared = _cached_constant(
                arithmetic.constant_cache,
                cache_key,
                prepare=arithmetic._prepare_materials,
            )
            if prepared is None:
                # W_jk = round(a_jk p / Delta_k), prepared once per plan.
                real_weights = torch.tensor(
                    [
                        [complex(c).real for c in row[1:m]]
                        for row in plan.coefficients
                    ],
                    dtype=torch.float64,
                )
                integers = torch.round(
                    real_weights
                    * torch.tensor(
                        [product_scale / scale for scale in scales],
                        dtype=torch.float64,
                    )
                ).to(torch.int64)
                prepared = (
                    integers.to(terms[0].device),
                    int(integers.abs().max()).bit_length(),
                )
                _store_constant(arithmetic.constant_cache, cache_key, prepared)
            weights, bits = prepared
            mixed = e.sum_integer_scalar_products(
                terms,
                weights,
                weight_scale=product_scale / scales[0],
                weight_bits=bits,
            )
            if mixed.scale != product_scale:
                mixed = e.reinterpret_at_scale(
                    mixed, product_scale, inplace=True
                )
            if not arithmetic.retain_ntt:
                mixed = e.ntt_domain_to_coefficient_domain(mixed)
            mixed = e.rescale_to_next_depth(mixed)
        for j, coefficients in enumerate(plan.coefficients):
            if integer_weights:
                block = mixed.select_batch(j)
            else:
                accumulator: Ciphertext | None = None
                for k in range(1, m):
                    baby = babies[k]
                    plaintext = _prepare_scalar(
                        e,
                        baby,
                        coefficients[k],
                        product_scale / baby.scale,
                        'ntt',
                        constant_cache=arithmetic.constant_cache,
                        prepare_materials=arithmetic._prepare_materials,
                    )
                    term = e.multiply_plaintext(baby, plaintext)
                    if term.scale != product_scale:
                        term = e.reinterpret_at_scale(
                            term, product_scale, inplace=True
                        )
                    accumulator = (
                        term
                        if accumulator is None
                        else e.add(accumulator, term)
                    )
                assert accumulator is not None
                if not arithmetic.retain_ntt:
                    accumulator = e.ntt_domain_to_coefficient_domain(
                        accumulator
                    )
                block = e.rescale_to_next_depth(accumulator)
            block = ops.add_scalar(block, coefficients[0])
            block_ntt = (
                block
                if block.polynomial_domain == 'ntt'
                else e.coefficient_domain_to_ntt_domain(block)
            )
            if j == 0:
                one = _prepare_scalar(
                    e,
                    block,
                    1.0,
                    giant_scale,
                    'ntt',
                    constant_cache=arithmetic.constant_cache,
                    prepare_materials=arithmetic._prepare_materials,
                )
                zero_term = e.multiply_plaintext(block_ntt, one)
            else:
                product = e.multiply(block_ntt, giants.pop(j))
                pending = (
                    product if pending is None else e.add(pending, product)
                )
        assert pending is not None and zero_term is not None
        pending = arithmetic.relinearize(
            pending,
            key,
            rescale=True,
            output_domain='ntt' if arithmetic.retain_ntt else 'coefficient',
        )
        if not arithmetic.retain_ntt:
            zero_term = e.ntt_domain_to_coefficient_domain(zero_term)
        result = e.add(pending, e.rescale_to_next_depth(zero_term))
        target_scale = arithmetic.target_scales[final]
        return e.reinterpret_at_scale(result, target_scale, inplace=True)

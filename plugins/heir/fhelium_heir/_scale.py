"""Actual-scale expressions of translated values.

FHElium records an actual scale $\\Delta$ on every value: a product has scale $\\Delta_a\\Delta_b$ and a rescale from depth $d$ divides by $\\rho_d=D_d/R_d$. Additive operations require bitwise-equal scales. Plaintext encoding scales and input encryption scales are free variables; an addition whose operands differ in a free variable fixes that variable so that the float64 evaluation, in FHElium's order of operations, yields equal scales. Variables that no addition constrains take their nominal value.
"""

from __future__ import annotations

import math
from itertools import count


class Node:
    __slots__ = ()


class Lit(Node):
    __slots__ = ("value",)

    def __init__(self, value: float) -> None:
        self.value = float(value)


class Var(Node):
    __slots__ = ("id", "nominal", "value")
    _ids = count()

    def __init__(self, nominal: float) -> None:
        self.id = next(Var._ids)
        self.nominal = float(nominal)
        self.value: float | None = None


class Mul(Node):
    __slots__ = ("a", "b")

    def __init__(self, a: Node, b: Node) -> None:
        self.a, self.b = a, b


class Div(Node):
    __slots__ = ("a", "divisor")

    def __init__(self, a: Node, divisor: float) -> None:
        self.a, self.divisor = a, divisor


def product(a: Node, b: Node) -> Node:
    if isinstance(a, Lit) and isinstance(b, Lit):
        return Lit(a.value * b.value)
    return Mul(a, b)


def quotient(a: Node, divisor: float) -> Node:
    if isinstance(a, Lit):
        return Lit(a.value / divisor)
    return Div(a, divisor)


def evaluate(node: Node) -> float:
    """Float64 value of ``node``; shared subexpressions are evaluated once."""
    memo: dict[int, float] = {}

    def value(item: Node) -> float:
        key = id(item)
        if key in memo:
            return memo[key]
        if isinstance(item, Lit):
            result = item.value
        elif isinstance(item, Var):
            if item.value is None:
                raise RuntimeError("scale variable is unresolved")
            result = item.value
        elif isinstance(item, Mul):
            result = value(item.a) * value(item.b)
        else:
            assert isinstance(item, Div)
            result = value(item.a) / item.divisor
        memo[key] = result
        return result

    return value(node)


def free(node: Node) -> dict[Var, int]:
    """Unresolved variables of ``node`` and their multiplicities as factors."""
    memo: dict[int, dict[Var, int]] = {}

    def counts(item: Node) -> dict[Var, int]:
        key = id(item)
        if key in memo:
            return memo[key]
        if isinstance(item, Var):
            result = {item: 1} if item.value is None else {}
        elif isinstance(item, Mul):
            result = dict(counts(item.a))
            for var, n in counts(item.b).items():
                result[var] = result.get(var, 0) + n
        elif isinstance(item, Div):
            result = counts(item.a)
        else:
            result = {}
        memo[key] = result
        return result

    return counts(node)


def resolve(node: Node) -> float:
    """Fix the free variables of ``node`` at their nominal values and evaluate it."""
    for var in free(node):
        var.value = var.nominal
    return evaluate(node)


_PREFERRED = 2.0**20


def equate(a: Node, b: Node) -> bool:
    """Fix free variables so that ``a`` and ``b`` evaluate equally; return whether they do.

    The solved variable occurs once, on one side only; variables with a nominal value of at least $2^{20}$ are preferred, so that small adjustment scales, whose encoding rounding is relatively large, keep their nominal powers of two.
    """
    fa, fb = free(a), free(b)
    candidates = [v for v, n in fa.items() if n == 1 and v not in fb] + [
        v for v, n in fb.items() if n == 1 and v not in fa
    ]
    if candidates:
        chosen = max(candidates, key=lambda v: (v.nominal >= _PREFERRED, v.id))
        for var in list(fa) + list(fb):
            if var is not chosen:
                var.value = var.nominal
        side, other = (a, b) if chosen in fa else (b, a)
        _solve(side, chosen, evaluate(other))
    else:
        resolve(a)
        resolve(b)
    return evaluate(a) == evaluate(b)


def _solve(side: Node, var: Var, target: float) -> None:
    var.value = 1.0
    unit = evaluate(side)
    guess = target / unit
    var.value = guess
    best, best_error = guess, abs(evaluate(side) - target)
    for _ in range(64):
        value = evaluate(side)
        if value == target:
            return
        direction = math.inf if value < target else -math.inf
        var.value = math.nextafter(var.value, direction)
        error = abs(evaluate(side) - target)
        if error < best_error:
            best, best_error = var.value, error
        if (evaluate(side) < target) != (value < target):
            # The scale stepped over the target.
            break
    var.value = best

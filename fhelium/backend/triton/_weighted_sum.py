r"""Fuse represented plaintext products and modular sums without temporary products."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import cast
from math import prod

import torch

from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.lowering import ExecBuilder
from fhelium.backend.resources import BoundResource
from fhelium.backend.rns.operations import (
    PlaintextTable,
    StackedPlaintexts,
    weighted_sum_operands,
)
from fhelium.ir._operations import OperationStructure, operation_structure

from ._expressions import (
    BoundGraph,
    Expr,
    InputLayout,
    ValueExpr,
    structured_value,
)
from ._pointwise import KernelLimitError, PointwisePlan, execution_parameters

# Selecting among more pointer arguments raises register use: on sm_120 a
# 511-term row used 118-127 registers per thread at 128 terms per launch and
# 40-62 at 16-64 terms.
# Ciphertext pointer arguments of one kernel, among which a term selects its
# ciphertext.
WEIGHTED_SUM_POINTERS = 96


def _batch_view(value: torch.Tensor, lead: int, batch, tail: int):
    """View ``value`` ``[*lead, *item batch, *tail]`` with the ciphertext batch, broadcasting a single-element item batch."""
    shape = value.shape
    item = shape[lead : len(shape) - tail]
    target = (*shape[:lead], *batch, *shape[len(shape) - tail :])
    if tuple(item) == tuple(batch):
        return value
    if prod(item) == 1:
        return value.view(
            *shape[:lead], *(1,) * len(batch), *shape[len(shape) - tail :]
        ).expand(target)
    return value.view(target)


def _strides(batch, inner: int, broadcast: bool) -> tuple[int, ...]:
    """Row-major strides of a contiguous ``[*batch, ...]`` item with ``inner`` elements per batch element."""
    strides = []
    step = inner
    for extent in reversed(batch):
        strides.append(0 if broadcast else step)
        step *= extent
    return tuple(reversed(strides))


def _value(number: int, layout: InputLayout) -> ValueExpr:
    return ValueExpr(
        tuple(
            Expr("input", data=(number, c)) for c in range(layout.components)
        ),
        layout.shape,
        layout.component_axis,
        -number - 1,
    )


def _with(value: ValueExpr, components) -> ValueExpr:
    return replace(value, components=tuple(components))


def _select(values: list[ValueExpr]) -> ValueExpr:
    return _with(
        values[0],
        (
            Expr("select", tuple(v.components[c] for v in values))
            for c in range(len(values[0].components))
        ),
    )


def _advance(value: ValueExpr, steps: dict[int, int]) -> ValueExpr:
    """Read a stacked or table operand bound at term 0 at term ``j + 1``."""

    def advance(expr: Expr) -> Expr:
        if expr.op == "input" and expr.data[0] in steps:
            return Expr(
                "indexed_input", data=(*expr.data, steps[expr.data[0]], 1)
            )
        if expr.op == "table_input":
            return Expr("table_input", data=(*expr.data[:3], 1))
        return expr

    return _with(value, (advance(e) for e in value.components))


@dataclass
class TritonWeightedSumImplementation:
    r"""Compute each group's sum $y_g=\sum_t c_t \tilde p_{g,t} R^{-1}$ in generated NTT/Montgomery loop kernels.

    One kernel evaluates term $t=0$ and loops over the remaining terms with a ``tl.range`` loop, so its products and source are generated once rather than per term. The ciphertext of iteration $t$ is selected among the ciphertext pointer arguments, at most ``max_pointers`` per kernel. A stacked plaintext operand is read at row $t$ through its term stride and a plaintext address table at word $tG+g$; both put the group $g$ on the launch grid, so one launch computes every group. List plaintexts use one launch per group with the same kernel. When a kernel exceeds ``max_pointers`` or the Montgomery call-site limit of generated kernels, or when the caller's ``term_chunk_size`` is smaller than the term count, consecutive term ranges are evaluated by successive launches, and each later launch adds its range to the stored partial sum. Every addition is reduced modulo each prime, so the result does not depend on the term partition. Dense and compressed plaintexts remain runtime operands; sparse implicit rows are loaded from their supplied Tensors.
    The implementation sets ``requires_request``: Compile selects it only when a caller names it or a fusion region requests it, and an unannotated weighted sum outside a region uses the native implementation.
    """

    name: str = "triton-montgomery-weighted-sum"
    operations: tuple[str, ...] = (
        "fhelium_rns.montgomery_weighted_sum",
        "fhelium_rns.montgomery_weighted_sums",
    )
    supports_in_place: bool = False
    requires_request: bool = True
    max_pointers: int = WEIGHTED_SUM_POINTERS

    def resource_requirements(self, invocation):
        return ()

    def _launch(
        self,
        builder,
        ciphertexts,
        plaintexts,
        layout,
        out,
        accumulate,
        parameters,
        radix,
    ):
        """Add terms ``ciphertexts`` to ``out`` (``accumulate``) or store their sum in it.

        ``plaintexts`` is ``("stacked", rows, step, implicit, implicit step)``, ``("table", table, implicit table, extent, item batch)`` or ``("list", items)`` with ``items`` the ``(rows, implicit)`` pair of each term; ``layout`` names the plaintext layout of each term.
        """
        inputs: list[torch.Tensor] = list(ciphertexts)
        layouts = [
            InputLayout(tuple(v.shape), tuple(v.stride()), True) for v in inputs
        ]

        def add(value: torch.Tensor, shape=None, strides=None) -> int:
            inputs.append(value)
            layouts.append(
                InputLayout(
                    tuple(value.shape) if shape is None else shape,
                    tuple(value.stride()) if strides is None else strides,
                )
            )
            return len(inputs) - 1

        count = len(ciphertexts)
        out_shape = tuple(out.shape)
        groups, batch = out_shape[1], out_shape[2:-2]
        rows = out_shape[-2]
        form = plaintexts[0]
        steps: dict[int, int] = {}
        if form == "stacked":
            _, value, step, implicit, implicit_step = plaintexts
            steps[add(value)] = step
            if implicit is not None:
                steps[add(implicit)] = implicit_step
        elif form == "table":
            _, table, implicit, extent, item_batch = plaintexts
            broadcast = item_batch == 1
            tables: list[tuple[int, int]] = []
            for words, inner in ((table, extent), (implicit, 1)):
                if words is None:
                    continue
                # The item layout is not a kernel input; its slot repeats the
                # table so input numbers stay aligned with ``inputs``.
                item = add(
                    words,
                    (groups, *batch, rows, inner),
                    (0, *_strides(batch, rows * inner, broadcast), inner, 1),
                )
                tables.append((item, add(words, (1, words.numel()), (0, 1))))
        else:
            _, items = plaintexts
            numbers: list[tuple[int, int | None]] = [
                (
                    add(rows_),
                    None if implicit is None else add(implicit),
                )
                for rows_, implicit in items
            ]
        if accumulate:
            accumulator = add(out)
            layouts[accumulator] = replace(
                layouts[accumulator], component_axis=True
            )
        dtype = inputs[0].dtype
        key = (
            dtype,
            inputs[0].device,
            tuple(layouts),
            form,
            layout,
            accumulate,
            parameters.stride(0),
            radix,
        )

        def build() -> PointwisePlan:
            values = [_value(i, layouts[i]) for i in range(len(layouts))]

            def term(operands: list[ValueExpr], kind: str) -> ValueExpr:
                name, attributes = (
                    ("fhelium_rns.multiply_plaintext", {})
                    if kind == "dense"
                    else (
                        "fhelium_rns.multiply_compressed_plaintext",
                        {"compression_layout": kind},
                    )
                )
                structure = operation_structure(
                    name, len(operands) + 1, attributes
                )
                return structured_value(
                    cast(OperationStructure, structure),
                    dict(enumerate(operands)),
                    0,
                    name,
                )

            if form == "stacked":
                first = [values[n] for n in steps]
                later = [_advance(v, steps) for v in first]
            elif form == "table":
                bits = 8 * dtype.itemsize
                first = [
                    ValueExpr(
                        (Expr("table_input", data=(item, words, bits, 0)),),
                        layouts[item].shape,
                        False,
                        -item - 1,
                    )
                    for item, words in tables
                ]
                later = [_advance(v, {}) for v in first]
            else:
                first = [values[n] for n in numbers[0] if n is not None]
                later = (
                    [
                        _select(
                            [values[cast(int, pair[k])] for pair in numbers[1:]]
                        )
                        for k in range(len(first))
                    ]
                    if count > 1
                    else []
                )
            initial = term([values[0], *first], layout[0])
            if accumulate:
                initial = _with(
                    initial,
                    (
                        Expr("add", (Expr("input", data=(accumulator, c)), e))
                        for c, e in enumerate(initial.components)
                    ),
                )
            total = initial
            if count > 1:
                if len(set(layout)) == 1:
                    body = term(
                        [_select([values[i] for i in range(1, count)]), *later],
                        layout[0],
                    )
                else:
                    # Terms of different plaintext layouts select whole
                    # term expressions.
                    body = _select(
                        [
                            term(
                                [values[j]]
                                + [
                                    values[n]
                                    for n in numbers[j]
                                    if n is not None
                                ],
                                layout[j],
                            )
                            for j in range(1, count)
                        ]
                    )
                width = len(initial.components)
                # One loop updates every component and reads each term once.
                arguments = (
                    *initial.components,
                    *(
                        Expr("add", (Expr("carry", data=(c,)), e))
                        for c, e in enumerate(body.components)
                    ),
                )
                total = _with(
                    initial,
                    (
                        Expr("loop", arguments, (count - 1, c, width))
                        for c in range(width)
                    ),
                )
            return PointwisePlan.build(
                BoundGraph(tuple(layouts), (total,), {0: total}),
                dtype=dtype,
                max_pointers=self.max_pointers,
                # Programs of the same coefficients of every group run
                # consecutively and share the ciphertext reads in L2.
                interleave=groups,
            )

        plan = builder.memo((type(self), key), build)
        plan.execute(
            tuple(inputs), parameters, radix, {plan.graph.outputs[0].root: out}
        )

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del resources
        if torch.version.hip is not None:
            raise ValueError(
                "Triton weighted sums currently require the CUDA backend"
            )
        ciphertexts, plaintexts, parameters = weighted_sum_operands(
            invocation, values
        )
        if any(
            value.ndim < 3 or value.shape != ciphertexts[0].shape
            for value in ciphertexts
        ):
            raise ValueError(
                "Weighted-sum ciphertexts require one shared [component, *batch, prime, coefficient] shape"
            )
        if isinstance(plaintexts, StackedPlaintexts):
            implicit = plaintexts.implicit
            payloads = (
                plaintexts.rows,
                None if implicit is None else implicit.unsqueeze(-1),
            )
        elif isinstance(plaintexts, PlaintextTable):
            # Table words are int64 addresses, not residues.
            payloads = ()
        else:
            payloads = tuple(
                t
                for p, _, i in plaintexts
                for t in (p, None if i is None else i.unsqueeze(-1))
            )
        parameters, radix = execution_parameters(
            invocation,
            (*ciphertexts, *(p for p in payloads if p is not None)),
            parameters,
            in_place=invocation.in_place,
        )
        if parameters.stride(1) != 1:
            raise ValueError(
                "Triton weighted-sum parameters require contiguous prime rows"
            )
        count = len(ciphertexts)
        chunk = int(invocation.attributes.get("term_chunk_size", count))
        if chunk <= 0:
            raise ValueError("Weighted-sum term chunk size must be positive")
        groups = int(invocation.attributes.get("group_count", 1))
        shape = ciphertexts[0].shape
        batch = tuple(shape[1:-2])
        # Group sums are written into their slices of one [component, group,
        # ...] result.
        result = torch.empty(
            (shape[0], groups, *shape[1:]),
            dtype=ciphertexts[0].dtype,
            device=ciphertexts[0].device,
        )
        # The group axis of every ciphertext view has stride 0.
        expanded = [
            c.unsqueeze(1).expand(shape[0], groups, *shape[1:])
            for c in ciphertexts
        ]

        def operands(start: int, stop: int, group: int):
            if isinstance(plaintexts, StackedPlaintexts):
                rows = plaintexts.rows
                implicit = plaintexts.implicit
                return (
                    "stacked",
                    _batch_view(rows[:, start], 1, batch, 2),
                    rows.stride(1),
                    None
                    if implicit is None
                    else _batch_view(
                        implicit[:, start].unsqueeze(-1), 1, batch, 2
                    ),
                    None if implicit is None else implicit.stride(1),
                )
            if isinstance(plaintexts, PlaintextTable):
                table = plaintexts.table
                words = count * groups
                return (
                    "table",
                    table[start * groups : stop * groups],
                    None
                    if plaintexts.layout != "strided_sparse"
                    else table[words + start * groups : words + stop * groups],
                    plaintexts.extent,
                    plaintexts.batch,
                )
            items = plaintexts[group * count + start : group * count + stop]
            return (
                "list",
                [
                    (
                        _batch_view(p.unsqueeze(0), 1, batch, 2),
                        None
                        if i is None
                        else _batch_view(i[None, ..., None], 1, batch, 2),
                    )
                    for p, _, i in items
                ],
            )

        if isinstance(plaintexts, (StackedPlaintexts, PlaintextTable)):
            kinds = (plaintexts.layout,) * groups * count
            launches = [(None, result, expanded)]
        else:
            kinds = tuple(layout for _, layout, _ in plaintexts)
            # One kernel serves every group of equal layouts; each launch
            # writes one group.
            launches = [
                (
                    g,
                    result[:, g : g + 1],
                    [c[:, :1] for c in expanded],
                )
                for g in range(groups)
            ]
        for group, out, cts in launches:
            start = 0
            while start < count:
                stop = min(start + chunk, count)
                while True:
                    try:
                        self._launch(
                            builder,
                            cts[start:stop],
                            operands(start, stop, group or 0),
                            kinds[
                                (group or 0) * count + start : (group or 0)
                                * count
                                + stop
                            ],
                            out,
                            start > 0,
                            parameters,
                            radix,
                        )
                        break
                    except KernelLimitError:
                        if stop - start == 1:
                            raise
                        # Later ranges keep the reduced length, so equal
                        # ranges share one kernel.
                        chunk = (stop - start + 1) // 2
                        stop = start + chunk
                start = stop
        if invocation.operation == "fhelium_rns.montgomery_weighted_sums":
            return (result,)
        return (result.squeeze(1),)

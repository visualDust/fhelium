"""Schedule NTT endpoints, pure expressions, and synchronized native interiors."""

from __future__ import annotations

import re

import hashlib
import linecache
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from math import prod
from typing import Any, cast

import torch

from fhelium.backend.ntt._stages import NttStages, endpoint_stages
from fhelium.config.ntt import NttBackendPolicy
from fhelium.backend.fusion import FusedRegion, RegionOperation, RegionValue

from ._expressions import (
    Anchor,
    BoundGraph,
    Emitter,
    Expr,
    KernelArguments,
    ValueExpr,
)
from ._budget import (
    DEFAULT_KERNEL_BUDGET,
    KernelBudget,
    indivisible_kernel,
    within_budget,
)
from ._launch import PreparedKernel
from ._layout import check_ntt_layouts
from ._ntt_codegen import (
    StageEmitter,
    compile_endpoint,
    radix2_elements,
    radix2_geometry,
    radix2_program,
    radix2_warps,
    round_bits,
)


_INVERSE = frozenset(
    {
        "fhelium_ntt.ntt_montgomery_to_coefficient_standard",
        "fhelium_ntt.ntt_montgomery_to_coefficient_montgomery",
    }
)


def _inverse(anchor: Anchor) -> bool:
    return anchor.operation.name in _INVERSE


def _anchor_leaves(expressions: tuple[Expr, ...]) -> tuple[Expr, ...]:
    leaves: dict[Expr, None] = {}
    visited: set[int] = set()

    def visit(expr):
        if id(expr) in visited:
            return
        visited.add(id(expr))
        if expr.op == "anchor":
            leaves[expr] = None
        else:
            for argument in expr.args:
                visit(argument)

    for expr in expressions:
        visit(expr)
    return tuple(leaves)


@dataclass(frozen=True)
class _Endpoint:
    anchor: int
    start: int
    end: int
    tiled: bool
    prologue: bool
    epilogue: bool
    transform: bool = True

    def partition(self, n: int, inverse: bool) -> tuple[int, int | None]:
        if not self.transform:
            return 1, 1
        log_n = n.bit_length() - 1
        width = 1 << (self.end - self.start)
        return width, None if self.tiled else 1 << (
            self.start if inverse else log_n - self.end
        )


@dataclass(frozen=True)
class _Step:
    endpoints: tuple[_Endpoint, ...]
    native: bool = False


def _steps(
    graph: BoundGraph, schedules: tuple[NttStages, ...]
) -> tuple[_Step, ...]:
    """Schedule stage dependencies and combine ready coefficient partitions."""
    return _schedule(
        graph.anchors[0].source.shape[-1],
        tuple(_inverse(anchor) for anchor in graph.anchors),
        tuple(
            frozenset(
                e.data[0] for e in _anchor_leaves(anchor.source.components)
            )
            for anchor in graph.anchors
        ),
        schedules,
    )


def _schedule(
    n: int,
    inverse: tuple[bool, ...],
    predecessors: tuple[frozenset[int], ...],
    schedules: tuple[NttStages, ...],
) -> tuple[_Step, ...]:
    nodes: list[_Endpoint] = []
    chains: list[list[int]] = []
    dependencies: dict[int, set[int]] = {}
    for ordinal, schedule in enumerate(schedules):
        chain = []
        for part, (start, end, tiled) in enumerate(schedule.intervals):
            index = len(nodes)
            nodes.append(
                _Endpoint(
                    ordinal,
                    start,
                    end,
                    tiled,
                    part == 0,
                    part == len(schedule.intervals) - 1,
                    not schedule.whole,
                )
            )
            dependencies[index] = {chain[-1]} if chain else set()
            chain.append(index)
        chains.append(chain)
    for ordinal, chain in enumerate(chains):
        dependencies[chain[0]].update(
            chains[producer][-1] for producer in predecessors[ordinal]
        )
    generated = {
        index
        for index, node in enumerate(nodes)
        if node.prologue or node.epilogue
    }
    partitions = {
        index: node.partition(n, inverse[node.anchor])
        for index, node in enumerate(nodes)
        if index in generated
    }
    completed: set[int] = set()
    steps: list[_Step] = []

    def cluster(consumer: int, ready: set[int]) -> list[int]:
        partition = partitions[consumer]
        selected: list[int] = []
        available = set(completed)

        def extend(index):
            missing = dependencies[index] - available
            if not missing or not missing <= ready:
                return False
            if any(
                not nodes[p].epilogue
                or p not in generated
                or partitions[p] != partition
                for p in missing
            ):
                return False
            for producer in sorted(missing):
                selected.append(producer)
                available.add(producer)
            selected.append(index)
            available.add(index)
            return True

        if not extend(consumer):
            return []
        while True:
            extended = False
            for index, node in enumerate(nodes):
                if (
                    index in available
                    or not node.prologue
                    or partitions[index] != partition
                ):
                    continue
                missing = dependencies[index] - available
                if not (dependencies[index] & set(selected)):
                    continue
                if not missing:
                    selected.append(index)
                    available.add(index)
                    extended = True
                elif extend(index):
                    extended = True
            if not extended:
                return selected

    while len(completed) < len(nodes):
        ready = {
            index
            for index in range(len(nodes))
            if index not in completed and dependencies[index] <= completed
        }
        choices = [
            cluster(index, ready)
            for index, node in enumerate(nodes)
            if index not in completed and node.prologue
        ]
        selected = max(choices, key=len, default=[])
        if selected:
            steps.append(_Step(tuple(nodes[index] for index in selected)))
            completed.update(selected)
            continue
        # Advance unfinished branches before materializing their ready ends,
        # allowing a join to consume several producer endpoints together.
        index = min(ready, key=lambda index: (nodes[index].epilogue, index))
        node = nodes[index]
        steps.append(_Step((node,), index not in generated))
        completed.add(index)
    return tuple(steps)


def _limit_steps(
    steps: tuple[_Step, ...], limit: int | None
) -> tuple[_Step, ...]:
    if limit is None:
        return steps
    return tuple(
        part
        for step in steps
        for part in (
            (step,)
            if step.native
            else tuple(
                _Step(step.endpoints[start : start + limit])
                for start in range(0, len(step.endpoints), limit)
            )
        )
    )


def _fusion_qualified(region: FusedRegion, max_endpoints: int | None) -> bool:
    """Require a generated expression group when whole or unresolved anchors occur.

    Semantic matching is independent of this qualification. A complete native
    transform contributes no generated operation, and wrapping separate single
    expressions around it does not establish fusion. Known stage partitions use
    the execution scheduler; unresolved geometry proves only local expression
    groups. This is an eligibility check, not a latency estimate.
    """
    from fhelium.backend.ntt._selection import select_operation_policy
    from ._layout import generated_structure

    from ._matching import transform

    operations = region.operations
    anchors = tuple(op for op in operations if transform(op))
    if not anchors:
        return True
    schedules = []
    sizes = []
    inverse = []
    for op in anchors:
        shape = op.operands[0].shape
        dimension = op.operands[0].state.get("ring_dimension")
        n = (
            shape[-1]
            if shape is not None
            else dimension
            if isinstance(dimension, int)
            else None
        )
        log_n = n.bit_length() - 1 if n is not None else None
        policy = select_operation_policy(op, log_n=log_n)
        direction = op.name in _INVERSE
        schedules.append(
            endpoint_stages(policy, log_n, direction)
            if policy is not None
            else None
        )
        sizes.append(n)
        inverse.append(direction)
    if all(plan is not None and not plan.whole for plan in schedules):
        return True

    selected = set(operations)
    anchor_ids: dict[RegionOperation, int] = {
        op: index for index, op in enumerate(anchors)
    }

    @lru_cache(maxsize=None)
    def expression(
        value: RegionValue,
    ) -> tuple[frozenset[RegionOperation], frozenset[int]]:
        owner = value.owner
        if owner is None or owner not in selected:
            return frozenset(), frozenset()
        if owner in anchor_ids:
            return frozenset(), frozenset((anchor_ids[owner],))
        nodes: set[RegionOperation] = set()
        dependencies: set[int] = set()
        for operand in owner.operands:
            pure, prior = expression(operand)
            nodes.update(pure)
            dependencies.update(prior)
        # Component extraction is a storage view rather than a generated compute.
        structure = generated_structure(owner)
        if structure is not None and structure.layout not in (
            "select",
            "transform",
        ):
            nodes.add(owner)
        return frozenset(nodes), frozenset(dependencies)

    inputs = tuple(expression(op.operands[0]) for op in anchors)
    prefix_nodes = frozenset().union(*(nodes for nodes, _ in inputs))
    outputs = tuple(expression(value) for value in region.outputs)
    if (
        all(plan is not None and plan.intervals for plan in schedules)
        and len(set(sizes)) == 1
    ):
        steps = _limit_steps(
            _schedule(
                sizes[0],
                tuple(inverse),
                tuple(deps for _, deps in inputs),
                tuple(schedules),
            ),
            max_endpoints,
        )
        completed = {
            endpoint.anchor: order
            for order, endpoint in enumerate(
                e for step in steps for e in step.endpoints if e.epilogue
            )
        }
        first = min(completed, key=completed.__getitem__)
        stores: list[set[RegionOperation]] = [set() for _ in anchors]
        for nodes, dependencies in outputs:
            ready = max(dependencies, key=completed.__getitem__, default=first)
            # Recomputing an already materialized prologue for an external use
            # must not turn two separate singleton expressions into a gain.
            stores[ready].update(nodes - prefix_nodes)
        for step in steps:
            if step.native:
                continue
            group: set[RegionOperation] = set()
            for endpoint in step.endpoints:
                if endpoint.transform:
                    group.add(anchors[endpoint.anchor])
                if endpoint.prologue:
                    group.update(inputs[endpoint.anchor][0])
                if endpoint.epilogue:
                    group.update(stores[endpoint.anchor])
            if len(group) >= 2:
                return True
        return False

    # Unknown schedules never count as generated transforms. Pointwise chains
    # remain provable without concrete tables, shapes or stage partitions.
    decomposed = {
        i
        for i, plan in enumerate(schedules)
        if plan is not None and not plan.whole
    }
    if any(
        len(nodes) >= 2 or bool(nodes) and i in decomposed
        for i, (nodes, _) in enumerate(inputs)
    ):
        return True
    groups: dict[frozenset[int], set[RegionOperation]] = {}
    for nodes, dependencies in outputs:
        group = groups.setdefault(dependencies, set())
        group.update(nodes - prefix_nodes)
        if (
            len(group) >= 2
            or group
            and dependencies
            and dependencies <= decomposed
        ):
            return True
    return False


def _prior_leaves(
    graph: BoundGraph, step: _Step, stores: tuple[tuple[ValueExpr, ...], ...]
) -> tuple[Expr, ...]:
    available = {endpoint.anchor for endpoint in step.endpoints}
    expressions = []
    for endpoint in step.endpoints:
        if endpoint.prologue:
            expressions.extend(graph.anchors[endpoint.anchor].source.components)
        if endpoint.epilogue:
            expressions.extend(
                e for value in stores[endpoint.anchor] for e in value.components
            )
    return tuple(
        e
        for e in _anchor_leaves(tuple(expressions))
        if e.data[0] not in available
    )


@dataclass(frozen=True)
class _Kernel:
    """One generated endpoint kernel with its argument order and scalar values.

    ``source`` uses runtime layout arguments: data
    strides, row counts and batch extents enter as int64 arguments listed in
    ``scalars``. ``inputs`` lists the region input numbers the kernel reads,
    in parameter order.
    """

    source: str
    inputs: tuple[int, ...]
    scalars: tuple[int, ...]
    elements: int

    @property
    def loads(self) -> int:
        """Return the number of coefficient loads in ``source``."""
        return len(_ELEMENT_LOAD.findall(self.source))


_ELEMENT_LOAD = re.compile(
    r"= tl\.load\((?!twiddles|roots|rns_parameters)[^\n]*\bindex\b"
)


def _source(
    graph: BoundGraph,
    schedules: tuple[NttStages, ...],
    step: _Step,
    stores: tuple[tuple[ValueExpr, ...], ...],
    writes: tuple[int, ...],
    bits: int,
) -> _Kernel:
    """Generate one step at its interval's program size within the load budget.

    Every coefficient load of a program may be issued ahead of the arithmetic
    that consumes it, so a program holds up to ``elements x loads`` values;
    prologues and epilogues that combine many operands use smaller programs.
    """
    first = step.endpoints[0]
    elements = radix2_elements(
        1,
        bits,
        radix2_program(first.end - first.start, first.tiled, bits)
        if first.transform
        else None,
    )
    while True:
        kernel = _source_at(
            graph, schedules, step, stores, writes, elements, bits
        )
        smaller = radix2_elements(kernel.loads, bits, elements)
        if smaller == elements:
            return kernel
        elements = smaller


def _source_at(
    graph: BoundGraph,
    schedules: tuple[NttStages, ...],
    step: _Step,
    stores: tuple[tuple[ValueExpr, ...], ...],
    writes: tuple[int, ...],
    elements: int,
    bits: int,
) -> _Kernel:
    rows, n = graph.anchors[0].source.shape[-2:]
    batches = prod(graph.anchors[0].source.batch_shape)
    # Programs enumerate the common transform batch; operands read their
    # broadcast elements of it.
    names = KernelArguments(
        graph.layouts, {"batch": tuple(graph.anchors[0].source.batch_shape)}
    )
    rows_name = names.scalar("rows", rows)
    leaves = _prior_leaves(graph, step, stores)
    prior_ids = tuple(sorted({expr.data[0] for expr in leaves}))
    scratch_ids = tuple(
        sorted(
            set(prior_ids)
            | {e.anchor for e in step.endpoints if not e.prologue}
            | set(writes)
        )
    )
    output_values = tuple(
        value
        for e in step.endpoints
        if e.epilogue
        for value in stores[e.anchor]
    )
    # Local names keep the source independent of anchor ordinals and output
    # roots so that structurally equal steps share one compiled kernel.
    scratch_names = {
        ordinal: f"scratch{k}" for k, ordinal in enumerate(scratch_ids)
    }
    output_names = {
        value.root: f"out{k}" for k, value in enumerate(output_values)
    }
    transforms = tuple(e.anchor for e in step.endpoints if e.transform)
    table_names = {ordinal: f"t{k}" for k, ordinal in enumerate(transforms)}

    def planar(ordinal: int, component: int, count: int, index: str) -> str:
        return (
            f"(({component * count} + batch) * {rows_name} + row) * N + {index}"
        )

    lines = [
        "batch = tl.program_id(1).to(tl.int64)",
        "row = tl.program_id(2).to(tl.int64)",
        "q = (tl.load(rns_parameters + row * PARAM_ROW_STRIDE).to(tl.int64) >> 1)",
        "k = tl.load(rns_parameters + 3 * PARAM_STRIDE + row * PARAM_ROW_STRIDE).to(tl.int64) | (tl.load(rns_parameters + 4 * PARAM_STRIDE + row * PARAM_ROW_STRIDE).to(tl.int64) << (RADIX // 2))",
        "r2 = tl.load(rns_parameters + 5 * PARAM_STRIDE + row * PARAM_ROW_STRIDE).to(tl.int64)",
        "ninv = tl.load(rns_parameters + 7 * PARAM_STRIDE + row * PARAM_ROW_STRIDE).to(tl.int64)",
    ]
    first = step.endpoints[0]
    if first.transform:
        stage = StageEmitter(
            n=n,
            start=first.start,
            end=first.end,
            inverse=_inverse(graph.anchors[first.anchor]),
            tiled=first.tiled,
            radix=schedules[first.anchor].radix,
            elements=elements,
            bits=bits,
        )
        indices = stage.indices()
        segment_index = stage.segment_index
        lines.extend(stage.lines)
        # A radix-2 program covers one contiguous block of coefficients.
        # Outputs that read no transform result use it in coefficient order,
        # so their operand loads and stores span whole sectors.
        block = stage.slots << stage.bits if stage.radix == 2 else None
    else:
        block = None
        segment_index = True
        # Whole transforms own every butterfly and representation transition.
        # Their generated ends evaluate only coefficient-wise expressions.
        indices = ("index",)
        lines.extend(
            (
                "index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)",
                "mask = index < N",
            )
        )
    # Each lane carries the completed anchors in this kernel. Earlier transforms
    # that still have consumers are read from their prepared storage instead.
    # Their loads are placed before the first use, so that a program does not
    # hold every earlier result in registers across its butterflies.
    overrides: list[dict[Expr, str]] = [{} for _ in indices]
    prior_loads: dict[str, str] = {}
    for lane, index in enumerate(indices):
        for expr in leaves:
            ordinal, component = expr.data
            count = prod(graph.anchors[ordinal].result.batch_shape)
            name = f"prior_{lane}_{scratch_names[ordinal]}_{component}"
            prior_loads[name] = (
                f"{name} = tl.load({scratch_names[ordinal]} + {planar(ordinal, component, count, index)}, mask=mask, other=0).to(tl.int64)"
            )
            overrides[lane][expr] = name

    flat_defined = False
    for position, endpoint in enumerate(step.endpoints):
        ordinal = endpoint.anchor
        anchor = graph.anchors[ordinal]
        stage = None
        if endpoint.transform:
            table = table_names[ordinal]
            stage = StageEmitter(
                n=n,
                start=endpoint.start,
                end=endpoint.end,
                inverse=_inverse(anchor),
                tiled=endpoint.tiled,
                radix=schedules[ordinal].radix,
                twiddle_encoding=schedules[ordinal].twiddle_encoding,
                prefix=f"a{position}_",
                elements=elements,
                bits=bits,
            )
            lines.extend(
                (
                    f"twiddles = {table}_twiddles",
                    f"TWIDDLE_STRIDE = {table}_TSTRIDE",
                    f"TWIDDLE_ELEMENT_STRIDE = {table}_TESTRIDE",
                )
            )
            if schedules[ordinal].twiddle_encoding == "shoup32":
                lines.append(f"TWIDDLE_WORD_STRIDE = {table}_TWSTRIDE")
            if schedules[ordinal].radix:
                lines.extend(
                    (
                        f"roots = {table}_roots",
                        f"ROOT_STRIDE = {table}_RSTRIDE",
                        f"ROOT_ELEMENT_STRIDE = {table}_RESTRIDE",
                    )
                )
        # The stage's twiddle loads depend only on the program position, so
        # they are issued here, ahead of the coefficient loads and butterflies.
        preload = len(lines)
        emitter = Emitter(graph.layouts, names, segment_index=segment_index)
        cursor = 0

        def emit(expr, lane):
            nonlocal cursor
            value = emitter.emit(
                expr, indices[lane], "row", "batch", overrides[lane]
            )
            lines.extend(emitter.lines[cursor:])
            cursor = len(emitter.lines)
            return value

        transformed = []
        for component, expression in enumerate(anchor.source.components):
            loaded = []
            for lane, index in enumerate(indices):
                if endpoint.prologue:
                    value = emit(expression, lane)
                    if (
                        stage is not None
                        and anchor.operation.name
                        == "fhelium_ntt.coefficient_standard_to_ntt_montgomery"
                    ):
                        converted = stage.name("montgomery")
                        lines.append(
                            f"{converted} = montgomery_mul({value}, r2, q, k, RADIX)"
                        )
                        value = converted
                else:
                    value = (
                        stage.name("input")
                        if stage is not None
                        else f"a{position}_input_{component}_{lane}"
                    )
                    lines.append(
                        f"{value} = tl.load({scratch_names[ordinal]} + {planar(ordinal, component, batches, index)}, mask=mask, other=0).to(tl.int64)"
                    )
                loaded.append(value)
            if stage is None:
                transformed.append(tuple(loaded))
            else:
                transformed.append(stage.transform(tuple(loaded)))
                lines.extend(stage.lines)
                stage.lines.clear()
        if stage is not None:
            lines[preload:preload] = stage.preloads
        # Rows that a forward transform reuses skip its passes; its last pass
        # reads them from the reused value at the positions it stores.
        reused = None
        if anchor.reuse is not None:
            start, count = cast(tuple[int, int], anchor.reuse_rows)
            begin = preload + (len(stage.preloads) if stage is not None else 0)
            body = lines[begin:]
            del lines[begin:]
            first_row = names.scalar(f"reuse_start{position}", start)
            end_row = names.scalar(f"reuse_end{position}", start + count)
            reused = f"reused{position}"
            lines.append(f"{reused} = (row >= {first_row}) & (row < {end_row})")
            if endpoint.epilogue:
                reader = Emitter(
                    graph.layouts,
                    names,
                    prefix=f"reuse{position}_",
                    segment_index=segment_index,
                )
                selected = []
                lines.append(f"if {reused}:")
                for component, expression in enumerate(anchor.reuse.components):
                    names_ = []
                    for lane, index in enumerate(indices):
                        mark = len(reader.lines)
                        value = reader.emit(expression, index, "row", "batch")
                        lines.extend(
                            "    " + line for line in reader.lines[mark:]
                        )
                        name = f"a{position}_reused_{component}_{lane}"
                        lines.append(f"    {name} = {value}")
                        names_.append(name)
                    selected.append(tuple(names_))
                lines.append("else:")
                lines.extend("    " + line for line in body)
                for component, values in enumerate(transformed):
                    for lane, value in enumerate(values):
                        lines.append(
                            f"    {selected[component][lane]} = {value}"
                        )
                transformed = selected
            else:
                lines.extend(body)
                begin = len(lines) - len(body)
        for lane, index in enumerate(indices):
            for component, values in enumerate(transformed):
                value = values[lane]
                if endpoint.epilogue and stage is not None and _inverse(anchor):
                    normalized = stage.name("normalized")
                    lines.append(
                        f"{normalized} = montgomery_mul({value}, ninv, q, k, RADIX)"
                    )
                    value = normalized
                    if (
                        anchor.operation.name
                        == "fhelium_ntt.ntt_montgomery_to_coefficient_standard"
                    ):
                        standard = stage.name("standard")
                        lines.extend(
                            (
                                f"{standard} = montgomery_reduce({value}, q, k, RADIX)",
                                f"{standard} = tl.where({standard} < q, {standard}, {standard} - q)",
                            )
                        )
                        value = standard
                if endpoint.epilogue:
                    overrides[lane][anchor.result.components[component]] = value
                if ordinal in writes:
                    lines.append(
                        f"tl.store({scratch_names[ordinal]} + {planar(ordinal, component, batches, index)}, {value}, mask=mask)"
                    )
        if reused is not None and not endpoint.epilogue:
            body = lines[begin:]
            del lines[begin:]
            lines.append(f"if {reused} == 0:")
            lines.extend("    " + line for line in body)
        if endpoint.epilogue:
            # Rebuild the cache after the transform, so its input expressions do
            # not bypass a completed anchor when an output shares a subexpression.
            emitter = Emitter(graph.layouts, names, segment_index=segment_index)
            cursor = 0
            contiguous = [
                output
                for output in stores[ordinal]
                if block is not None and not _anchor_leaves(output.components)
            ]
            for lane, index in enumerate(indices):
                for output in stores[ordinal]:
                    if any(output is c for c in contiguous):
                        continue
                    for component, expression in enumerate(output.components):
                        value = emit(expression, lane)
                        lines.append(
                            f"tl.store({output_names[output.root]} + {planar(ordinal, component, batches, index)}, {value}, mask=mask)"
                        )
            if contiguous:
                if not flat_defined:
                    flat_defined = True
                    lines.extend(
                        (
                            f"flat = tl.program_id(0).to(tl.int64) * {block} + tl.arange(0, {block})",
                            "flat_mask = flat < N",
                        )
                    )
                flat = Emitter(graph.layouts, names, segment_index=True)
                for output in contiguous:
                    for component, expression in enumerate(output.components):
                        start = len(flat.lines)
                        value = flat.emit(
                            expression,
                            "flat",
                            "row",
                            "batch",
                            None,
                            "flat_mask",
                        )
                        lines.extend(flat.lines[start:])
                        lines.append(
                            f"tl.store({output_names[output.root]} + {planar(ordinal, component, batches, 'flat')}, {value}, mask=flat_mask)"
                        )
    if prior_loads:
        pattern = re.compile(r"\bprior_\w+")
        placed: list[str] = []
        statement = 0
        for line in lines:
            # A first use may sit inside a branch or loop body, such as a
            # selected MAC term. Its load precedes the enclosing top-level
            # statement, so it is defined for every later use.
            if not line.startswith((" ", "else:", "elif ")):
                statement = len(placed)
            for name in pattern.findall(line):
                load = prior_loads.pop(name, None)
                if load is not None:
                    placed.insert(statement, load)
                    statement += 1
            placed.append(line)
        lines = placed
    arguments = [
        *names.pointer_parameters,
        *(scratch_names[i] for i in scratch_ids),
        *(output_names[v.root] for v in output_values),
        *(
            name
            for ordinal in transforms
            for table in (table_names[ordinal],)
            for name in (
                f"{table}_twiddles",
                *((f"{table}_roots",) if schedules[ordinal].radix else ()),
                f"{table}_TSTRIDE: tl.constexpr",
                f"{table}_TESTRIDE: tl.constexpr",
                *(
                    (f"{table}_TWSTRIDE: tl.constexpr",)
                    if schedules[ordinal].twiddle_encoding == "shoup32"
                    else ()
                ),
                *(
                    (
                        f"{table}_RSTRIDE: tl.constexpr",
                        f"{table}_RESTRIDE: tl.constexpr",
                    )
                    if schedules[ordinal].radix
                    else ()
                ),
            )
        ),
        "rns_parameters",
        "PARAM_STRIDE: tl.int64",
        "PARAM_ROW_STRIDE: tl.int64",
        "RADIX: tl.constexpr",
        "N: tl.constexpr",
        "BLOCK: tl.constexpr",
        *names.scalar_parameters,
    ]
    source = (
        "def endpoint("
        + ", ".join(arguments)
        + "):\n"
        + "\n".join("    " + line for line in lines)
        + "\n"
    )
    return _Kernel(
        source, tuple(names.inputs), tuple(names.scalar_values), elements
    )


@lru_cache(maxsize=1024)
def _kernel(source: str) -> Any:
    return compile_endpoint(source)


def _plan_steps(
    graph, schedules, steps, stores, output_roots, kernel_budget, bits
):
    """Bound generated endpoint groups and recompute their scratch liveness."""
    aliases = {
        i: value.root
        for i, anchor in enumerate(graph.anchors)
        for value in output_roots
        if value.root == anchor.result.root
    }
    sources = {}
    while True:
        writes = []
        required = []
        prior_ids = []
        for position, step in enumerate(steps):
            prior = tuple(
                sorted({e.data[0] for e in _prior_leaves(graph, step, stores)})
            )
            prior_ids.append(prior)
            emitted = []
            for endpoint in step.endpoints:
                ordinal = endpoint.anchor
                if not endpoint.epilogue:
                    emitted.append(ordinal)
                    continue
                future = tuple(
                    expr
                    for later in steps[position + 1 :]
                    for expr in _prior_leaves(graph, later, stores)
                )
                if any(e.data[0] == ordinal for e in future):
                    emitted.append(ordinal)
            # An escaped anchor is stored through its output alias at this step.
            emitted = tuple(
                i
                for i in emitted
                if i not in aliases
                or not any(e.anchor == i and e.epilogue for e in step.endpoints)
            )
            writes.append(emitted)
            required.append(
                set(prior)
                | {e.anchor for e in step.endpoints if not e.prologue}
                | set(emitted)
                | {
                    i
                    for i in aliases
                    if any(e.anchor == i and e.epilogue for e in step.endpoints)
                }
            )
        kernels = []
        for position, step in enumerate(steps):
            if step.native:
                kernels.append(None)
                continue
            key = (step, writes[position])
            kernel = sources.get(key)
            if kernel is None:
                kernel = _source(
                    graph, schedules, step, stores, writes[position], bits
                )
                sources[key] = kernel
            if not within_budget(kernel.source, kernel_budget):
                if len(step.endpoints) < 2:
                    raise indivisible_kernel(kernel.source, kernel_budget)
                middle = len(step.endpoints) // 2
                steps = (
                    *steps[:position],
                    _Step(step.endpoints[:middle]),
                    _Step(step.endpoints[middle:]),
                    *steps[position + 1 :],
                )
                break
            kernels.append(kernel)
        else:
            return steps, writes, required, prior_ids, kernels


def _shared_outputs(graph, steps, stores, writes, prior_ids, last_use, aliases):
    """Select outputs whose leading storage can hold an anchor's scratch.

    An anchor whose last use is its own epilogue step loads its scratch
    elements in each program before that program stores the epilogue outputs
    at the same planar positions, ``((c * B + b) * rows + row) * N + i``. Its
    scratch may therefore occupy the leading elements of one of those outputs
    when no other step stores that output and no other endpoint reads the
    scratch there. Pass outputs then overwrite the dirty intermediate lines
    in L2 instead of adding a second buffer to the written-back footprint.
    """
    owners: dict[int, list[int]] = {}
    for ordinal, values in enumerate(stores):
        for value in values:
            owners.setdefault(value.root, []).append(ordinal)
    taken = set(aliases.values())
    shared = {}
    for position, step in enumerate(steps):
        if step.native:
            continue
        for endpoint in step.endpoints:
            ordinal = endpoint.anchor
            if (
                not endpoint.epilogue
                or endpoint.prologue
                or ordinal in aliases
                or last_use.get(ordinal) != position
                or ordinal in writes[position]
                or ordinal in prior_ids[position]
            ):
                continue
            size = prod(graph.anchors[ordinal].result.shape)
            for value in stores[ordinal]:
                if (
                    value.root not in taken
                    and owners[value.root] == [ordinal]
                    and prod(value.shape) >= size
                ):
                    shared[ordinal] = value.root
                    taken.add(value.root)
                    break
    return shared


def _execution_call(source, filename, namespace):
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(True),
        filename,
    )
    exec(compile(source, filename, "exec"), namespace)
    return namespace.pop("execute")


@dataclass(frozen=True)
class NttExecution:
    """Execute dependency-selected endpoints with live tables and planned storage."""

    graph: BoundGraph
    schedules: tuple[NttStages, ...]
    steps: tuple[_Step, ...]
    output_roots: tuple[ValueExpr, ...]
    stores: tuple[tuple[ValueExpr, ...], ...]
    dtype: torch.dtype
    device: torch.device
    table_strides: tuple[tuple[tuple[int, ...], ...], ...]
    complete: tuple[Callable | None, ...]
    kernel_budget: KernelBudget = DEFAULT_KERNEL_BUDGET
    _call: Callable = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        graph = self.graph
        rows, n = graph.anchors[0].source.shape[-2:]
        batches = prod(graph.anchors[0].source.batch_shape)
        aliases = {
            i: value.root
            for i, anchor in enumerate(graph.anchors)
            for value in self.output_roots
            if value.root == anchor.result.root
        }
        bits = round_bits(self.dtype.itemsize)
        steps, writes, required, prior_ids, sources = _plan_steps(
            graph,
            self.schedules,
            self.steps,
            self.stores,
            self.output_roots,
            self.kernel_budget,
            bits,
        )
        object.__setattr__(self, "steps", steps)
        last_use = {
            i: position for position, ids in enumerate(required) for i in ids
        }
        shared = _shared_outputs(
            graph, steps, self.stores, writes, prior_ids, last_use, aliases
        )
        namespace = {
            "empty": torch.empty,
            "dtype": self.dtype,
            "device": self.device,
            "device_scope": torch.cuda.device,
            "current_stream": torch.cuda.current_stream,
        }
        lines = ["def execute(values, tables):"]
        for value in self.output_roots:
            lines.append(
                f"    output_{value.root} = empty({value.shape!r}, dtype=dtype, device=device)"
            )
        for ordinal, root in aliases.items():
            lines.append(f"    scratch{ordinal} = output_{root}")
        lines.extend(
            (
                "    with device_scope(device):",
                "        stream = current_stream(device).cuda_stream",
            )
        )
        allocated = set(aliases)
        radix = 32 if self.dtype == torch.int32 else 62
        for position, step in enumerate(self.steps):
            for ordinal in sorted(required[position] - allocated):
                shape = graph.anchors[ordinal].result.shape
                if ordinal in shared:
                    lines.append(
                        f"        scratch{ordinal} = output_{shared[ordinal]}.view(-1)[:{prod(shape)}].view({shape!r})"
                    )
                else:
                    lines.append(
                        f"        scratch{ordinal} = empty({shape!r}, dtype=dtype, device=device)"
                    )
                allocated.add(ordinal)
            if step.native:
                endpoint = step.endpoints[0]
                ordinal = endpoint.anchor
                anchor = graph.anchors[ordinal]
                table = anchor.table_indices
                symbol = f"native_{position}"
                if self.schedules[ordinal].whole:
                    namespace[symbol] = self.complete[ordinal]
                    operands = [
                        f"scratch{ordinal}",
                        *(f"tables[{i}]" for i in table),
                    ]
                    args = ["(" + ", ".join(operands) + ")"]
                else:
                    # Only fixed-radix schedules have synchronized interiors.
                    namespace[symbol] = (
                        torch.ops.fhelium_ntt_ops.fixed_radix_ntt_stage_range_
                    )
                    args = [
                        f"scratch{ordinal}",
                        f"tables[{table[1]}]",
                        f"tables[{table[2]}]",
                        f"tables[{table[0]}]",
                        repr(_inverse(anchor)),
                        str(endpoint.start),
                        str(endpoint.end),
                    ]
                lines.append(f"        {symbol}({', '.join(args)})")
            else:
                first = step.endpoints[0]
                width, spacing = first.partition(
                    n, _inverse(graph.anchors[first.anchor])
                )
                radix2 = (
                    first.transform
                    and self.schedules[first.anchor].radix is None
                )
                kernel = sources[position]
                grid = (
                    radix2_geometry(n, first.start, first.end, kernel.elements)[
                        0
                    ]
                    if radix2
                    else n // width
                    if spacing is None
                    else (n // width + 127) // 128,
                    # Batches of one row run adjacently and share its tables in L2.
                    batches,
                    rows,
                )
                symbol = f"launch_{position}"
                prepared = PreparedKernel(
                    _kernel(kernel.source),
                    grid,
                    num_warps=radix2_warps(
                        n,
                        first.start,
                        first.end,
                        kernel.elements,
                        bits,
                        kernel.loads,
                    )
                    if radix2
                    else 4,
                    source=(_kernel, kernel.source),
                )
                namespace[symbol] = prepared
                scratch_ids = tuple(
                    sorted(
                        set(prior_ids[position])
                        | {e.anchor for e in step.endpoints if not e.prologue}
                        | set(writes[position])
                    )
                )
                outputs = tuple(
                    v
                    for e in step.endpoints
                    if e.epilogue
                    for v in self.stores[e.anchor]
                )
                args = [
                    *(f"values[{i}]" for i in kernel.inputs),
                    *(f"scratch{i}" for i in scratch_ids),
                    *(f"output_{v.root}" for v in outputs),
                ]
                for endpoint in step.endpoints:
                    if not endpoint.transform:
                        continue
                    ordinal = endpoint.anchor
                    table = graph.anchors[ordinal].table_indices
                    args.append(f"tables[{table[1]}]")
                    if self.schedules[ordinal].radix:
                        args.append(f"tables[{table[2]}]")
                    strides = tuple(
                        stride
                        for group in self.table_strides[ordinal][1:]
                        for stride in group
                    )
                    args.extend(map(str, strides))
                table = graph.anchors[first.anchor].table_indices
                constants = (
                    *self.table_strides[first.anchor][0],
                    radix,
                    n,
                    128,
                    *kernel.scalars,
                )
                args.append(f"tables[{table[0]}]")
                args.extend(map(str, constants))
                args.append("stream=stream")
                lines.append(f"        {symbol}({', '.join(args)})")
            for ordinal in sorted(required[position]):
                if last_use[ordinal] == position and ordinal not in aliases:
                    lines.append(f"        del scratch{ordinal}")
                    allocated.remove(ordinal)
        results = []
        for value in graph.outputs:
            result = (
                f"values[{-value.root - 1}]"
                if value.root < 0
                else f"output_{value.root}"
            )
            for index in value.view:
                name = f"view_{len(namespace)}"
                namespace[name] = index
                result += f"[{name}]"
            results.append(result)
        lines.append(
            "    return ("
            + ", ".join(results)
            + ("," if len(results) == 1 else "")
            + ")"
        )
        source = "\n".join(lines) + "\n"
        filename = f"<fhelium-ntt-schedule-{hashlib.sha256(source.encode()).hexdigest()}>"
        object.__setattr__(
            self, "_call", _execution_call(source, filename, namespace)
        )

    @classmethod
    def build(
        cls,
        graph: BoundGraph,
        values: tuple[torch.Tensor, ...],
        tables: tuple[torch.Tensor, ...],
        *,
        max_endpoints: int | None = None,
        kernel_budget: KernelBudget = DEFAULT_KERNEL_BUDGET,
    ) -> NttExecution:
        first = values[0]
        if first.device.type != "cuda" or first.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "Generated NTT endpoints require CUDA int32/int64 operands"
            )
        if any(v.device != first.device for v in values) or any(
            v.dtype != first.dtype
            for i, v in enumerate(values)
            if i not in graph.seed_inputs
        ):
            raise ValueError("NTT operands must share dtype and device")
        root_ids = tuple(
            dict.fromkeys(v.root for v in graph.outputs if v.root >= 0)
        )
        outputs = tuple(graph.roots[i] for i in root_ids)
        check_ntt_layouts(
            [
                (v.shape, v.component_axis)
                for v in (*[a.source for a in graph.anchors], *outputs)
            ]
        )
        rows, n = graph.anchors[0].source.shape[-2:]
        from fhelium.backend.ntt._selection import (
            select_operation_policy,
            select_policy,
        )
        from fhelium.backend.ntt.operations import (
            _TRANSITIONS,
            prepare_transition,
        )

        schedules = []
        strides = []
        complete = []
        for anchor in graph.anchors:
            log_n = n.bit_length() - 1
            policy = select_operation_policy(anchor.operation, log_n=log_n)
            if policy is None:
                # The selection helper defers only when its operation facts are
                # insufficient. Bound placement now supplies the missing fact;
                # table ranks or contents never select an algorithm or encoding.
                policy = select_policy(
                    device_type=first.device.type, log_n=log_n
                )
            policy = cast(NttBackendPolicy, policy)
            schedule = endpoint_stages(policy, log_n, _inverse(anchor))
            if schedule is None:
                raise ValueError(f"NTT schedule is incompatible with N={n}")
            selected = tuple(tables[i] for i in anchor.table_indices)
            if schedule.whole:
                expected = (
                    ((8, rows), first.dtype),
                    ((rows, log_n, n // 2), first.dtype),
                    ((log_n, n // 2), torch.int32),
                    ((log_n, n // 2), torch.int32),
                )
            elif schedule.radix:
                expected = (
                    ((8, rows), first.dtype),
                    ((rows, n - 1), first.dtype),
                    ((rows, schedule.radix), first.dtype),
                )
            else:
                pair = schedule.twiddle_encoding == "shoup32"
                if pair and (
                    first.dtype != torch.int32 or torch.version.hip is not None
                ):
                    raise ValueError(
                        "Shoup32 stage tables require CUDA int32 execution"
                    )
                expected = (
                    ((8, rows), first.dtype),
                    ((rows, n, 2) if pair else (rows, n), first.dtype),
                )
            if len(selected) != len(expected) or any(
                t.shape != shape or t.dtype != dtype or t.device != first.device
                for t, (shape, dtype) in zip(selected, expected, strict=True)
            ):
                raise ValueError(
                    "NTT table layout, dtype or device differs from the selected algorithm; "
                    "supply consistent NTT selection facts and table operands"
                )
            schedules.append(schedule)
            strides.append(tuple(tuple(t.stride()) for t in selected))
            complete.append(
                prepare_transition(
                    _TRANSITIONS[anchor.operation.name],
                    policy.name,
                    in_place=True,
                )
                if schedule.whole
                else None
            )
        schedules = tuple(schedules)
        steps = _steps(graph, schedules)
        steps = _limit_steps(steps, max_endpoints)
        completed_order = {
            endpoint.anchor: position
            for position, endpoint in enumerate(
                e for step in steps for e in step.endpoints if e.epilogue
            )
        }
        first_completed = min(completed_order, key=completed_order.__getitem__)
        stores: list[list[ValueExpr]] = [[] for _ in graph.anchors]
        for value in outputs:
            ready = max(
                (e.data[0] for e in _anchor_leaves(value.components)),
                key=completed_order.__getitem__,
                default=first_completed,
            )
            stores[ready].append(value)
        return cls(
            graph,
            schedules,
            steps,
            outputs,
            tuple(tuple(v) for v in stores),
            first.dtype,
            first.device,
            tuple(strides),
            tuple(complete),
            kernel_budget,
        )

    def execute(
        self, values: tuple[torch.Tensor, ...], tables: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        return self._call(values, tables)

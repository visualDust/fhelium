"""Component expression graphs and indexed loads for Triton code generation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from math import prod
from typing import cast

from fhelium.backend.fusion import FusedRegion, RegionOperation, RegionValue
from fhelium.ir._operations import (
    ComponentBody,
    OperationStructure,
)

from ._layout import generated_structure, result_layout

# Low 56 bits of a weighted-sum plaintext table word hold the item address.
ADDRESS_MASK = (1 << 56) - 1


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple[Expr, ...] = ()
    data: tuple[int, ...] = ()


@dataclass(frozen=True)
class InputLayout:
    r"""Describe logical indexing and a preparation-proven pointer owner.

    ``owner`` indexes a region input sharing the allocation; ``offset`` is the
    element displacement from that input's pointer to this logical view.
    ``row_split`` $(q, g)$ addresses logical row $r\ge q$ at physical row
    $r+g$; a key digit whose active Q and P rows are stored as two slices uses
    it with $q$ active Q rows and $g$ unused rows between the slices.
    """

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    component_axis: bool = False
    owner: int | None = None
    offset: int = 0
    row_split: tuple[int, int] | None = None

    @property
    def components(self) -> int:
        return self.shape[0] if self.component_axis else 1

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.shape[1:-2] if self.component_axis else self.shape[:-2]


@dataclass(frozen=True)
class ValueExpr:
    components: tuple[Expr, ...]
    shape: tuple[int, ...]
    component_axis: bool
    root: int
    view: tuple[int, ...] = ()

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.shape[1:-2] if self.component_axis else self.shape[:-2]


@dataclass(frozen=True)
class Anchor:
    """One NTT transform of a region.

    ``reuse`` and ``reuse_rows`` $(s, c)$ give result rows $[s, s+c)$ of a
    forward transform as the same rows of another NTT value.
    """

    operation: RegionOperation
    source: ValueExpr
    result: ValueExpr
    table_indices: tuple[int, ...]
    reuse: ValueExpr | None = None
    reuse_rows: tuple[int, int] | None = None


@dataclass(frozen=True)
class BoundGraph:
    layouts: tuple[InputLayout, ...]
    outputs: tuple[ValueExpr, ...]
    roots: Mapping[int, ValueExpr]
    anchors: tuple[Anchor, ...] = ()

    @property
    def batch_count(self) -> int:
        return max(prod(v.batch_shape) for v in self.roots.values())

    @cached_property
    def seed_inputs(self) -> frozenset[int]:
        """Input numbers read as int64 seed rows by seeded key residues."""
        found: set[int] = set()
        pending = [
            e
            for v in (*self.roots.values(), *(a.source for a in self.anchors))
            for e in v.components
        ]
        seen: set[int] = set()
        while pending:
            expr = pending.pop()
            if id(expr) in seen:
                continue
            seen.add(id(expr))
            if expr.op == "seeded":
                found.add(expr.data[0])
            pending.extend(expr.args)
        return frozenset(found)


def component_axis(value: RegionValue) -> bool:
    """Report whether storage of ``value`` has a leading component axis."""
    return value.component_axis


@dataclass
class ExpressionGraph:
    """Represent a region's dependencies and input layouts for code generation."""

    region: FusedRegion

    @cached_property
    def nodes(self) -> tuple[RegionOperation, ...]:
        return self.region.operations

    @cached_property
    def table_arguments(self) -> tuple[RegionValue, ...]:
        used: set[int] = set()
        for node in self.nodes:
            structure = generated_structure(node)
            if structure is not None:
                used.update(
                    id(node.operands[i])
                    for i in structure.operands(
                        "parameters", "table", "key", "seed"
                    )
                )
        return tuple(arg for arg in self.region.inputs if id(arg) in used)

    @cached_property
    def _tables(self) -> dict[int, int]:
        return {id(arg): i for i, arg in enumerate(self.table_arguments)}

    def table_index(self, value: RegionValue) -> int:
        return self._tables[id(value)]

    @cached_property
    def data_arguments(self) -> tuple[RegionValue, ...]:
        return tuple(
            arg for arg in self.region.inputs if id(arg) not in self._tables
        )

    @cached_property
    def tensor_types(self) -> tuple[RegionValue, ...]:
        return self.data_arguments

    @cached_property
    def input_indices(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        tensors = self.region.inputs
        return (
            tuple(
                i
                for i, arg in enumerate(tensors)
                if id(arg) not in self._tables
            ),
            tuple(
                i for i, arg in enumerate(tensors) if id(arg) in self._tables
            ),
        )

    @cached_property
    def parameter_index(self) -> int:
        """Return the table argument of the first RNS parameter operand of a pointwise node, or -1."""
        for node in self.nodes:
            structure = generated_structure(node)
            if structure is not None and structure.layout != "transform":
                for index in structure.operands("parameters"):
                    return self.table_index(node.operands[index])
        return -1

    @cached_property
    def key_inputs(self) -> tuple[tuple[int, int, int, int, int, int], ...]:
        """Return ``(table argument, stored key digit, key_row_start, key_p_row_start, seed table argument, rounds)`` of each key-digit product.

        Dense keys have seed table argument $-1$ and zero rounds.
        """
        inputs = []
        for node in self.nodes:
            structure = generated_structure(node)
            if structure is None:
                continue
            seeds = structure.operands("seed")
            facts = cast(Mapping[str, int], node.attributes)
            for index in structure.operands("key"):
                inputs.append(
                    (
                        self.table_index(node.operands[index]),
                        facts["key_digit_index"],
                        facts["key_row_start"],
                        facts["key_p_row_start"],
                        self.table_index(node.operands[seeds[0]])
                        if seeds
                        else -1,
                        facts["key_rounds"] if seeds else 0,
                    )
                )
        return tuple(inputs)

    @property
    def seeded_key_count(self) -> int:
        return sum(entry[4] >= 0 for entry in self.key_inputs)

    def bind(self, layouts: tuple[InputLayout, ...]) -> BoundGraph:
        values: dict[RegionValue, ValueExpr] = {}
        roots: dict[int, ValueExpr] = {}
        anchors: list[Anchor] = []
        input_index = 0
        for arg in self.data_arguments:
            layout = layouts[input_index]
            value = ValueExpr(
                tuple(
                    Expr("input", data=(input_index, c))
                    for c in range(layout.components)
                ),
                layout.shape,
                layout.component_axis,
                -input_index - 1,
            )
            roots[value.root] = value
            values[arg] = value
            input_index += 1
        if input_index + len(self.key_inputs) + self.seeded_key_count != len(
            layouts
        ):
            raise ValueError(
                "Fusion Tensor inputs do not match the region arguments"
            )
        next_key_input = input_index
        # Seed rows follow all key views, in key order.
        next_seed_input = input_index + len(self.key_inputs)
        key_entries = iter(self.key_inputs)
        for ordinal, operation in enumerate(self.nodes):
            node = operation
            structure = generated_structure(operation)
            if structure is None or not structure.accepted:
                raise ValueError(
                    f"Selected Triton expression code generation cannot implement {operation.name}"
                )
            data = {
                index: values[node.operands[index]]
                for index in structure.operands("data", "compact")
            }
            operands = list(data.values())
            first = operands[0]
            if structure.layout == "select":
                index = cast(int, structure.component)
                result_layout(structure, [first.shape], [first.component_axis])
                values[node.results[0]] = ValueExpr(
                    (first.components[index],),
                    first.shape[1:],
                    False,
                    first.root,
                    (*first.view, index),
                )
                continue
            if structure.layout == "permute":
                # Result coefficient j reads coefficient pi(j) of a region
                # input; the gather cannot follow values computed in the region.
                (table,) = structure.operands("index")
                (index_leaf,) = values[node.operands[table]].components
                if structure.operands("parameters") or not all(
                    c.op == "input" for c in first.components
                ):
                    raise ValueError(
                        f"Selected Triton expression code generation cannot implement {operation.name}"
                    )
                result = ValueExpr(
                    tuple(
                        Expr("gather", (c,), (index_leaf.data[0],))
                        for c in first.components
                    ),
                    first.shape,
                    first.component_axis,
                    ordinal,
                )
                values[node.results[0]] = result
                roots[result.root] = result
                continue
            if structure.layout == "transform":
                result = ValueExpr(
                    tuple(
                        Expr("anchor", (expr,), (len(anchors), c))
                        for c, expr in enumerate(first.components)
                    ),
                    first.shape,
                    first.component_axis,
                    ordinal,
                )
                reuse = structure.operands("reuse")
                facts = cast(Mapping[str, int], node.attributes)
                anchors.append(
                    Anchor(
                        operation,
                        first,
                        result,
                        tuple(
                            self.table_index(node.operands[i])
                            for i in structure.operands("parameters", "table")
                        ),
                        values[node.operands[reuse[0]]] if reuse else None,
                        (facts["reuse_start"], facts["reuse_count"])
                        if reuse
                        else None,
                    )
                )
                values[node.results[0]] = result
                roots[result.root] = result
                continue
            keys: dict[int, tuple[Expr, ...]] = {}
            for index in structure.operands("key"):
                key_layout = layouts[next_key_input]
                entry = next(key_entries)
                seeded = entry[4] >= 0
                if key_layout.shape != (1 if seeded else 2, *first.shape[-2:]):
                    raise ValueError(
                        "Key-switch key rows or polynomial extent differ from the active digit"
                    )
                if seeded:
                    # k1 at view row r is generated at stored row
                    # key_row_start + r, after any row split.
                    keys[index] = (
                        Expr("input", data=(next_key_input, 0)),
                        Expr(
                            "seeded",
                            data=(
                                next_seed_input,
                                next_key_input,
                                entry[2],
                                entry[5],
                            ),
                        ),
                    )
                    next_seed_input += 1
                else:
                    keys[index] = tuple(
                        Expr("input", data=(next_key_input, c))
                        for c in range(2)
                    )
                next_key_input += 1
            result = structured_value(
                structure, data, ordinal, operation.name, keys
            )
            values[node.results[0]] = result
            roots[result.root] = result
        return BoundGraph(
            layouts,
            tuple(values[v] for v in self.region.outputs),
            roots,
            tuple(anchors),
        )


def structured_value(
    structure: OperationStructure,
    data: Mapping[int, ValueExpr],
    root: int,
    operation: str,
    keys: Mapping[int, tuple[Expr, ...]] | None = None,
) -> ValueExpr:
    """Bind a registered component body to the operands at its ``data``/``compact`` positions."""
    if not structure.accepted:
        raise ValueError(
            f"Selected Triton expression code generation cannot implement {operation}"
        )
    operands = list(data.values())
    first = operands[0]
    shape, axis = result_layout(
        structure,
        [v.shape for v in operands],
        [v.component_axis for v in operands],
    )
    components: dict[int, tuple[Expr, ...]] = {
        index: value.components for index, value in data.items()
    }
    components.update(keys or {})
    counts = tuple(
        len(components.get(index, ())) for index in range(len(structure.roles))
    )

    def lower(item) -> Expr:
        if item.op == "load":
            operand, component = item.data
            return components[operand][component]
        args = tuple(lower(arg) for arg in item.args)
        if item.op == "compact":
            unique = data[item.args[0].data[0]].shape[-1]
            return Expr(
                "compact",
                args,
                (item.data[0], unique, first.shape[-1] // unique),
            )
        return Expr(item.op, args)

    lowered = tuple(
        lower(item) for item in cast(ComponentBody, structure.body)(counts)
    )
    return ValueExpr(lowered, cast(tuple[int, ...], shape), axis, root)


class KernelArguments:
    """Name the data pointers and layout scalars of one generated kernel.

    Inputs are named ``x{k}`` in first-use order, so a kernel receives only
    the Tensors it reads and its source does not depend on the position of
    those Tensors within the fusion region. Layout scalars (strides, row
    counts, lengths) are declared as int64
    arguments and recorded in ``scalars`` in first-use order; the caller
    passes ``scalar_values`` in that order after the pointer arguments.
    Each input has its own stride argument group, so the source does not
    depend on whether two inputs happen to have equal strides.

    ``batches`` maps each batch index variable of the kernel to the batch
    shape it enumerates in row-major order. An input reads batch element
    ``b`` at the right-aligned coordinates of ``b`` in that shape; its
    size-one and missing axes repeat.
    """

    def __init__(
        self,
        layouts: tuple[InputLayout, ...],
        batches: Mapping[str, tuple[int, ...]],
    ):
        self.layouts = layouts
        self.batches = dict(batches)
        self.inputs: list[int] = []
        self._groups: dict[int, int] = {}
        self.scalars: list[tuple[str, int, str]] = []
        self._named: dict[str, int] = {}
        self._offsets: dict[int, int] = {}

    def pointer(self, number: int) -> str:
        owner = self.layouts[number].owner
        if owner is not None:
            number = owner
        if number not in self.inputs:
            self.inputs.append(number)
        return f"x{self.inputs.index(number)}"

    def scalar(self, name: str, value: int, dtype: str = "tl.int64") -> str:
        recorded = self._named.get(name)
        if recorded is None:
            self._named[name] = value
            self.scalars.append((name, value, dtype))
        elif recorded != value:
            raise ValueError(f"Kernel scalar {name} was bound to two values")
        return name

    def offset(self, number: int) -> str:
        # First-use numbering keeps names independent of region input order.
        index = self._offsets.setdefault(number, len(self._offsets))
        return self.scalar(f"view_offset{index}", self.layouts[number].offset)

    def row_split(self, number: int) -> tuple[str, str]:
        group = self._groups.setdefault(number, len(self._groups))
        split, gap = cast(tuple[int, int], self.layouts[number].row_split)
        return (
            self.scalar(f"row_split{group}", split),
            self.scalar(f"row_gap{group}", gap),
        )

    def stride(self, number: int, axis: int) -> str:
        layout = self.layouts[number]
        group = self._groups.setdefault(number, len(self._groups))
        return self.scalar(f"ld{group}_{axis}", layout.strides[axis])

    @property
    def pointer_parameters(self) -> list[str]:
        return [f"x{k}" for k in range(len(self.inputs))]

    @property
    def scalar_parameters(self) -> list[str]:
        return [f"{name}: {dtype}" for name, _, dtype in self.scalars]

    @property
    def scalar_values(self) -> tuple[int, ...]:
        return tuple(value for _, value, _ in self.scalars)


@dataclass
class Emitter:
    """Emit an expression at arbitrary coefficient, prime-row and batch indices."""

    layouts: tuple[InputLayout, ...]
    arguments: KernelArguments
    lines: list[str] = field(default_factory=list)
    cache: dict[tuple[Expr, str, str, str, str], str] = field(
        default_factory=dict
    )

    prefix: str = ""
    iteration: str | None = None
    pointers: dict[int, str] = field(default_factory=dict)
    # Elements 8k..8k+7 of the driver's ``index`` vector hold coefficients
    # 8m..8m+7 of one row, so seeded keys sample each segment once.
    segment_index: bool = False
    loops: dict[tuple[object, ...], tuple[str, ...]] = field(
        default_factory=dict
    )

    def emit(
        self,
        expr: Expr,
        index: str,
        row: str,
        batch: str,
        overrides: Mapping[Expr, str] | None = None,
        mask: str = "mask",
    ) -> str:
        if overrides is not None and expr in overrides:
            return overrides[expr]
        # Override sets are scoped to an emitter. NTT drivers use a fresh emitter
        # for each prolog/epilog so cached values cannot cross transform stages.
        key = (expr, index, row, batch, mask)
        if key in self.cache:
            return self.cache[key]
        if expr.op == "loop":
            result = self.joint_loop(expr, index, row, batch, overrides, mask)
            self.cache[key] = result
            return result
        if expr.op == "select":
            result = self.select(expr.args, index, row, batch, overrides, mask)
            self.cache[key] = result
            return result
        if expr.op == "anchor":
            raise ValueError(
                "NTT anchor expression needs its stage-result override"
            )
        if expr.op == "gather":
            (number,) = expr.data
            names = self.arguments
            offset = (
                f" + {names.offset(number)}"
                if self.layouts[number].offset
                else ""
            )
            source = f"{self.prefix}g{len(self.cache)}"
            self.lines.append(
                f"{source} = tl.load({names.pointer(number)} + ({index}) * {names.stride(number, 0)}{offset}, mask={mask}, other=0).to(tl.int64)"
            )
            result = self.emit(
                expr.args[0], source, row, batch, overrides, mask
            )
            self.cache[key] = result
            return result
        if expr.op == "compact":
            layout, unique, repeat = expr.data
            selected = (
                f"(({index}) % {unique})"
                if layout == 0
                else f"(({index}) // {repeat})"
            )
            explicit = self.emit(
                expr.args[0], selected, row, batch, overrides, mask
            )
            if layout == 2:
                implicit = self.emit(
                    expr.args[1], "0", row, batch, overrides, mask
                )
                result = f"{self.prefix}e{len(self.cache)}"
                self.lines.append(
                    f"{result} = tl.where((({index}) % {repeat}) == 0, {explicit}, {implicit})"
                )
            else:
                result = explicit
            self.cache[key] = result
            return result
        args = [
            self.emit(a, index, row, batch, overrides, mask) for a in expr.args
        ]
        variable = f"{self.prefix}e{len(self.cache)}"
        if expr.op == "seeded":
            seed, key_input, start, rounds = expr.data
            names = self.arguments
            physical = f"({row})"
            if self.layouts[key_input].row_split is not None:
                split, gap = names.row_split(key_input)
                physical = (
                    f"(({row}) + (({row}) >= {split}).to(tl.int64) * {gap})"
                )
            group = names._groups.setdefault(key_input, len(names._groups))
            first_row = names.scalar(f"key_row_start{group}", start)
            expression = (
                f"seeded_key_residue{8 if self.segment_index and index == 'index' else ''}("
                f"{names.pointer(seed)}, {first_row} + {physical}, "
                f"{index}, q, {rounds}, RADIX)"
            )
        elif expr.op == "table_input":
            # data: (item layout, table input, residue bits, start). The
            # item layout's leading batch axis enumerates groups with stride 0;
            # word (start + j) * groups + g holds the item address.
            number, table, bits, start = expr.data
            names = self.arguments
            shape = self.layouts[number].batch_shape
            groups = names.scalar(f"table_groups{number}", shape[0])
            iteration = names.batches[batch]
            inner = prod(iteration[len(iteration) - len(shape) + 1 :])
            group = f"((({batch}) // {inner}) % {groups})"
            term = (
                f"({self.iteration} + {start})"
                if self.iteration is not None
                else str(start)
            )
            word = f"tl.load({names.pointer(table)} + {term} * {groups} + {group}, mask={mask}, other=0)"
            address = (
                f"({word} & {ADDRESS_MASK}).to(tl.pointer_type(tl.int{bits}))"
            )
            offset = self._offset(number, 0, index, row, batch)
            expression = f"tl.load({address} + {' + '.join(offset)}, mask={mask}, other=0).to(tl.int64)"
        elif expr.op in {"input", "indexed_input"}:
            number, component = expr.data[:2]
            names = self.arguments
            offset = self._offset(number, component, index, row, batch)
            if expr.op == "indexed_input":
                step = names.scalar(
                    f"mac_stride{len(names.scalars)}", expr.data[2]
                )
                start = expr.data[3] if len(expr.data) > 3 else 0
                iteration = (
                    f"({self.iteration} + {start})" if start else self.iteration
                )
                offset.append(f"{iteration} * {step}")
            base_pointer = self.pointers.get(number) or names.pointer(number)
            pointer = f"{base_pointer} + {' + '.join(offset)}"
            # Uniform implicit values have scalar addresses in NTT endpoints.
            # Broadcast the pointer and mask together before the masked load.
            expression = f"tl.load(tl.broadcast({pointer}, {mask})[0], mask={mask}, other=0).to(tl.int64)"
        elif expr.op == "multiply":
            expression = f"montgomery_mul({args[0]}, {args[1]}, q, k, RADIX)"
        elif expr.op == "to_montgomery":
            expression = f"montgomery_mul({args[0]}, r2, q, k, RADIX)"
        elif expr.op == "from_montgomery":
            expression = f"montgomery_reduce({args[0]}, q, k, RADIX)"
        elif expr.op == "add_lazy":
            expression = f"add_lazy({args[0]}, {args[1]}, q)"
        elif expr.op == "add":
            expression = f"canonicalize(add_lazy({args[0]}, {args[1]}, q), q)"
        elif expr.op == "subtract":
            expression = (
                f"canonicalize(subtract_lazy({args[0]}, {args[1]}, q), q)"
            )
        elif expr.op == "negate":
            expression = f"tl.where(canonicalize({args[0]}, q) == 0, 0, q - canonicalize({args[0]}, q))"
        else:
            raise ValueError(f"Unknown Triton expression: {expr.op}")
        self.lines.append(f"{variable} = {expression}")
        self.cache[key] = variable
        return variable

    def joint_loop(self, expr, index, row, batch, overrides, mask) -> str:
        """Emit a loop that updates every component accumulator in one iteration.

        ``expr.data`` is ``(count, component, width)``; ``expr.args`` holds the ``width`` initial values followed by the ``width`` iteration values, which read the accumulators as ``carry`` expressions. Components share the loop and the operand reads of its body.
        """
        count, component, width = expr.data
        shared = (expr.args, count, index, row, batch, mask)
        accumulators = self.loops.get(shared)
        if accumulators is None:
            number = len(self.cache)
            initial = [
                self.emit(expr.args[c], index, row, batch, overrides, mask)
                for c in range(width)
            ]
            accumulators = tuple(
                f"{self.prefix}acc{number}_{c}" for c in range(width)
            )
            iteration = f"{self.prefix}j{number}"
            limit = self.arguments.scalar(
                f"mac_count{len(self.arguments.scalars)}", count
            )
            child = Emitter(
                self.layouts,
                self.arguments,
                prefix=f"{self.prefix}mac{number}_",
                iteration=iteration,
                segment_index=self.segment_index,
            )
            substitutions = dict(overrides or {})
            substitutions.update(
                (Expr("carry", data=(c,)), accumulators[c])
                for c in range(width)
            )
            results = [
                child.emit(
                    expr.args[width + c], index, row, batch, substitutions, mask
                )
                for c in range(width)
            ]
            self.lines.extend(
                f"{a} = {v}" for a, v in zip(accumulators, initial, strict=True)
            )
            self.lines.append(f"for {iteration} in tl.range(0, {limit}):")
            self.lines.extend(
                "    " + line
                for line in (
                    *child.lines,
                    *(
                        f"{a} = {v}"
                        for a, v in zip(accumulators, results, strict=True)
                    ),
                )
            )
            self.loops[shared] = accumulators
        return accumulators[component]

    def _offset(self, number, component, index, row, batch) -> list[str]:
        """Element offset terms of input ``number`` at one position."""
        layout = self.layouts[number]
        names = self.arguments
        shape = layout.batch_shape
        iteration = names.batches[batch]
        rank = len(layout.strides)
        # Batch axis k of the input is axis k + skip of the iteration shape.
        skip = len(iteration) - len(shape)
        offset = [
            f"({index}) * {names.stride(number, rank - 1)}",
            f"({row}) * {names.stride(number, rank - 2)}",
        ]
        if layout.row_split is not None:
            split, gap = names.row_split(number)
            offset[1] = (
                f"(({row}) + (({row}) >= {split}).to(tl.int64) * {gap})"
                f" * {names.stride(number, rank - 2)}"
            )
        if layout.component_axis:
            offset.append(f"{component} * {names.stride(number, 0)}")
        first_batch = 1 if layout.component_axis else 0
        for axis, extent in enumerate(shape):
            if extent > 1:
                inner = prod(iteration[axis + skip + 1 :])
                offset.append(
                    f"((({batch}) // {inner}) % {extent}) * {names.stride(number, first_batch + axis)}"
                )
        if layout.offset:
            offset.append(names.offset(number))
        return offset

    def select(self, expressions, index, row, batch, overrides, mask):
        first = expressions[0]
        if all(expr == first for expr in expressions):
            return self.emit(first, index, row, batch, overrides, mask)
        if all(expr.op == "input" for expr in expressions):
            layouts = tuple(self.layouts[expr.data[0]] for expr in expressions)
            base = layouts[0]
            step = layouts[1].offset - base.offset
            if base.owner is not None and all(
                layout.owner == base.owner
                and layout.shape == base.shape
                and layout.strides == base.strides
                and layout.row_split == base.row_split
                and expr.data[1] == first.data[1]
                and layout.offset == base.offset + i * step
                for i, (expr, layout) in enumerate(
                    zip(expressions, layouts, strict=True)
                )
            ):
                return self.emit(
                    Expr("indexed_input", data=(*first.data, step)),
                    index,
                    row,
                    batch,
                    overrides,
                    mask,
                )
            if all(
                layout.shape == base.shape
                and layout.strides == base.strides
                and layout.offset == base.offset
                and layout.row_split == base.row_split
                and expr.data[1] == first.data[1]
                for expr, layout in zip(expressions, layouts, strict=True)
            ):
                pointer = f"{self.prefix}pointer{len(self.cache)}"

                def select_pointer(start, end, indent=""):
                    if end - start == 1:
                        self.lines.append(
                            f"{indent}{pointer} = {self.arguments.pointer(expressions[start].data[0])}"
                        )
                        return
                    middle = (start + end) // 2
                    self.lines.append(
                        f"{indent}if {self.iteration} < {middle}:"
                    )
                    select_pointer(start, middle, indent + "    ")
                    self.lines.append(f"{indent}else:")
                    select_pointer(middle, end, indent + "    ")

                select_pointer(0, len(expressions))
                child = Emitter(
                    self.layouts,
                    self.arguments,
                    prefix=pointer + "_",
                    iteration=self.iteration,
                    segment_index=self.segment_index,
                    pointers={first.data[0]: pointer},
                )
                result = child.emit(first, index, row, batch, overrides, mask)
                self.lines.extend(child.lines)
                return result
        result = f"{self.prefix}selected{len(self.cache)}"
        # Each branch reads the existing bank directly. No packed ciphertext copy
        # or device-side pointer table is introduced.
        for i, expression in enumerate(expressions):
            self.lines.append(
                (
                    f"if {self.iteration} == 0:"
                    if i == 0
                    else "else:"
                    if i == len(expressions) - 1
                    else f"elif {self.iteration} == {i}:"
                )
            )
            child = Emitter(
                self.layouts,
                self.arguments,
                prefix=f"{result}_{i}_",
                iteration=self.iteration,
                segment_index=self.segment_index,
            )
            value = child.emit(expression, index, row, batch, overrides, mask)
            self.lines.extend(
                "    " + line for line in (*child.lines, f"{result} = {value}")
            )
        return result

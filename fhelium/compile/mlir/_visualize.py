"""Render MLIR operations and SSA dependencies with Graphviz."""

from __future__ import annotations

import json
from html import escape
import subprocess
from os import PathLike
from pathlib import Path
from typing import Any

from ._inspection import named_function, root_operation
from ._svg_presentation import (
    SvgNodeSection,
    SvgOperationContext,
    SvgPresentation,
    SvgTheme,
    is_key_switch,
    state_summary,
)


def _quoted(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _label(sections: tuple[SvgNodeSection, ...]) -> str:
    rows = []
    index = 0
    while index < len(sections):
        section = sections[index]
        name, value = section.name, section.value
        if (
            name == "name"
            and index + 1 < len(sections)
            and sections[index + 1].name == "opcode"
        ):
            value += " = " + sections[index + 1].value
            name = "opcode"
            index += 1
        text = escape(value).replace("\n", '<BR ALIGN="LEFT"/>')
        if name == "opcode":
            text = f"<B>{text}</B>"
        elif name not in ("name", "state"):
            text = f"{escape(name)}: {text}"
        rows.append(f'<TR><TD ALIGN="LEFT" BALIGN="LEFT">{text}</TD></TR>')
        index += 1
    return (
        '<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="6">'
        + "".join(rows)
        + "</TABLE>"
    )


class _Graph:
    def __init__(self, direction, presentation=None, theme=None):
        self.presentation = presentation or SvgPresentation()
        self.theme = theme or SvgTheme()
        theme = self.theme
        self.lines = [
            "digraph IR {",
            f'graph [rankdir={direction}, bgcolor={_quoted(theme.canvas_color)}, compound=true, fontname="Arial", nodesep=0.3, ranksep=0.45];',
            f'node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11, fontcolor={_quoted(theme.node_font_color)}, color={_quoted(theme.node_stroke_color)}, margin="0.09,0.05"];',
            f'edge [fontname="Arial", fontsize=9, color={_quoted(theme.edge_color)}, fontcolor={_quoted(theme.edge_color)}];',
        ]
        self.values = {}
        self.producers = {}
        self.nodes = {}
        self.operations = []
        self.counter = 0

    def identifier(self):
        result = f"n{self.counter}"
        self.counter += 1
        return result

    def value_name(self, value):
        if value not in self.values:
            self.values[value] = f"%v{len(self.values)}"
        return self.values[value]

    def node(
        self,
        identifier,
        label,
        tooltip,
        fill_color,
        *,
        html=False,
        **attributes,
    ):
        label = f"<{label}>" if html else _quoted(label)
        extra = "".join(
            f", {key}={_quoted(str(value))}"
            for key, value in attributes.items()
        )
        self.lines.append(
            f"{identifier} [label={label}, tooltip={_quoted(tooltip)}, fillcolor={_quoted(fill_color)}{extra}];"
        )

    def operation(self, op):
        node = self.identifier()
        if op.name == "func.func":
            self.regions(op, node)
            return
        self.nodes[op] = node
        self.operations.append(op)
        context = SvgOperationContext(
            op,
            tuple(self.value_name(value) for value in op.results),
            tuple(self.value_name(value) for value in op.operands),
        )
        sections = self.presentation.operation_sections(context)
        attributes: dict[str, object] = {}
        if op.name == "fhelium_rns.table":
            attributes = {"shape": "note", "style": "filled"}
        elif op.name == "fhelium_ckks.material":
            attributes = {"shape": "folder", "style": "filled"}
        elif op.name == "fhelium_rns.fused":
            attributes = {
                "shape": "component",
                "color": self.theme.fused_stroke_color,
                "penwidth": 1.7,
            }
        elif op.name == "func.return":
            attributes = {"shape": "oval", "style": "filled"}
        elif op.name.endswith(".constant"):
            attributes = {"shape": "note", "style": "filled"}
        if is_key_switch(op):
            attributes.update(
                color=self.theme.key_switch_stroke_color, penwidth=2
            )
        self.node(
            node,
            _label(sections),
            self.presentation.operation_tooltip(context, sections),
            self.theme.operation_fill_color(context),
            html=True,
            **attributes,
        )
        for value in op.results:
            self.producers[value] = node
        self.regions(op, node)

    def regions(self, op, node):
        for region_index, region in enumerate(op.regions):
            self.lines.append(f"subgraph cluster_{node}_{region_index} {{")
            title = (
                f"@{op.attributes['sym_name'].value}"
                if op.name == "func.func"
                else op.name
            )
            if len(op.regions) > 1:
                title += f" region {region_index}"
            color = (
                self.theme.fused_stroke_color
                if op.name == "fhelium_rns.fused"
                else self.theme.cluster_color
            )
            style = (
                "dashed,rounded"
                if op.name == "fhelium_rns.fused"
                else "rounded"
            )
            self.lines.append(
                f'label={_quoted(title)}; color={_quoted(color)}; fontcolor={_quoted(self.theme.node_font_color)}; style={_quoted(style)};'
            )
            for block_index, block in enumerate(region.blocks):
                for index, argument in enumerate(block.arguments):
                    arg_node = self.identifier()
                    name = self.value_name(argument)
                    self.producers[argument] = arg_node
                    label = f"{name} (block {block_index}, arg {index})"
                    state = state_summary(argument.type)
                    self.node(
                        arg_node,
                        label + (f"\n{state}" if state else ""),
                        str(argument.type),
                        self.theme.input_fill_color,
                        shape="oval",
                    )
                    if op.name == "fhelium_rns.fused" and index < len(
                        op.operands
                    ):
                        source = self.producers.get(op.operands[index])
                        if source:
                            self.lines.append(
                                f'{source} -> {arg_node} [style=dashed];'
                            )
                for child in block.operations:
                    self.operation(child.operation)
            self.lines.append("}")

    def finish(self):
        for op in self.operations:
            for index, operand in enumerate(op.operands):
                if operand not in self.producers:
                    node = self.identifier()
                    self.producers[operand] = node
                    self.node(
                        node,
                        self.value_name(operand) + " (external)",
                        str(operand.type),
                        self.theme.input_fill_color,
                        shape="oval",
                    )
                label = f"operand {index}" if len(op.operands) > 1 else ""
                owner = operand.owner
                style = (
                    "dashed"
                    if hasattr(owner, "name")
                    and owner.name == "fhelium_rns.table"
                    else "solid"
                )
                self.lines.append(
                    f"{self.producers[operand]} -> {self.nodes[op]} [label={_quoted(label)}, style={style}];"
                )
            if op.name == "fhelium_rns.yield":
                parent = op.parent
                if parent in self.nodes:
                    self.lines.append(
                        f'{self.nodes[op]} -> {self.nodes[parent]} [style=dashed];'
                    )
        return "\n".join([*self.lines, "}"])


def render_svg(
    value: Any,
    path: str | PathLike[str] | None = None,
    *,
    function: str | None = None,
    rank_direction: str = "TB",
    presentation: SvgPresentation | None = None,
    theme: SvgTheme | None = None,
) -> str:
    """Return an SSA dataflow SVG, optionally writing it to ``path``.

    ``value`` is a CapturedFunction, Module or Operation at any pipeline stage. ``function`` selects one module function; otherwise all functions and nested regions are drawn. Nodes show operation names and CKKS state; tooltips contain attributes and types. ``presentation`` selects node fields and formatting hooks; ``theme`` selects colors and operation classification. Edges into operations with multiple operands show the consumer operand index. Graphviz's ``dot`` executable is required only when rendering.
    """

    if rank_direction not in ("TB", "BT", "LR", "RL"):
        raise ValueError("rank_direction must be TB, BT, LR or RL")
    root = root_operation(value)
    if function is not None:
        root = named_function(root, function)
    graph = _Graph(rank_direction, presentation, theme)
    if root.name == "builtin.module":
        for region in root.regions:
            for block in region.blocks:
                for op in block.operations:
                    graph.operation(op.operation)
    else:
        graph.operation(root)
    try:
        result = subprocess.run(
            ["dot", "-Tsvg"],
            input=graph.finish(),
            text=True,
            capture_output=True,
            check=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "Graphviz 'dot' is missing; install it with conda install graphviz or apt install graphviz."
        ) from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Graphviz could not render the MLIR graph: {error.stderr.strip()}"
        ) from error
    if path is not None:
        Path(path).write_text(result.stdout, encoding="utf-8")
    return result.stdout

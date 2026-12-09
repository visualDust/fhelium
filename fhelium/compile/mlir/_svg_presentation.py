"""Node content and color policies for MLIR dataflow SVGs."""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Literal

from fhelium._mlir import ir

from ._ir import value_state

SvgField = Literal[
    "name",
    "opcode",
    "role",
    "operands",
    "result_types",
    "attributes",
    "num_users",
    "state",
]

# Cobalt, spectral blue, helium amber, warm bridge and neutral brand tones.
_LIGHT_PALETTE = (
    "#CBD7FA",
    "#BAC8F1",
    "#E1DFF7",
    "#D0CCEE",
    "#CCE7EE",
    "#B9DCE5",
    "#CDE8E1",
    "#BBDDD3",
    "#D8E8CC",
    "#C9DEBB",
    "#F7E5BC",
    "#F1D499",
    "#EBC889",
    "#EAD8C7",
    "#DFC4AD",
    "#F1D8DD",
    "#E7C5CE",
    "#D6D9E3",
)
_DARK_PALETTE = (
    "#293D6B",
    "#354B7F",
    "#40365F",
    "#51446F",
    "#244C59",
    "#315F6D",
    "#244F47",
    "#32665A",
    "#3C5033",
    "#4B643F",
    "#654C23",
    "#795E2C",
    "#896C35",
    "#594537",
    "#6B5342",
    "#5D3946",
    "#704554",
    "#3C4352",
)

# Related kernel stages keep the same hue through CKKS-to-RNS lowering.
_COLOR_INDICES = {
    "fhelium_ckks.add": 0,
    "fhelium_ckks.subtract": 1,
    "fhelium_ckks.negate": 2,
    "fhelium_ckks.multiply": 3,
    "fhelium_ckks.multiply_plaintext": 4,
    "fhelium_ckks.add_plaintext": 5,
    "fhelium_ckks.to_ntt": 6,
    "fhelium_ckks.from_ntt": 7,
    "fhelium_ckks.to_montgomery": 8,
    "fhelium_ckks.to_standard": 9,
    "fhelium_ckks.relinearize": 10,
    "fhelium_ckks.rotate": 11,
    "fhelium_ckks.rotate_many": 12,
    "fhelium_ckks.switch_key": 10,
    "fhelium_ckks.conjugate": 11,
    "fhelium_ckks.rotation_sum": 12,
    "fhelium_ckks.mod_switch": 13,
    "fhelium_ckks.rescale": 14,
    "fhelium_ckks.reinterpret_scale": 15,
    "fhelium_ckks.multiply_integer_scalar": 16,
    "fhelium_rns.add_standard": 6,
    "fhelium_rns.subtract_standard": 7,
    "fhelium_rns.negate_standard": 8,
    "fhelium_rns.tensor_product": 9,
    "fhelium_rns.multiply_plaintext": 4,
    "fhelium_rns.add_plaintext": 5,
    "fhelium_rns.hybrid_modup_digit": 10,
    "fhelium_rns.crt_modup_digit": 13,
    "fhelium_rns.key_switch_digit_product": 11,
    "fhelium_rns.add_montgomery_lazy": 14,
    "fhelium_rns.moddown_qp_to_q": 12,
    "fhelium_rns.moddown_ntt_qp_to_q": 10,
    "fhelium_rns.moddown_add_rescale": 11,
    "fhelium_ntt.coefficient_standard_to_ntt_montgomery": 2,
    "fhelium_ntt.coefficient_montgomery_to_ntt_montgomery": 3,
    "fhelium_ntt.ntt_montgomery_to_coefficient_standard": 4,
    "fhelium_ntt.ntt_montgomery_to_coefficient_montgomery": 5,
    "fhelium_ntt.automorphism": 1,
}
_KEY_SWITCH = {
    "relinearize",
    "rotate",
    "rotate_many",
    "switch_key",
    "conjugate",
    "rotation_sum",
    "hybrid_modup_digit",
    "crt_modup_digit",
    "key_switch_digit_product",
    "add_montgomery_lazy",
    "moddown_qp_to_q",
    "moddown_ntt_qp_to_q",
    "moddown_add_rescale",
}


def is_key_switch(operation: ir.Operation) -> bool:
    return operation.name.split(".")[-1] in _KEY_SWITCH


def state_summary(type_: ir.Type) -> str:
    state = value_state(type_)
    if state.kind is None:
        return ""
    scale = (
        f"2^{math.log2(state.scale):.1f}" if state.scale > 0 else "unassigned"
    )
    components = (
        f" · components={state.component_count}"
        if state.kind == "ciphertext"
        else ""
    )
    basis = (
        f"{len(state.prime_ids)} primes" if state.prime_ids else "unassigned"
    )
    return f"basis={basis} · scale={scale}\n{state.polynomial_domain}/{state.residue_representation}{components}"


def _role(type_: ir.Type) -> str:
    state = value_state(type_)
    if state.kind:
        return state.kind
    if str(type_).startswith("!fhelium_ckks.key"):
        return "key"
    if str(type_) == "!fhelium_rns.table":
        return "table"
    return "tensor" if isinstance(type_, ir.RankedTensorType) else "public"


@dataclass
class SvgNodeSection:
    """A node row with its display text and optional full tooltip text."""

    name: str
    value: str
    tooltip: str | None = None


@dataclass
class SvgOperationContext:
    """An MLIR operation with graph-local SSA names for its results and operands."""

    operation: ir.Operation
    result_names: tuple[str, ...]
    operand_names: tuple[str, ...]

    @property
    def opcode(self) -> str:
        return self.operation.name


def default_svg_color_key(context: SvgOperationContext) -> str:
    """Return the qualified opcode, including the ATen target for tensor calls."""

    op = context.operation
    if op.name == "fhelium_ckks.tensor_call":
        return f"{op.name}:{ir.StringAttr(op.attributes['target']).value}"
    return op.name


@dataclass
class SvgTheme:
    """Colors for a dataflow graph, with a stable color for each operation key.

    ``operation_colors`` overrides keys returned by ``operation_color_key``. Known CKKS, RNS and NTT operations select brand-palette entries by their arithmetic role; other keys select an entry deterministically. Input, output, material, table, constant and fused nodes have separate fills. Key-switch nodes have an accent border. :meth:`dark` selects colors for a dark canvas.
    """

    operation_palette: tuple[str, ...] = _LIGHT_PALETTE
    operation_colors: Mapping[str, str] = field(default_factory=dict)
    operation_color_key: Callable[[SvgOperationContext], str] = (
        default_svg_color_key
    )
    canvas_color: str = "transparent"
    input_fill_color: str = "#DCE4FF"
    output_fill_color: str = "#F3D89D"
    material_fill_color: str = "#D8E8CC"
    table_fill_color: str = "#EDF0F5"
    constant_fill_color: str = "#E6E7EC"
    fused_fill_color: str = "#E4DFF3"
    node_font_color: str = "#181B26"
    node_stroke_color: str = "#596178"
    edge_color: str = "#737B8F"
    cluster_color: str = "#9BA3B7"
    key_switch_stroke_color: str = "#A66A18"
    fused_stroke_color: str = "#7760AB"

    @classmethod
    def dark(cls) -> SvgTheme:
        """Return a dark theme with the same operation-to-palette mapping."""
        return cls(
            operation_palette=_DARK_PALETTE,
            input_fill_color="#293D6B",
            output_fill_color="#795E2C",
            material_fill_color="#3C5033",
            table_fill_color="#282E3A",
            constant_fill_color="#3C4352",
            fused_fill_color="#40365F",
            node_font_color="#F0F1F5",
            node_stroke_color="#AAB2C8",
            edge_color="#A0AAC0",
            cluster_color="#707C97",
            key_switch_stroke_color="#ECC16C",
            fused_stroke_color="#B7A1E8",
        )

    def operation_fill_color(self, context: SvgOperationContext) -> str:
        """Select the fill after applying a caller's color-key override."""
        key = self.operation_color_key(context)
        if key in self.operation_colors:
            return self.operation_colors[key]
        dedicated = {
            "func.return": self.output_fill_color,
            "fhelium_ckks.material": self.material_fill_color,
            "fhelium_rns.table": self.table_fill_color,
            "fhelium_rns.fused": self.fused_fill_color,
        }
        if key in dedicated:
            return dedicated[key]
        if key.endswith(".constant"):
            return self.constant_fill_color
        index = _COLOR_INDICES.get(key, zlib.crc32(key.encode()))
        return self.operation_palette[index % len(self.operation_palette)]


class SvgPresentation:
    """Select node fields and format their contents without changing MLIR.

    ``fields=None`` displays SSA names, opcodes and compact CKKS state. Select any of ``name``, ``opcode``, ``role``, ``operands``, ``result_types``, ``attributes``, ``num_users`` and ``state``. ``attribute_names`` filters attributes; ``attribute_preview_chars`` bounds attribute text in nodes while the tooltip keeps the complete selected value. Override the four presentation hooks to filter, format or add rows.
    """

    def __init__(
        self,
        *,
        fields: Collection[SvgField] | None = None,
        attribute_names: Collection[str] | None = None,
        attribute_preview_chars: int | None = 180,
    ) -> None:
        self.fields = ("name", "opcode", "state") if fields is None else fields
        self.attribute_names = attribute_names
        self.attribute_preview_chars = attribute_preview_chars

    def select_attributes(
        self, operation: ir.Operation
    ) -> tuple[tuple[str, ir.Attribute], ...]:
        """Return the operation attributes selected by the name allowlist."""
        return tuple(
            (name, operation.attributes[name])
            for name in sorted(operation.attributes)
            if self.attribute_names is None or name in self.attribute_names
        )

    def format_attribute_value(
        self, operation: ir.Operation, name: str, attribute: ir.Attribute
    ) -> str:
        """Return the attribute preview used in a node row."""
        text = str(attribute)
        limit = self.attribute_preview_chars
        if limit is not None and len(text) > limit:
            return f"{text[:limit]}… [{len(text) - limit} chars omitted]"
        return text

    def operation_sections(
        self, context: SvgOperationContext
    ) -> tuple[SvgNodeSection, ...]:
        """Return display rows; subclasses can reorder them or add derived rows."""
        op = context.operation
        attributes = dict(self.select_attributes(op))
        opcode = op.name
        if "scalar" in attributes:
            scalar = attributes["scalar"]
            value = str(scalar).split(" : ")[0]
            opcode += f" ×{value}" if "multiply" in op.name else f" +{value}"
        for name in ("step", "exponent", "index", "symbol", "callee"):
            if name in attributes:
                opcode += f" {name}={str(attributes[name]).split(' : ')[0]}"
        if op.name == "fhelium_rns.table" and "description" in attributes:
            description = ir.DictAttr(attributes["description"])
            if "kind" in description:
                opcode += f" {ir.StringAttr(description['kind']).value}"
        sections = []
        for name in (
            "name",
            "opcode",
            "state",
            "role",
            "operands",
            "result_types",
            "attributes",
            "num_users",
        ):
            if name not in self.fields:
                continue
            if name == "name":
                if context.result_names:
                    sections.append(
                        SvgNodeSection(name, ", ".join(context.result_names))
                    )
            elif name == "opcode":
                sections.append(SvgNodeSection(name, opcode))
            elif name == "state":
                for state in dict.fromkeys(
                    state_summary(value.type) for value in op.results
                ):
                    if state:
                        sections.append(SvgNodeSection(name, state))
            elif name == "role":
                sections.append(
                    SvgNodeSection(
                        name,
                        ", ".join(_role(value.type) for value in op.results),
                    )
                )
            elif name == "operands":
                sections.append(
                    SvgNodeSection(name, ", ".join(context.operand_names))
                )
            elif name == "result_types":
                sections.append(
                    SvgNodeSection(
                        name, "\n".join(str(value.type) for value in op.results)
                    )
                )
            elif name == "attributes":
                sections.extend(
                    SvgNodeSection(
                        f"attr:{key}",
                        self.format_attribute_value(op, key, attribute),
                        f"{key} = {attribute}",
                    )
                    for key, attribute in attributes.items()
                )
            elif name == "num_users":
                sections.append(
                    SvgNodeSection(
                        name,
                        str(sum(1 for value in op.results for _ in value.uses)),
                    )
                )
        return tuple(sections)

    def operation_tooltip(
        self, context: SvgOperationContext, sections: Collection[SvgNodeSection]
    ) -> str:
        """Return full types and selected attributes, plus custom section details."""
        op = context.operation
        details = [op.name]
        details += [
            f"operand {index}: {name} : {value.type}"
            for index, (name, value) in enumerate(
                zip(context.operand_names, op.operands, strict=True)
            )
        ]
        details += [
            f"{name} : {value.type}"
            for name, value in zip(
                context.result_names, op.results, strict=True
            )
        ]
        details += [
            f"{name} = {attribute}"
            for name, attribute in self.select_attributes(op)
        ]
        details += [section.tooltip for section in sections if section.tooltip]
        return "\n".join(dict.fromkeys(details))

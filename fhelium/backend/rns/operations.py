"""Native implementations of logical RNS operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast
import torch

from fhelium.backend.implementation import OperationInvocation
from fhelium.backend.resources import BoundResource, ResourceRequirement
from fhelium.native.wrapper import ckks_ops, rns_ops
from fhelium.backend.lowering import ExecBuilder


class _TensorOperandImplementation:
    """Receive numerical data as ordinary Tensor operands."""

    def resource_requirements(
        self, invocation: OperationInvocation
    ) -> tuple[ResourceRequirement, ...]:
        del invocation
        return ()


@dataclass(frozen=True)
class NativeRnsLinearImplementation(_TensorOperandImplementation):
    """Execute standard-range RNS add, subtract, and negate operations."""

    name: str = "native-rns-linear"
    supports_in_place: bool = True
    operations: tuple[str, ...] = (
        "fhelium_rns.add_standard",
        "fhelium_rns.subtract_standard",
        "fhelium_rns.negate_standard",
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
        lhs, parameters = values[0], values[-1]
        if invocation.operation == "fhelium_rns.negate_standard":
            if invocation.in_place:
                rns_ops.negate_standard_(lhs, parameters)
                return (lhs,)
            return (rns_ops.negate_standard(lhs, parameters),)
        rhs = values[1]
        operation = (
            rns_ops.add_standard
            if invocation.operation == "fhelium_rns.add_standard"
            else rns_ops.sub_standard
        )
        mutate = (
            rns_ops.add_standard_
            if invocation.operation == "fhelium_rns.add_standard"
            else rns_ops.sub_standard_
        )
        if invocation.in_place:
            mutate(lhs, rhs, parameters)
            return (lhs,)
        return (operation(lhs, rhs, parameters),)


@dataclass(frozen=True)
class NativeBatchSumImplementation(_TensorOperandImplementation):
    """Reduce one leading batch axis with standard-residue modular addition."""

    name: str = "native-batch-sum"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_rns.sum_standard_batch",)

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del resources
        source, parameters = values
        dim = cast(int, invocation.attributes["dim"])
        return (rns_ops.sum_standard_batch(source, dim, parameters),)


@dataclass(frozen=True)
class NativeRnsTransitionImplementation(_TensorOperandImplementation):
    """Execute residue conversion, basis restriction, and scale metadata ops."""

    name: str = "native-rns-transition"
    supports_in_place: bool = True
    operations: tuple[str, ...] = (
        "fhelium_rns.standard_to_montgomery",
        "fhelium_rns.montgomery_to_standard",
        "fhelium_rns.restrict_basis",
        "fhelium_rns.reinterpret_scale",
    )

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        source = values[0]
        if invocation.operation in {
            "fhelium_rns.standard_to_montgomery",
            "fhelium_rns.montgomery_to_standard",
        }:
            parameters = values[1]
            data = source if invocation.in_place else source.clone()
            if invocation.operation == "fhelium_rns.standard_to_montgomery":
                rns_ops.to_montgomery_(data, parameters)
            else:
                rns_ops.from_montgomery_(data, parameters)
            return (data,)
        if invocation.operation == "fhelium_rns.restrict_basis":
            expected_prime_ids = invocation.result_prime_ids[0]
            if expected_prime_ids is None:
                raise ValueError(
                    "Basis restriction requires a physical result row count"
                )
            result_rows = len(expected_prime_ids)
            source_rows = source.size(-2)
            if not 0 < result_rows <= source_rows:
                raise ValueError(
                    "Basis restriction result rows must be within the source "
                    "Tensor extent"
                )
            source_ids = (
                invocation.operand_prime_ids[0]
                if invocation.operand_prime_ids
                else None
            )
            if source_ids is None:
                selected = source.narrow(
                    -2, source_rows - result_rows, result_rows
                )
            else:
                start = source_ids.index(expected_prime_ids[0])
                if (
                    source_ids[start : start + result_rows]
                    == expected_prime_ids
                ):
                    selected = source.narrow(-2, start, result_rows)
                else:
                    return (
                        source.index_select(
                            -2,
                            torch.tensor(
                                [
                                    source_ids.index(i)
                                    for i in expected_prime_ids
                                ],
                                device=source.device,
                            ),
                        ),
                    )
            # The retained rows are a view of the source rows.
            return (selected,)
        return (source if invocation.in_place else source.clone(),)


@dataclass(frozen=True)
class NativePlaintextArithmeticImplementation(_TensorOperandImplementation):
    """Execute prepared plaintext addition and multiplication."""

    name: str = "native-plaintext-arithmetic"
    supports_in_place: bool = True
    operations: tuple[str, ...] = (
        "fhelium_rns.add_plaintext",
        "fhelium_rns.multiply_plaintext",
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
        ciphertext, plaintext, parameters = values
        if invocation.operation == "fhelium_rns.add_plaintext":
            if invocation.in_place:
                out = ciphertext
            else:
                # Components after component zero repeat along the axes of
                # the plaintext batch.
                batch = torch.broadcast_shapes(
                    ciphertext.shape[1:-2], plaintext.shape[:-2]
                )
                out = ciphertext.new_empty(
                    (ciphertext.size(0), *batch, *ciphertext.shape[-2:])
                )
                out[1:].copy_(ciphertext[1:])
            add = (
                rns_ops.add_lazy_out
                if invocation.attributes.get("polynomial_domain") == "ntt"
                else ckks_ops.add_prepared_plaintext_component_out
            )
            add(ciphertext[0], plaintext, parameters, out[0])
            return (out,)
        # The plaintext batch broadcasts over the component axis.
        if invocation.in_place:
            rns_ops.montgomery_mul_out(
                ciphertext, plaintext, parameters, ciphertext
            )
            return (ciphertext,)
        return (rns_ops.montgomery_mul(ciphertext, plaintext, parameters),)


@dataclass(frozen=True)
class StackedPlaintexts:
    """The plaintexts of a weighted sum as one Tensor ``rows`` of shape ``[G, T, *batch, limb, U]``, with the implicit rows ``[G, T, *batch, limb]`` of a ``strided_sparse`` ``layout``."""

    rows: torch.Tensor
    layout: str
    implicit: torch.Tensor | None


@dataclass(frozen=True)
class PlaintextTable:
    """The plaintexts of a weighted sum as a device table of item addresses (:func:`~fhelium.native.wrapper.rns_ops.weighted_sum_plaintext_table`); every item has ``batch`` batch elements of ``extent`` stored values per limb."""

    table: torch.Tensor
    layout: str
    extent: int
    batch: int


def weighted_sum_operands(invocation, values):
    """Separate ciphertexts, plaintexts and parameters.

    Operands are the ``term_count`` ciphertexts, then the plaintexts, then the parameters. Without ``plaintext_form`` each plaintext's rows are followed, for a ``strided_sparse`` layout, by its implicit rows, and the plaintexts are a tuple of ``(rows, layout, implicit)``. With ``plaintext_form = "stacked"`` one value, followed by its implicit rows, enumerates the row-major group and term items along its leading axes (:class:`StackedPlaintexts`); with ``"table"`` the operand is a :class:`PlaintextTable`.
    """
    terms = int(invocation.attributes["term_count"])
    groups = int(invocation.attributes.get("group_count", 1))
    layouts = tuple(invocation.attributes.get("plaintext_layouts", ())) or (
        "dense",
    ) * (terms * groups)
    ciphertexts = values[:terms]
    form = invocation.attributes.get("plaintext_form")
    if form == "table":
        (table,) = values[terms:-1]
        return (
            ciphertexts,
            PlaintextTable(
                table,
                layouts[0],
                int(
                    invocation.attributes.get(
                        "plaintext_extent", ciphertexts[0].shape[-1]
                    )
                ),
                int(invocation.attributes["plaintext_batch"]),
            ),
            values[-1],
        )
    if form == "stacked":

        def items(value: torch.Tensor) -> torch.Tensor:
            # [G*T, ...] or [G, T, ...] -> [G, T, ...]
            if groups > 1 and value.shape[0] == groups * terms:
                return value.unflatten(0, (groups, terms))
            return value if groups > 1 else value.unsqueeze(0)

        layout = layouts[0]
        return (
            ciphertexts,
            StackedPlaintexts(
                items(values[terms]),
                layout,
                items(values[terms + 1])
                if layout == "strided_sparse"
                else None,
            ),
            values[-1],
        )
    operands = iter(values[terms:-1])
    represented = tuple(
        (
            next(operands),
            layout,
            next(operands) if layout == "strided_sparse" else None,
        )
        for layout in layouts
    )
    return ciphertexts, represented, values[-1]


def represented_items(plaintexts):
    """The ``(rows, layout, implicit)`` items of the list or stacked plaintexts of :func:`weighted_sum_operands`, in row-major group and term order; stacked items are views."""
    if not isinstance(plaintexts, StackedPlaintexts):
        return plaintexts
    rows = plaintexts.rows.flatten(0, 1).unbind(0)
    implicit = (
        (None,) * len(rows)
        if plaintexts.implicit is None
        else plaintexts.implicit.flatten(0, 1).unbind(0)
    )
    return tuple(
        (p, plaintexts.layout, i) for p, i in zip(rows, implicit, strict=True)
    )


@dataclass(frozen=True)
class NativeMontgomeryWeightedSumImplementation(_TensorOperandImplementation):
    r"""Compute $y_g = \sum_t c_t \tilde p_{g,t} R^{-1} \bmod q_j$ for one or more groups $g$.

    $\tilde p_{g,t}$ is the dense or compressed plaintext row expanded to the
    ring dimension; compressed rows are read in their stored layout, so no term
    product or expanded plaintext is materialized.
    """

    name: str = "native-montgomery-weighted-sum"
    supports_in_place: bool = False
    operations: tuple[str, ...] = (
        "fhelium_rns.montgomery_weighted_sum",
        "fhelium_rns.montgomery_weighted_sums",
    )

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del resources, builder
        ciphertexts, represented, parameters = weighted_sum_operands(
            invocation, values
        )
        grouped = invocation.operation == "fhelium_rns.montgomery_weighted_sums"
        if isinstance(represented, (StackedPlaintexts, PlaintextTable)):
            # The group axis of the result follows the component axis.
            shape = list(ciphertexts[0].shape)
            if grouped:
                shape.insert(1, cast(int, invocation.attributes["group_count"]))
            result = torch.empty(
                shape, dtype=ciphertexts[0].dtype, device=ciphertexts[0].device
            )
            out = result if grouped else result.unsqueeze(1)
            if isinstance(represented, StackedPlaintexts):
                rns_ops.montgomery_weighted_sums_stacked_out(
                    list(ciphertexts),
                    represented.rows,
                    represented.layout,
                    represented.implicit,
                    parameters,
                    out,
                )
            else:
                rns_ops.montgomery_weighted_sums_table_out(
                    list(ciphertexts),
                    represented.table,
                    represented.layout,
                    represented.extent,
                    represented.batch,
                    out.shape[1],
                    parameters,
                    out,
                )
            return (result,)
        plaintexts = [p for p, _, _ in represented]
        layouts = [layout for _, layout, _ in represented]
        implicit = [i for _, _, i in represented if i is not None]
        if grouped:
            return (
                rns_ops.montgomery_weighted_sums(
                    list(ciphertexts),
                    plaintexts,
                    layouts,
                    implicit,
                    cast(int, invocation.attributes["group_count"]),
                    parameters,
                ),
            )
        return (
            rns_ops.montgomery_weighted_sum(
                list(ciphertexts), plaintexts, layouts, implicit, parameters
            ),
        )


@dataclass(frozen=True)
class NativeMontgomeryMultiplyImplementation(_TensorOperandImplementation):
    """Multiply two logical NTT/Montgomery polynomial bundles."""

    name: str = "native-montgomery-multiply"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_rns.montgomery_multiply",)

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del invocation, resources
        lhs, rhs, parameters = values
        return (rns_ops.montgomery_mul(lhs, rhs, parameters),)


@dataclass(frozen=True)
class NativeTensorProductImplementation(_TensorOperandImplementation):
    """Form the three-component product of two-component NTT/Montgomery bundles."""

    name: str = "native-tensor-product"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_rns.tensor_product",)

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del invocation, resources
        lhs, rhs, parameters = values
        cross = rns_ops.add_lazy(
            rns_ops.montgomery_mul(lhs[0], rhs[1], parameters),
            rns_ops.montgomery_mul(lhs[1], rhs[0], parameters),
            parameters,
        )
        return (
            torch.stack(
                (
                    rns_ops.montgomery_mul(lhs[0], rhs[0], parameters),
                    cross,
                    rns_ops.montgomery_mul(lhs[1], rhs[1], parameters),
                )
            ),
        )


@dataclass(frozen=True)
class NativeRnsStructureImplementation(_TensorOperandImplementation):
    """Extract and assemble logical RNS component bundles."""

    name: str = "native-rns-structure"
    supports_in_place: bool = False
    operations: tuple[str, ...] = (
        "fhelium_rns.extract_component",
        "fhelium_rns.pack_two_components",
        "fhelium_rns.pack_three_components",
        "fhelium_rns.scale_and_pad_rows",
        "fhelium_rns.slice_rows",
    )

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        if resources:
            raise ValueError("RNS structural operations accept no resources")
        if invocation.operation == "fhelium_rns.slice_rows":
            return (
                values[0].narrow(
                    -2,
                    cast(int, invocation.attributes["start"]),
                    cast(int, invocation.attributes["count"]),
                ),
            )
        if invocation.operation == "fhelium_rns.scale_and_pad_rows":
            source, scalars, parameters = values
            result = source.clone()
            rns_ops.montgomery_mul_row_scalars_(result, scalars, parameters)
            zero = result.new_zeros(
                (
                    *result.shape[:-2],
                    cast(int, invocation.attributes["pad_rows"]),
                    result.shape[-1],
                )
            )
            return (torch.cat((result, zero), dim=-2),)
        if invocation.operation == "fhelium_rns.extract_component":
            if len(values) != 1:
                raise ValueError("RNS component extraction requires one value")
            source = values[0]
            component = int(invocation.attributes["component"])  # type: ignore[arg-type]
            if component >= source.size(0):
                raise IndexError(
                    f"RNS component {component} is outside "
                    f"[0, {source.size(0)})"
                )
            return (source[component],)
        expected_count = (
            3
            if invocation.operation == "fhelium_rns.pack_three_components"
            else 2
        )
        if len(values) != expected_count:
            raise ValueError(
                f"RNS component packing requires {expected_count} values"
            )
        # Components of different operands broadcast to one batch shape.
        return (torch.stack(torch.broadcast_tensors(*values), dim=0),)


@dataclass(frozen=True)
class NativeMontgomeryAccumulateImplementation(_TensorOperandImplementation):
    """Accumulate equal-layout Montgomery bundles modulo twice each prime."""

    name: str = "native-montgomery-accumulate"
    supports_in_place: bool = False
    operations: tuple[str, ...] = ("fhelium_rns.add_montgomery_lazy",)

    def lower(
        self,
        invocation: OperationInvocation,
        values: tuple[torch.Tensor, ...],
        resources: tuple[BoundResource, ...],
        builder: ExecBuilder,
        /,
    ) -> tuple[torch.Tensor, ...]:
        del invocation, resources
        lhs, rhs, parameters = values
        return (rns_ops.add_lazy(lhs, rhs, parameters),)


__all__ = [
    "NativeMontgomeryAccumulateImplementation",
    "NativeMontgomeryMultiplyImplementation",
    "NativeTensorProductImplementation",
    "NativeMontgomeryWeightedSumImplementation",
    "NativePlaintextArithmeticImplementation",
    "NativeRnsLinearImplementation",
    "NativeRnsStructureImplementation",
    "NativeRnsTransitionImplementation",
]

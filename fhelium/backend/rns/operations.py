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
        try:
            lhs.view(-1, lhs.size(-2), lhs.size(-1))
            rhs.view(-1, rhs.size(-2), rhs.size(-1))
        except (RuntimeError, ValueError):
            # Placeholder Tensors raise ValueError for a non-viewable layout.
            if invocation.in_place:
                for index in range(lhs.size(0)):
                    mutate(lhs[index], rhs[index], parameters)
                return (lhs,)
            return (
                torch.stack(
                    tuple(
                        operation(a, b, parameters)
                        for a, b in zip(lhs, rhs, strict=True)
                    )
                ),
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
    """Execute residue conversion, depth restriction, and scale metadata ops."""

    name: str = "native-rns-transition"
    supports_in_place: bool = True
    operations: tuple[str, ...] = (
        "fhelium_rns.standard_to_montgomery",
        "fhelium_rns.montgomery_to_standard",
        "fhelium_rns.restrict_depth",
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
        if invocation.operation == "fhelium_rns.restrict_depth":
            expected_prime_ids = invocation.result_prime_ids[0]
            if expected_prime_ids is None:
                raise ValueError(
                    "Depth restriction requires a physical result row count"
                )
            result_rows = len(expected_prime_ids)
            source_rows = source.size(-2)
            if not 0 < result_rows <= source_rows:
                raise ValueError(
                    "Depth restriction result rows must be within the source "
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
            data = selected if invocation.in_place else selected.clone()
            return (data,)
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
            if (
                invocation.attributes.get("polynomial_domain", "coefficient")
                == "ntt"
            ):
                component = rns_ops.add_lazy(
                    ciphertext[0], plaintext, parameters
                )
                if invocation.in_place:
                    ciphertext[0].copy_(component)
                    return (ciphertext,)
            elif invocation.in_place:
                ckks_ops.add_prepared_plaintext_component_(
                    ciphertext[0], plaintext, parameters
                )
                return (ciphertext,)
            else:
                component = ckks_ops.add_prepared_plaintext_component(
                    ciphertext[0], plaintext, parameters
                )
            return (torch.cat((component.unsqueeze(0), ciphertext[1:]), dim=0),)
        if plaintext.shape[:-2].numel() == 1:
            return (rns_ops.montgomery_mul(ciphertext, plaintext, parameters),)
        result = torch.empty_like(ciphertext)
        for component, out in zip(ciphertext, result, strict=True):
            rns_ops.montgomery_mul_out(component, plaintext, parameters, out)
        return (result,)


def weighted_sum_operands(invocation, values):
    """Separate ciphertexts, represented plaintexts, sparse rows and parameters."""
    terms = int(invocation.attributes["term_count"])
    groups = int(invocation.attributes.get("group_count", 1))
    layouts = tuple(invocation.attributes.get("plaintext_layouts", ())) or (
        "dense",
    ) * (terms * groups)
    ciphertexts = values[:terms]
    if "plaintext_term_axis" in invocation.attributes:
        # Rows of one stacked plaintext are views; layouts holds their common layout.
        return (
            ciphertexts,
            tuple((p, layouts[0], None) for p in values[terms].unbind(0)),
            values[-1],
        )
    plaintexts = values[terms : terms * (groups + 1)]
    implicit = iter(values[terms * (groups + 1) : -1])
    represented = tuple(
        (p, layout, next(implicit) if layout == "strided_sparse" else None)
        for p, layout in zip(plaintexts, layouts, strict=True)
    )
    return ciphertexts, represented, values[-1]


@dataclass(frozen=True)
class NativeMontgomeryWeightedSumImplementation(_TensorOperandImplementation):
    r"""Compute one or more $\sum_t c_t p_t$ results without term products."""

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
        del resources
        count = cast(int, invocation.attributes["term_count"])
        ciphertexts, represented, parameters = weighted_sum_operands(
            invocation, values
        )
        plaintexts = tuple(p for p, _, _ in represented)
        if any(layout != "dense" for _, layout, _ in represented):
            from fhelium.backend.ckks.arithmetic import (
                NativeCompressedPlaintextImplementation,
            )

            compact = NativeCompressedPlaintextImplementation()
            dense = NativePlaintextArithmeticImplementation()
            outputs = []
            for start in range(0, len(represented), count):
                total = None
                for ciphertext, (plaintext, layout, implicit) in zip(
                    ciphertexts, represented[start : start + count], strict=True
                ):
                    operands = (ciphertext, plaintext)
                    if implicit is not None:
                        operands += (implicit.unsqueeze(-1),)
                    operands += (parameters,)
                    op_type = (
                        "fhelium_rns.multiply_plaintext"
                        if layout == "dense"
                        else "fhelium_rns.multiply_compressed_plaintext"
                    )
                    call = OperationInvocation._from_eager(
                        op_type,
                        len(operands),
                        1,
                        {
                            "compression_layout": layout,
                            "polynomial_domain": "ntt",
                        }
                        if layout != "dense"
                        else {},
                    )
                    term = (dense if layout == "dense" else compact).lower(
                        call, operands, (), builder
                    )[0]
                    if total is None:
                        total = term
                    else:
                        rns_ops.add_standard_(total, term, parameters)
                outputs.append(total)
            return (
                torch.stack(outputs, dim=1)
                if invocation.operation
                == "fhelium_rns.montgomery_weighted_sums"
                else outputs[0],
            )
        if invocation.operation == "fhelium_rns.montgomery_weighted_sums":
            return (
                rns_ops.montgomery_weighted_sums(
                    list(ciphertexts),
                    list(plaintexts),
                    cast(int, invocation.attributes["group_count"]),
                    parameters,
                ),
            )
        return (
            rns_ops.montgomery_weighted_sum(
                list(ciphertexts), list(plaintexts), parameters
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
        return (torch.stack(values, dim=0),)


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

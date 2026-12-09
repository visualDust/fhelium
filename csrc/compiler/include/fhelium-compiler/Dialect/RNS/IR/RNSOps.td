//===- RNSOps.td - FHElium RNS dialect ---------------------*- tablegen -*-===//
//
// Residue-level operations on CKKS values. Operands are ciphertext and
// plaintext values whose types keep the CKKS value state, followed by the
// numerical tables that the operation reads. A table is a
// `fhelium_rns.table` value whose description names the table by the prime
// ids and other facts it is computed from; linking resolves each distinct
// description to one Tensor.
//
//===----------------------------------------------------------------------===//

#ifndef FHELIUM_DIALECT_RNS_OPS
#define FHELIUM_DIALECT_RNS_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/RegionKindInterface.td"

def RNS_Dialect : Dialect {
  let name = "fhelium_rns";
  let summary = "Residue-number-system operations on CKKS values";
  let description = [{
    Each operation computes its result row by row over the prime ids of its
    operand state; standard residues lie in $[0, q_i)$ and Montgomery residues
    represent $rR \bmod q_i$. Trailing `!fhelium_rns.table` operands are the
    numerical tables named by the `parameter_names` attribute or, for
    single-table operations, the RNS parameters of the result prime ids.
  }];
  let cppNamespace = "::fhelium::rns";
  let useDefaultTypePrinterParser = 1;
}

def RNS_TableType : TypeDef<RNS_Dialect, "Table"> {
  let mnemonic = "table";
  let summary = "Numerical table resolved at linking";
}

def RNS_TableOp : Op<RNS_Dialect, "table", [Pure]> {
  let summary = "Name a numerical table by its description";
  let description = [{
    `description` holds `kind` and the fields that determine the table:
    prime ids, transform direction and index, rescale source and target
    bases, rounding and NTT algorithm. Together with the module's
    `fhelium_ckks.primes` it determines the table entries.
  }];
  let arguments = (ins DictionaryAttr:$description);
  let results = (outs RNS_TableType:$result);
  let assemblyFormat = "$description attr-dict";
}

// Operands: values first, tables after. Operation attributes record the
// facts the Backend invocation reads (for example `parameter_names`,
// `rounding`, `input_domain`, `ntt_backend`).
class RNS_Op<string mnemonic>
    : Op<RNS_Dialect, mnemonic, [Pure]> {
  let arguments = (ins Variadic<AnyType>:$inputs);
  let results = (outs AnyType:$result);
}

def RNS_AddStandardOp : RNS_Op<"add_standard"> {
  let summary = "$c_j = a_j + b_j \\bmod q_i$";
}
def RNS_SubtractStandardOp : RNS_Op<"subtract_standard"> {
  let summary = "$c_j = a_j - b_j \\bmod q_i$";
}
def RNS_NegateStandardOp : RNS_Op<"negate_standard"> {
  let summary = "$c_j = -a_j \\bmod q_i$";
}
def RNS_TensorProductOp : RNS_Op<"tensor_product"> {
  let summary = "$(a_0b_0, a_0b_1 + a_1b_0, a_1b_1)$ of NTT/Montgomery CT2 operands";
}
def RNS_MultiplyPlaintextOp : RNS_Op<"multiply_plaintext"> {
  let summary = "Componentwise Montgomery product with one plaintext polynomial";
}
def RNS_AddPlaintextOp : RNS_Op<"add_plaintext"> {
  let summary = "Add one plaintext polynomial to component 0";
}
def RNS_MultiplyCompressedPlaintextOp : RNS_Op<"multiply_compressed_plaintext"> {
  let summary = "Componentwise Montgomery product with the expansion of a compressed plaintext of `compression_layout`";
}
def RNS_AddCompressedPlaintextOp : RNS_Op<"add_compressed_plaintext"> {
  let summary = "Add the expansion of a compressed plaintext of `compression_layout` to component 0 in `polynomial_domain`";
}
def RNS_MultiplyIntegerScalarOp : RNS_Op<"multiply_integer_scalar"> {
  let summary = "$c_j = k c_j \\bmod q_i$ with the row residues $kR \\bmod q_i$ of the integer `scalar` $k$";
}
def RNS_StandardToMontgomeryOp : RNS_Op<"standard_to_montgomery"> {
  let summary = "$r \\mapsto rR \\bmod q_i$";
}
def RNS_MontgomeryToStandardOp : RNS_Op<"montgomery_to_standard"> {
  let summary = "$rR \\mapsto r \\bmod q_i$";
}
def RNS_SumStandardBatchOp : RNS_Op<"sum_standard_batch"> {
  let summary = "$\\sum_k x^{(k)} \\bmod q_i$ along data axis `dim` of standard residues, which the result drops";
}
def RNS_RestrictBasisOp : RNS_Op<"restrict_basis"> {
  let summary = "Select the rows of the result type's subbasis";
}
def RNS_RescaleOp : RNS_Op<"rescale"> {
  let summary = "Divide by the product $D$ of the dropped primes and restore entering primes";
}
def RNS_ExtractComponentOp : RNS_Op<"extract_component"> {
  let summary = "Component `component` as a one-component value";
}
def RNS_PackTwoComponentsOp : RNS_Op<"pack_two_components"> {
  let summary = "Pack two one-component values into a CT2";
}
def RNS_PackThreeComponentsOp : RNS_Op<"pack_three_components"> {
  let summary = "Pack three one-component values into a CT3";
}
def RNS_CoefficientAutomorphismOp : RNS_Op<"coefficient_automorphism"> {
  let summary = "$X \\mapsto X^g$ on coefficient residues through index and sign tables";
}
def RNS_HybridModUpDigitOp : RNS_Op<"hybrid_modup_digit"> {
  let summary = "Extend one key-switch digit from its Q primes to QP";
}
def RNS_KeySwitchDigitProductOp : RNS_Op<"key_switch_digit_product"> {
  let summary = "Product of one extended digit with its key digit planes";
}
def RNS_AddMontgomeryLazyOp : RNS_Op<"add_montgomery_lazy"> {
  let summary = "Sum of Montgomery residues with deferred reduction";
}
def RNS_ModDownQpToQOp : RNS_Op<"moddown_qp_to_q"> {
  let summary = "$\\lfloor v / P \\rceil$ from QP to Q residues";
}
def RNS_ModDownNttQpToQOp : RNS_Op<"moddown_ntt_qp_to_q"> {
  let summary = "$\\widehat{v}_Q P^{-1} + \\operatorname{NTT}_Q(c_0 - r P^{-1})$ from NTT/QP to NTT/Q residues";
  let description = [{
    Operands: the NTT/QP key-product sum, optionally a coefficient/standard
    Q polynomial $c_0$ added to component zero before the forward
    transform, then the `moddown_ntt` key-switch tables. $r$ is the
    rounded P-row remainder of the coefficient representation.
  }];
}
def RNS_CrtModUpDigitOp : RNS_Op<"crt_modup_digit"> {
  let summary = "Approximate CRT extension of rows [`start`, `start` + `count`) of a Q coefficient polynomial to QP";
  let description = [{
    Operands: the coefficient/standard Q polynomial and the CRT table of
    digit `digit_index` (`basis_conversion` crt or normalized_crt). The
    result holds the QP rows in coefficient/Montgomery residues. With
    `skip_source_rows`, rows [`start`, `start` + `count`) of the result are
    unspecified; its consumer reads them from another value.
  }];
}
def RNS_ModDownAddRescaleOp : RNS_Op<"moddown_add_rescale"> {
  let summary = "Relinearization quotient: $\\lfloor (b + \\sum_j d_j k_j) / (P D) \\rceil$ on the next basis";
  let description = [{
    Operands: the NTT/QP key-product sum, the NTT base (the CT3 of a
    relinearization or the unrotated CT2 sum of a rotation sum), then the
    `q_parameters` and `joint_` tables of the relinearization.
  }];
}
def RNS_MontgomeryWeightedSumOp : RNS_Op<"montgomery_weighted_sum"> {
  let summary = "$y = \\sum_t c_t \\tilde p_t R^{-1} \\bmod q_i$ over NTT/Montgomery terms";
  let description = [{
    Operands: `term_count` ciphertexts, then the plaintexts, then the RNS
    parameters. The plaintexts are one value per term or, with
    `plaintext_form`, one value for all terms: `stacked` enumerates the terms
    along the leading batch axis of one plaintext, and `table` is a material
    whose `members` list the separately stored items (see
    `fhelium-group-plaintext-operands`), bound as a table of their addresses;
    a table form records the batch element count of one item in
    `plaintext_batch` and, for compressed items, their `unique_count` in
    `plaintext_extent`.
    `plaintext_layouts`
    lists the plaintext layouts (`dense`, `cyclic`, `contiguous` or
    `strided_sparse`); $\\tilde p_t$ is plaintext $t$ expanded to the ring
    dimension under its layout. A `strided_sparse` plaintext value carries its
    compact rows and its implicit rows.
  }];
}
def RNS_MontgomeryWeightedSumsOp : RNS_Op<"montgomery_weighted_sums"> {
  let summary = "$y_g = \\sum_t c_t \\tilde p_{g,t} R^{-1} \\bmod q_i$ for `group_count` plaintext rows";
  let description = [{
    Operands: `term_count` ciphertexts, then the row-major
    `group_count` x `term_count` plaintexts, then the RNS parameters.
    `plaintext_form` and `plaintext_layouts` describe the plaintexts as in
    `montgomery_weighted_sum`; one stacked or table plaintext enumerates the
    group-major items. The group axis precedes the ciphertexts' batch
    axes.
  }];
}
def RNS_SumIntegerScalarProductsOp : RNS_Op<"sum_integer_scalar_products"> {
  let summary = "$y_g = \\sum_k (W_{gk} \\bmod q_i)\\, x_k \\bmod q_i$ for an integer weight matrix $W$";
  let description = [{
    Operands: the $K$ terms (or one value whose data axis 1 enumerates
    them), the integer weights of shape `[G, K]` or `[K]`, then the RNS
    parameters. A 2-D weight matrix inserts the group axis at data axis 1.
    `weight_bits`, when present, bounds $|W_{gk}| < 2^{b}$.
  }];
}
def RNS_ScaleAndPadRowsOp : RNS_Op<"scale_and_pad_rows"> {
  let summary = "Multiply row $i$ by the Montgomery scalar $m_i R$ and append `pad_rows` zero rows";
  let description = [{
    Operands: the value, the row scalars and the RNS parameters of the
    value's rows.
  }];
}
def RNS_RoundedTrailingQuotientOp : RNS_Op<"rounded_trailing_quotient"> {
  let summary = "$\\lfloor (x + h) / D \\rfloor$ for the product $D$ of the trailing `drop_count` rows";
  let description = [{
    Operands: the coefficient/standard value, then the quotient table
    (row parameters, inverses and, for nearest `rounding`, the half
    offset $h = (D-1)/2$). The result holds the surviving rows.
  }];
}
def RNS_AliasOp : RNS_Op<"alias"> {
  let summary = "The operand's residues under the result type";
  let description = [{
    The result shares the operand's storage; `reinterpret_scale` lowers to
    it, changing only the actual scale.
  }];
}

def RNS_FusedOp : Op<RNS_Dialect, "fused",
    [IsolatedFromAbove, SingleBlock, Pure]> {
  let summary = "Operations executed by one generated kernel group";
  let description = [{
    The body computes the yielded values from the block arguments, which
    are the region inputs in order. `implementation` names the Backend
    fusion implementation that generates the kernels. `montgomery_sites`
    is the selected maximum of Montgomery call sites per generated kernel.
  }];
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$implementation,
                       I64Attr:$montgomery_sites);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def RNS_YieldOp : Op<RNS_Dialect, "yield", [Terminator, HasParent<"FusedOp">, Pure]> {
  let summary = "Results of a fused region";
  let arguments = (ins Variadic<AnyType>:$values);
}

#endif // FHELIUM_DIALECT_RNS_OPS

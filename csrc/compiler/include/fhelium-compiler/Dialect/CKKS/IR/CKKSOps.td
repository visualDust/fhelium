//===- CKKSOps.td - CKKS operations ------------------------*- tablegen -*-===//
//
// Result types follow from operand types and operation attributes through
// InferTypeOpInterface, so builders compute the same state transitions that
// Eager applies to its values. Operations that change the prime basis take
// their target basis and scale from the result type.
//
//===----------------------------------------------------------------------===//

#ifndef FHELIUM_DIALECT_CKKS_OPS
#define FHELIUM_DIALECT_CKKS_OPS

include "fhelium-compiler/Dialect/CKKS/IR/CKKSTypes.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/SymbolInterfaces.td"

class CKKS_Op<string mnemonic, list<Trait> traits = []>
    : Op<CKKS_Dialect, mnemonic, !listconcat(traits, [Pure])>;

class CKKS_InferOp<string mnemonic, list<Trait> traits = []>
    : CKKS_Op<mnemonic, !listconcat(traits, [DeclareOpInterfaceMethods<InferTypeOpInterface>])>;

// The Engine's random stream: stochastic rounding draws from it at every
// execution, so these operations are neither merged nor removed and keep
// their program order.
def CKKS_RandomStream : Resource<"::fhelium::ckks::RandomStream">;

class CKKS_RandomOp<string mnemonic>
    : Op<CKKS_Dialect, mnemonic,
         [MemoryEffects<[MemRead<CKKS_RandomStream>, MemWrite<CKKS_RandomStream>]>,
          DeclareOpInterfaceMethods<InferTypeOpInterface>]>;

def CKKS_MaterialOp : CKKS_Op<"material"> {
  let summary = "Reference a caller-bound value by symbol";
  let description = [{
    The result names the material bound to `symbol` at execution:
    a public Tensor, a key or a prepared plaintext. A plaintext group has the
    string array `members`, the symbols of separately stored plaintexts, and
    the integer array `items`: item $i$ of the result's leading batch axis is
    material `members[i]` when `items[i]` is negative and its batch item
    `items[i]` otherwise.
  }];
  let arguments = (ins StrAttr:$symbol);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$symbol attr-dict `:` type($result)";
}

def CKKS_EncodeOp : CKKS_RandomOp<"encode"> {
  let summary = "Encode a public message as integer coefficients";
  let description = [{
    $m(X)=\mathrm{RandRound}(\Delta\,\sigma^{-1}(z))$ with $\Delta$ =
    `scale`; leading message axes form the batch shape. The plaintext
    records the Q basis `prime_ids` for its later RNS reduction. An empty
    `prime_ids` leaves placement to basis assignment and scale `0` leaves
    the scale to scale assignment.
  }];
  let arguments = (ins AnyRankedTensor:$message, DenseI64ArrayAttr:$prime_ids,
                       F64Attr:$scale);
  let results = (outs CKKS_Plaintext:$result);
  let assemblyFormat = "$message attr-dict `:` type($message) `->` type($result)";
}

def CKKS_PrepareCompressedOp : CKKS_RandomOp<"prepare_compressed"> {
  let summary = "Encode one period of slots as a compressed Montgomery plaintext";
  let description = [{
    The last message axis, of period $r$, repeats to fill the slots; with
    $U$ = `unique_count` and $R=N/U$, $p(X)=a(X^R)$ is encoded from $U$
    coefficients per residue row at actual scale `scale`. A `coefficient`
    result has the `strided_sparse` layout and an `ntt` result the
    `contiguous` layout; residues are Montgomery.
  }];
  let arguments = (ins AnyRankedTensor:$message, DenseI64ArrayAttr:$prime_ids,
                       F64Attr:$scale, I64Attr:$unique_count,
                       DefaultValuedAttr<StrAttr, "\"ntt\"">:$polynomial_domain,
                       DefaultValuedAttr<StrAttr, "\"Q\"">:$modulus_basis);
  let results = (outs CKKS_CompressedPlaintext:$result);
  let assemblyFormat = "$message attr-dict `:` type($message) `->` type($result)";
}

def CKKS_ToRnsOp : CKKS_InferOp<"to_rns"> {
  let summary = "Reduce integer coefficients modulo the Q or QP basis of the plaintext";
  let arguments = (ins CKKS_Plaintext:$source,
                       DefaultValuedAttr<StrAttr, "\"Q\"">:$modulus_basis);
  let results = (outs CKKS_Plaintext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_ToMontgomeryOp : CKKS_InferOp<"to_montgomery"> {
  let summary = "Map standard residues $r$ to $rR \\bmod q_i$";
  let arguments = (ins CKKS_Plaintext:$source);
  let results = (outs CKKS_Plaintext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_ToStandardOp : CKKS_InferOp<"to_standard"> {
  let summary = "Map Montgomery residues $rR$ to $r \\bmod q_i$; domain, basis and scale are unchanged";
  let arguments = (ins CKKS_Plaintext:$source);
  let results = (outs CKKS_Plaintext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_ToNttOp : CKKS_InferOp<"to_ntt"> {
  let summary = "Forward negacyclic NTT to the NTT/Montgomery state";
  let arguments = (ins CKKS_Value:$source);
  let results = (outs CKKS_Value:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_FromNttOp : CKKS_InferOp<"from_ntt"> {
  let summary = "Inverse NTT; ciphertexts return to standard residues, plaintexts stay Montgomery";
  let arguments = (ins CKKS_Value:$source);
  let results = (outs CKKS_Value:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_CopyOp : CKKS_InferOp<"copy"> {
  let summary = "Value copy; the result has the source state";
  let arguments = (ins CKKS_AnyValue:$source);
  let results = (outs CKKS_AnyValue:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_AddOp : CKKS_InferOp<"add", [Commutative]> {
  let summary = "$c'_j = c^{(l)}_j + c^{(r)}_j \\pmod{q_i}$; component count is the larger one";
  let arguments = (ins CKKS_Ciphertext:$lhs, CKKS_Ciphertext:$rhs);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
  let hasVerifier = 1;
}

def CKKS_SubtractOp : CKKS_InferOp<"subtract"> {
  let summary = "$c'_j = c^{(l)}_j - c^{(r)}_j \\pmod{q_i}$";
  let arguments = (ins CKKS_Ciphertext:$lhs, CKKS_Ciphertext:$rhs);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
  let hasVerifier = 1;
}

def CKKS_NegateOp : CKKS_InferOp<"negate"> {
  let summary = "$c'_j = -c_j \\pmod{q_i}$";
  let arguments = (ins CKKS_Ciphertext:$source);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasFolder = 1;
}

def CKKS_MultiplyIntegerScalarOp : CKKS_InferOp<"multiply_integer_scalar"> {
  let summary = "$c'_j = k c_j \\pmod{q_i}$ for the unscaled integer $k$ = `scalar`; the state is unchanged";
  let arguments = (ins CKKS_Ciphertext:$source, APIntAttr:$scalar);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasFolder = 1;
}

def CKKS_AddScalarOp : CKKS_RandomOp<"add_scalar"> {
  let summary = "Add $k = \\mathrm{RandRound}(u \\delta)$ to the constant coefficient of $c_0$ for $u$ = `scalar`, $\\delta$ = `scalar_scale`; the state is unchanged";
  let description = [{
    The rounding samples at every execution from the Engine's random
    stream, as Eager does. The decoded increment is $k/\Delta$.
  }];
  let arguments = (ins CKKS_Ciphertext:$source, F64Attr:$scalar, F64Attr:$scalar_scale);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_MultiplyScalarOp : CKKS_RandomOp<"multiply_scalar"> {
  let summary = "$c'_j = k c_j$ for $k = \\mathrm{RandRound}(u \\delta)$; $\\Delta' = \\Delta \\delta$";
  let arguments = (ins CKKS_Ciphertext:$source, F64Attr:$scalar, F64Attr:$scalar_scale);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_SumBatchOp : CKKS_InferOp<"sum_batch"> {
  let summary = "$c'_j = \\sum_k c^{(k)}_j \\bmod q_i$ over batch axis `dim`, which the result drops";
  let arguments = (ins CKKS_Ciphertext:$source, DefaultValuedAttr<I64Attr, "0">:$dim);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_ReinterpretScaleOp : CKKS_InferOp<"reinterpret_scale"> {
  let summary = "Assign actual scale `scale` to unchanged residues";
  let arguments = (ins CKKS_Ciphertext:$source, F64Attr:$scale);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasFolder = 1;
}

def CKKS_SelectBatchOp : CKKS_InferOp<"select_batch"> {
  let summary = "Batch item `index` along batch axis `dim`; the result drops that axis";
  let arguments = (ins CKKS_AnyValue:$source, I64Attr:$index,
                       DefaultValuedAttr<I64Attr, "0">:$dim);
  let results = (outs CKKS_AnyValue:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_MultiplyOp : CKKS_InferOp<"multiply", [Commutative]> {
  let summary = "Tensor product of NTT/Montgomery ciphertexts; $\\Delta' = \\Delta_l \\Delta_r$, three components";
  let arguments = (ins CKKS_Ciphertext:$lhs, CKKS_Ciphertext:$rhs);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
  let hasVerifier = 1;
}

def CKKS_MultiplyPlaintextOp : CKKS_InferOp<"multiply_plaintext"> {
  let summary = "Slotwise NTT product with a plaintext; $\\Delta' = \\Delta_c \\Delta_p$";
  let description = [{
    $c'_j = c_j p$ pointwise modulo every active prime. A compressed
    plaintext multiplies as its expansion.
  }];
  let arguments = (ins CKKS_Ciphertext:$ciphertext, CKKS_AnyPlaintext:$plaintext);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$ciphertext `,` $plaintext attr-dict `:` type($ciphertext) `,` type($plaintext) `->` type($result)";
}

def CKKS_AddPlaintextOp : CKKS_InferOp<"add_plaintext"> {
  let summary = "$(c_0 + p, c_1, \\ldots)$ for a Montgomery plaintext in the ciphertext's domain at equal scale";
  let arguments = (ins CKKS_Ciphertext:$ciphertext, CKKS_AnyPlaintext:$plaintext);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$ciphertext `,` $plaintext attr-dict `:` type($ciphertext) `,` type($plaintext) `->` type($result)";
}

def CKKS_SumPlaintextProductsOp : CKKS_InferOp<"sum_plaintext_products", [AttrSizedOperandSegments]> {
  let summary = "$y = \\sum_t c_t p_t$ over NTT/Montgomery terms; $\\Delta' = \\Delta_c \\Delta_p$";
  let description = [{
    Term $t$ pairs `ciphertexts[t]` with `plaintexts[t]`. All ciphertexts
    share one state and all plaintexts one actual scale. `implementation`
    and `term_chunk_size` carry the caller's selection of the fused
    implementation, when given. With `group_count` $G$, the plaintexts form a
    row-major $G \times T$ matrix and result batch item $g$ is
    $y_g = \sum_t c_t p_{g,t}$; the group axis precedes the ciphertexts'
    batch axes. A single plaintext for more than one product holds the
    row-major items along its leading batch axes, `[G T]` or `[G, T]`.
  }];
  let arguments = (ins Variadic<CKKS_Ciphertext>:$ciphertexts,
                       Variadic<CKKS_AnyPlaintext>:$plaintexts,
                       OptionalAttr<StrAttr>:$implementation,
                       OptionalAttr<I64Attr>:$term_chunk_size,
                       OptionalAttr<I64Attr>:$group_count);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "`(` $ciphertexts `)` `,` `(` $plaintexts `)` attr-dict `:` `(` type($ciphertexts) `)` `,` `(` type($plaintexts) `)` `->` type($result)";
}

def CKKS_SumIntegerScalarProductsOp : CKKS_InferOp<"sum_integer_scalar_products"> {
  let summary = "$y_g = \\sum_k W_{gk} c_k \\bmod q_i$ for an integer matrix $W$; $\\Delta' = \\Delta_0 \\cdot$ `weight_scale`";
  let description = [{
    `weights` is an integer Tensor of shape `[G, K]` or `[K]`. With $K$
    ciphertext operands, operand $k$ is term $k$; otherwise the single
    ciphertext enumerates the terms along its first batch axis. Every
    component and coefficient of every active prime row computes
    $y_g = \sum_k (W_{gk} \bmod q_i)\, c_k$, in either polynomial domain and
    residue representation. The terms share the prime basis, domain,
    representation and component count; these fields are
    unchanged. The result scale is $\Delta_0$ `weight_scale` for the first
    term's scale $\Delta_0$; a term with another scale $\Delta_k$ carries the
    ratio $\Delta_0/\Delta_k$ in its weights. A 2-D `weights` inserts the
    group axis $G$ before the remaining batch axes. `weight_bits`, when
    given, bounds $|W_{gk}| < 2^{b}$ and lets the Backend use fewer weight
    digits.
  }];
  let arguments = (ins Variadic<CKKS_Ciphertext>:$ciphertexts,
                       AnyRankedTensor:$weights,
                       DefaultValuedAttr<F64Attr, "1.0">:$weight_scale,
                       OptionalAttr<I64Attr>:$weight_bits);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "`(` $ciphertexts `)` `,` $weights attr-dict `:` `(` type($ciphertexts) `)` `,` type($weights) `->` type($result)";
}

// Key switching options shared by relinearize, rotate, rotate_many and
// conjugate, with the Eager defaults.
defvar KeySwitchOptions = (ins
  DefaultValuedAttr<StrAttr, "\"coefficient\"">:$output_domain,
  DefaultValuedAttr<StrAttr, "\"nearest\"">:$moddown_rounding,
  DefaultValuedAttr<StrAttr, "\"exact\"">:$basis_conversion);

def CKKS_RelinearizeOp : CKKS_Op<"relinearize"> {
  let summary = "Key-switch the $s^2$ component of a CT3 to a CT2 in `output_domain`";
  let description = [{
    Without `rescale`, the result keeps the source basis and scale. With
    `rescale`, the quotient also divides by the primes the result basis
    drops: the result type gives the basis $B'$ and
    $\Delta' = \Delta / \rho$ for the rescale ratio $\rho = D/R$.
  }];
  let arguments = !con((ins CKKS_Ciphertext:$source, CKKS_Key:$key),
                       KeySwitchOptions,
                       (ins DefaultValuedAttr<BoolAttr, "false">:$rescale,
                            DefaultValuedAttr<StrAttr, "\"nearest\"">:$rescale_rounding));
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source `,` $key attr-dict `:` type($source) `,` type($key) `->` type($result)";
}

def CKKS_RotateOp : CKKS_InferOp<"rotate"> {
  let summary = "Slot rotation $z \\mapsto \\mathrm{torch.roll}(z, \\text{step})$ with the Galois key of `step`";
  let arguments = !con((ins CKKS_Ciphertext:$source, CKKS_Key:$key, I64Attr:$step),
                       KeySwitchOptions);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source `,` $key attr-dict `:` type($source) `,` type($key) `->` type($result)";
}

def CKKS_RotateManyOp : CKKS_InferOp<"rotate_many"> {
  let summary = "Rotations of one ciphertext by `steps[i]` with `keys[i]`";
  let description = [{
    Result `i` equals `rotate` by `steps[i]` with `keys[i]`. With
    `use_hoisting`, the rotations share one key-switch decomposition of the
    source.
  }];
  let arguments = !con((ins CKKS_Ciphertext:$source, Variadic<CKKS_Key>:$keys,
                            DenseI64ArrayAttr:$steps,
                            DefaultValuedAttr<BoolAttr, "true">:$use_hoisting),
                       KeySwitchOptions);
  let results = (outs Variadic<CKKS_Ciphertext>:$results);
  let assemblyFormat = "$source `,` `(` $keys `)` attr-dict `:` type($source) `,` `(` type($keys) `)` `->` type($results)";
}

def CKKS_SwitchKeyOp : CKKS_InferOp<"switch_key"> {
  let summary = "Hybrid key switch of a CT2 from the key's source secret to its destination secret";
  let description = [{
    For $c_0 + c_1 s_{src}$, the corrections $(d_0, d_1)$ of $c_1$ under
    $s_{dst}$ give $(c_0 + d_0, d_1)$. Basis and scale are unchanged.
  }];
  let arguments = !con((ins CKKS_Ciphertext:$source, CKKS_Key:$key),
                       KeySwitchOptions);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source `,` $key attr-dict `:` type($source) `,` type($key) `->` type($result)";
}

def CKKS_ConjugateOp : CKKS_InferOp<"conjugate"> {
  let summary = "Slotwise complex conjugation $z \\mapsto \\bar z$ through $X \\mapsto X^{2N-1}$";
  let arguments = !con((ins CKKS_Ciphertext:$source, CKKS_Key:$key),
                       KeySwitchOptions);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source `,` $key attr-dict `:` type($source) `,` type($key) `->` type($result)";
}

def CKKS_RotationSumOp : CKKS_Op<"rotation_sum", [AttrSizedOperandSegments]> {
  let summary = "$\\sum_t \\mathrm{torch.roll}(z_t, s_t)$ with one rounded quotient of the summed key products";
  let description = [{
    Term $t$ rotates `sources[t]` by `steps[t]`; a zero step adds the source
    unrotated, and the nonzero steps take `keys` in order. All sources
    share one CT2 state in coefficient/standard or NTT/Montgomery
    residues. With key products $v$ over QP and unrotated components $a$
    over Q, the result is $\lfloor (v + P a + h) / P \rfloor$ over Q in
    coefficient/standard residues. With `rescale`, the same quotient also
    divides by the primes the result basis drops, so that
    $\Delta' = \Delta / \rho$, rounded with `moddown_rounding`; the result
    type gives the basis and scale.
  }];
  let arguments = (ins Variadic<CKKS_Ciphertext>:$sources, Variadic<CKKS_Key>:$keys,
                       DenseI64ArrayAttr:$steps,
                       DefaultValuedAttr<BoolAttr, "false">:$rescale,
                       DefaultValuedAttr<StrAttr, "\"nearest\"">:$moddown_rounding,
                       DefaultValuedAttr<StrAttr, "\"exact\"">:$basis_conversion);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "`(` $sources `)` `,` `(` $keys `)` attr-dict `:` `(` type($sources) `)` `,` `(` type($keys) `)` `->` type($result)";
}

def CKKS_MultiplyMonomialOp : CKKS_InferOp<"multiply_monomial"> {
  let summary = "$c'_j(X) = X^e c_j(X) \\bmod (X^N + 1)$ for $e$ = `exponent` on coefficient/standard residues; the state is unchanged";
  let arguments = (ins CKKS_Ciphertext:$source, I64Attr:$exponent);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_StackBatchOp : CKKS_InferOp<"stack_batch"> {
  let summary = "Stack values of one state on a new leading batch axis";
  let arguments = (ins Variadic<CKKS_AnyValue>:$sources);
  let results = (outs CKKS_AnyValue:$result);
  let assemblyFormat = "`(` $sources `)` attr-dict `:` `(` type($sources) `)` `->` type($result)";
}

def CKKS_RescaleOp : CKKS_Op<"rescale"> {
  let summary = "Move to the result basis $B'$ and divide by $D/R$: $\\Delta' = \\Delta R / D$";
  let description = [{
    $D$ is the product of the source primes outside $B'$ and $R$ the
    product of the primes of $B'$ outside the source basis; the result type
    gives $B'$ and $\Delta'$. `rounding` selects the nearest or floor
    quotient, as in Eager.
  }];
  let arguments = (ins CKKS_Ciphertext:$source,
                       DefaultValuedAttr<StrAttr, "\"nearest\"">:$rounding);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_ModSwitchOp : CKKS_Op<"mod_switch"> {
  let summary = "Move to the result basis: a row selection when it is a subbasis of the source, otherwise a scaled rescale to the result scale";
  let arguments = (ins CKKS_Ciphertext:$source);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasFolder = 1;
}

def CKKS_ModulusRaiseOp : CKKS_Op<"modulus_raise"> {
  let summary = "Centered extension of a coefficient CT2 to the result basis";
  let description = [{
    Each component's residues modulo the source product $q$ are lifted to
    the representative in $[-(q-1)/2, (q-1)/2]$ and reduced modulo the
    target primes; the decryption phase gains $q \cdot I$ for an integer
    polynomial $I$. The actual scale is unchanged; the result is a
    coefficient/standard CT2 on the basis of its type.
  }];
  let arguments = (ins CKKS_Ciphertext:$source);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def CKKS_EncapsulatedModulusRaiseOp : CKKS_Op<"encapsulated_modulus_raise"> {
  let summary = "Switch to the intermediate secret $t$, center-raise, and switch back to $s$ on the result basis";
  let description = [{
    `low_key` encodes $P_\mathrm{low} E_j s$ under $t$ over the source Q
    primes and `low_p_moduli`; `return_key` encodes $D t$ under $s$ with
    $D = g P_\mathrm{return}$ for guard prime $g$ = `return_prime` over
    [$g$, full Q, `return_p_moduli`]. After the low switch the centered
    components $c_i$ give $(c_0, 0) + \operatorname{Round}(c_1 H / D)$. The
    actual scale is unchanged; the result is a coefficient/standard CT2 on
    the basis of its type.
  }];
  let arguments = (ins CKKS_Ciphertext:$source, CKKS_Key:$low_key,
                       CKKS_Key:$return_key,
                       DenseI64ArrayAttr:$low_p_moduli, I64Attr:$return_prime,
                       DenseI64ArrayAttr:$return_p_moduli,
                       DefaultValuedAttr<StrAttr, "\"nearest\"">:$moddown_rounding);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$source `,` $low_key `,` $return_key attr-dict `:` type($source) `,` type($low_key) `,` type($return_key) `->` type($result)";
}

def CKKS_BootstrapOp : CKKS_Op<"bootstrap", [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Refresh a ciphertext by the bootstrapping algorithm of `callee`";
  let description = [{
    `callee` is a private `func.func` from the source ciphertext type to the
    result type that holds the captured algorithm: modulus raising,
    CoeffsToSlots, EvalMod and SlotsToCoeffs over its prepared materials.
    The result basis and scale are those of the callee result, so the
    basis transition $B_\mathrm{in} \to B_\mathrm{out}$, which restores
    primes, is the callee's. Operations that
    bootstrap one prepared plan at one input type share the callee; Backend
    lowering replaces each with a `func.call` of it.
  }];
  let arguments = (ins CKKS_Ciphertext:$source, FlatSymbolRefAttr:$callee);
  let results = (outs CKKS_Ciphertext:$result);
  let assemblyFormat = "$callee `(` $source `)` attr-dict `:` type($source) `->` type($result)";
}

def CKKS_CallOp : Op<CKKS_Dialect, "call"> {
  let summary = "Call a separately compiled function";
  let description = [{
    `callee` identifies one specialization of a compiled function: its call
    signature, the value states of its results and the constants it reads.
    The operands are the Ciphertext arguments of that specialization in
    order, whose types are the argument states it was compiled for, followed
    by the materials that vary between its calls: the plaintexts, keys and
    Tensors of the call arguments and the prepared materials derived from
    them. The results are its Ciphertext results with the states that
    specialization produces. The operation is opaque to the CKKS and RNS passes: placement
    brings each operand to its written state before the call, and no
    rewrite moves, hoists or fuses operations across it. Linking runs the
    callee's linked function as a call of the caller's schedule.
  }];
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$callee);
  let results = (outs Variadic<CKKS_Ciphertext>:$results);
  let assemblyFormat = "$callee `(` $inputs `)` attr-dict `:` functional-type($inputs, $results)";
}

//===----------------------------------------------------------------------===//
// Public Tensor preparation
//===----------------------------------------------------------------------===//

def CKKS_TensorCallOp : Op<CKKS_Dialect, "tensor_call"> {
  let summary = "Call a PyTorch operator on public Tensors";
  let description = [{
    `target` names an ATen operator overload, for example
    `aten::mul.Tensor`. `descriptor` is the JSON encoding of its positional
    and keyword arguments, in which entry `{"kind": "ssa", "operand": i}`
    stands for operand `i`. Results are the operator's Tensor results in
    order.
  }];
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$target,
                       StrAttr:$descriptor);
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$target `(` $inputs `)` attr-dict `:` functional-type($inputs, $results)";
}

def CKKS_FromTensorsOp : CKKS_Op<"from_tensors"> {
  let summary = "Form a ciphertext or plaintext from its storage Tensors";
  let description = [{
    The result is the value of the result type whose storage Tensors are the
    operands, used without copying: `data` of a ciphertext or plaintext, or
    `data` followed by `implicit_data` of a compressed plaintext. Its prime
    rows are those of the result's depth and modulus basis. Capture records
    this operation for values that a function forms from Tensors computed
    from its arguments, so the value follows the arguments of each call.
  }];
  let arguments = (ins Variadic<AnyRankedTensor>:$tensors);
  let results = (outs CKKS_AnyValue:$result);
  let assemblyFormat = "`(` $tensors `)` attr-dict `:` functional-type($tensors, $result)";
}

#endif // FHELIUM_DIALECT_CKKS_OPS

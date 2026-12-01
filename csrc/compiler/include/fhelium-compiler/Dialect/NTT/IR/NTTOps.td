//===- NTTOps.td - FHElium NTT dialect ---------------------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_NTT_OPS
#define FHELIUM_DIALECT_NTT_OPS

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def NTT_Dialect : Dialect {
  let name = "fhelium_ntt";
  let summary = "Negacyclic NTT transitions of CKKS values";
  let description = [{
    Forward transitions map coefficient-domain residues to NTT/Montgomery
    residues; inverse transitions map NTT/Montgomery residues to coefficient
    residues in standard or Montgomery form. `ntt_backend` names the
    algorithm; the operands following the value are the RNS parameters and
    the transform tables of that algorithm.
  }];
  let cppNamespace = "::fhelium::ntt";
}

class NTT_Op<string mnemonic>
    : Op<NTT_Dialect, mnemonic, [Pure]> {
  let arguments = (ins Variadic<AnyType>:$inputs);
  let results = (outs AnyType:$result);
}

def NTT_CoefficientStandardToNttMontgomeryOp
    : NTT_Op<"coefficient_standard_to_ntt_montgomery"> {
  let summary = "Forward NTT of standard residues to NTT/Montgomery";
}
def NTT_CoefficientMontgomeryToNttMontgomeryOp
    : NTT_Op<"coefficient_montgomery_to_ntt_montgomery"> {
  let summary = "Forward NTT of Montgomery residues to NTT/Montgomery";
  let description = [{
    With `reuse_start` and `reuse_count`, the second operand is an
    NTT/Montgomery value whose rows [`reuse_start`, `reuse_start` +
    `reuse_count`) are congruent to the forward transform of the same rows of
    the first operand. Result rows in that range are read from the second
    operand, the other rows are transformed, and the transform tables follow.
  }];
}
def NTT_NttMontgomeryToCoefficientStandardOp
    : NTT_Op<"ntt_montgomery_to_coefficient_standard"> {
  let summary = "Inverse NTT to coefficient/standard residues";
}
def NTT_AutomorphismOp : NTT_Op<"automorphism"> {
  let summary = "Permute NTT evaluations by the Galois element of a rotation";
  let description = [{
    Operands: the NTT/Montgomery value and the evaluation gather indices of
    the automorphism. Components, rows and residues are preserved.
  }];
}
def NTT_NttMontgomeryToCoefficientMontgomeryOp
    : NTT_Op<"ntt_montgomery_to_coefficient_montgomery"> {
  let summary = "Inverse NTT to coefficient/Montgomery residues";
}

#endif // FHELIUM_DIALECT_NTT_OPS

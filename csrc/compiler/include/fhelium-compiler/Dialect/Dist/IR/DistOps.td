//===- DistOps.td - FHElium collective dialect -------------*- tablegen -*-===//
//
// Collectives over a process group inside a compiled function.
//
//===----------------------------------------------------------------------===//

#ifndef FHELIUM_DIALECT_DIST_OPS
#define FHELIUM_DIALECT_DIST_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Dist_Dialect : Dialect {
  let name = "fhelium_dist";
  let summary = "Rank-local collectives over a process group";
  let cppNamespace = "::fhelium::dist";
  let useDefaultTypePrinterParser = 1;
}

def Dist_GroupType : TypeDef<Dist_Dialect, "Group"> {
  let mnemonic = "group";
  let summary = "A process group, bound as a material when the function runs";
}

def Dist_AllReduceAddCiphertextOp
    : Op<Dist_Dialect, "all_reduce_add_ciphertext",
         [AllTypesMatch<["value", "result"]>]> {
  let summary = "Sum a ciphertext across `group`: $r = \\sum_k v_k \\bmod q_i$ per active Q prime $q_i$";
  let description = [{
    Every rank contributes its local ciphertext $v_k$ of one type; the
    residues of each component and prime row are summed modulo that row's
    prime, which is CKKS addition of the partials. Depth, actual scale,
    domain and residue form are those of the operand. With `root`, a group
    rank, only that rank's result holds the sum and other ranks receive
    zeros.
  }];
  let arguments = (ins AnyType:$value, Dist_GroupType:$group,
                       OptionalAttr<I64Attr>:$root);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$value `,` $group attr-dict `:` type($value)";
}

#endif // FHELIUM_DIALECT_DIST_OPS

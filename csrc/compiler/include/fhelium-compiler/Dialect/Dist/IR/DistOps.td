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
    prime, which is CKKS addition of the partials. Basis, actual scale,
    domain and residue form are those of the operand. With `root`, a group
    rank, only that rank's result holds the sum and other ranks receive
    zeros.
  }];
  let arguments = (ins AnyType:$value, Dist_GroupType:$group,
                       OptionalAttr<I64Attr>:$root);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$value `,` $group attr-dict `:` type($value)";
}

def Dist_BroadcastOp : Op<Dist_Dialect, "broadcast"> {
  let summary = "Copy the root rank's value to every group member";
  let description = [{
    The root supplies `value`; receivers have no payload operand. Every
    result has the root's value type, preserving its CKKS state.
  }];
  let arguments = (ins Optional<AnyType>:$value, Dist_GroupType:$group,
                       I64Attr:$root);
  let results = (outs AnyType:$result);
}

def Dist_AllGatherOp : Op<Dist_Dialect, "all_gather"> {
  let summary = "Gather one equal-layout value from every group member";
  let description = [{
    Results are ordered by group rank and have the operand's type. Each
    result preserves the corresponding rank's value without arithmetic.
  }];
  let arguments = (ins AnyType:$value, Dist_GroupType:$group);
  let results = (outs Variadic<AnyType>:$results);
}

def Dist_GatherOp : Op<Dist_Dialect, "gather"> {
  let summary = "Gather equal-layout values to one group rank";
  let description = [{
    The root receives one result per group rank, in group-rank order, with
    the operand's type. Other ranks have no results. Every rank contributes
    its operand without arithmetic or a change of CKKS state.
  }];
  let arguments = (ins AnyType:$value, Dist_GroupType:$group, I64Attr:$root);
  let results = (outs Variadic<AnyType>:$results);
}

#endif // FHELIUM_DIALECT_DIST_OPS

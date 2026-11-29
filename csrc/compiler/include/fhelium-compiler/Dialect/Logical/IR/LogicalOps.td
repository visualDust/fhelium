//===- LogicalOps.td - FHElium logical dialect -------------*- tablegen -*-===//
//
// Slot-vector arithmetic on CKKS ciphertexts whose relinearization, rescaling
// and depth/scale alignment are placed by fhelium-place-ckks-management.
//
//===----------------------------------------------------------------------===//

#ifndef FHELIUM_DIALECT_LOGICAL_OPS
#define FHELIUM_DIALECT_LOGICAL_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Logical_Dialect : Dialect {
  let name = "fhelium_logical";
  let summary = "Managed slot-vector arithmetic on CKKS ciphertexts";
  let description = [{
    Operands and results are `!fhelium_ckks.ciphertext` values; a public
    operand is a ranked Tensor `[*batch, slots]` of f64 or complex
    elements. A result type is the materialized state: the state after
    every pending relinearization and rescale is applied, a 2-component
    coefficient/standard ciphertext. `fhelium-place-ckks-management`
    replaces it by the pending state of the lazy rule, and
    `fhelium-lower-logical-to-ckks` lowers each operation one to one.
  }];
  let cppNamespace = "::fhelium::logical";
  let dependentDialects = ["::fhelium::ckks::CKKSDialect"];
}

class Logical_Op<string mnemonic, list<Trait> traits = []>
    : Op<Logical_Dialect, mnemonic,
         !listconcat(traits, [DeclareOpInterfaceMethods<InferTypeOpInterface>,
                              DeclareOpInterfaceMethods<MemoryEffectsOpInterface>])> {
  let results = (outs AnyType:$result);
  // Placement replaces the materialized result type by a pending state.
  let extraClassDeclaration = [{
    static bool isCompatibleReturnTypes(::mlir::TypeRange inferred,
                                        ::mlir::TypeRange actual);
  }];
  // An operation that encodes a Tensor or rounds a real scalar draws from
  // the random stream; the others have no effects.
  let extraClassDefinition = [{
    void $cppClass::getEffects(
        ::llvm::SmallVectorImpl<::mlir::SideEffects::EffectInstance<
            ::mlir::MemoryEffects::Effect>>& effects) {
      ::fhelium::logical::randomEffects(getOperation(), effects);
    }
  }];
}

class Logical_BinaryOp<string mnemonic, string equation>
    : Logical_Op<mnemonic> {
  let summary = "Slotwise $z = " # equation # "$; each side is a ciphertext or a public Tensor, at least one a ciphertext";
  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
}

def Logical_AddOp : Logical_BinaryOp<"add", "x + y">;
def Logical_SubtractOp : Logical_BinaryOp<"subtract", "x - y">;
def Logical_MultiplyOp : Logical_BinaryOp<"multiply", "x y">;

def Logical_NegateOp : Logical_Op<"negate"> {
  let summary = "Slotwise $z = -x$";
  let arguments = (ins AnyType:$source);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasFolder = 1;
}

def Logical_AddScalarOp : Logical_Op<"add_scalar"> {
  let summary = "Slotwise $z = x + u$ for the real `scalar` $u$";
  let arguments = (ins AnyType:$source, F64Attr:$scalar);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def Logical_MultiplyScalarOp : Logical_Op<"multiply_scalar"> {
  let summary = "Slotwise $z = u x$; an integer `scalar` multiplies the residues without consuming depth, an f64 `scalar` is encoded at the default scale and rescaled";
  let arguments = (ins AnyType:$source, AnyAttrOf<[APIntAttr, F64Attr]>:$scalar);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasFolder = 1;
}

def Logical_RollOp : Logical_Op<"roll"> {
  let summary = "$z = \\mathrm{torch.roll}(x, \\text{shift})$ over the slots";
  let arguments = (ins AnyType:$source, I64Attr:$shift);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasFolder = 1;
}

def Logical_SumOp : Logical_Op<"sum"> {
  let summary = "Every slot of $z$ holds $\\sum_i x_i$, by $\\log_2 S$ steps $x \\leftarrow x + \\mathrm{roll}(x, 2^i)$";
  let arguments = (ins AnyType:$source);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

#endif // FHELIUM_DIALECT_LOGICAL_OPS

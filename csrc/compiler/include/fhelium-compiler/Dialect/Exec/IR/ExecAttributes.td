//===- ExecAttributes.td - exec operand attributes ---------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_EXEC_ATTRIBUTES
#define FHELIUM_DIALECT_EXEC_ATTRIBUTES

include "fhelium-compiler/Dialect/Exec/IR/ExecDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributes.td"

def Exec_OperandRefAttr : AttrDef<Exec_Dialect, "OperandRef"> {
  let mnemonic = "ref";
  let summary = "Operator or kernel argument read from the operand at `index`";
  let parameters = (ins "int64_t":$index);
  let hasCustomAssemblyFormat = 1;
}

def Exec_TorchConstantAttr : AttrDef<Exec_Dialect, "TorchConstant"> {
  let mnemonic = "torch";
  let summary = "PyTorch dtype, device, layout or memory-format argument";
  let parameters = (ins StringRefParameter<>:$kind, StringRefParameter<>:$value);
  let assemblyFormat = "`<` $kind `,` $value `>`";
}

#endif // FHELIUM_DIALECT_EXEC_ATTRIBUTES

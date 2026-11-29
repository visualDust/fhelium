//===- ExecTypes.td - exec buffer and resource types -------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_EXEC_TYPES
#define FHELIUM_DIALECT_EXEC_TYPES

include "fhelium-compiler/Dialect/Exec/IR/ExecDialect.td"
include "mlir/IR/AttrTypeBase.td"

def Exec_BufferType : TypeDef<Exec_Dialect, "Buffer"> {
  let mnemonic = "buffer";
  let summary = "Storage buffer with a storage class and its known layout";
  let description = [{
    `sizes` and `strides` are element extents and element strides, or `none`
    when link time does not determine them. `dtype` and `device` are PyTorch
    names, or empty when unknown. Integer lists print as `[a, b]` and also
    parse with typed elements (`[a : i64, b : i64]`).
  }];
  let parameters = (ins
    StringRefParameter<>:$storage,
    OptionalParameter<"::mlir::DenseI64ArrayAttr">:$sizes,
    OptionalParameter<"::mlir::DenseI64ArrayAttr">:$strides,
    StringRefParameter<>:$dtype,
    StringRefParameter<>:$device
  );
  let hasCustomAssemblyFormat = 1;
}

def Exec_ResourceType : TypeDef<Exec_Dialect, "Resource"> {
  let mnemonic = "resource";
  let summary = "Live resource handle of one kind, bound when the schedule is linked";
  let parameters = (ins StringRefParameter<>:$kind);
  let assemblyFormat = "`<` $kind `>`";
}

def Exec_Buffer : Type<CPred<"::llvm::isa<::fhelium::exec::BufferType>($_self)">,
    "exec buffer", "::fhelium::exec::BufferType">;
def Exec_Resource : Type<CPred<"::llvm::isa<::fhelium::exec::ResourceType>($_self)">,
    "exec resource", "::fhelium::exec::ResourceType">;

#endif // FHELIUM_DIALECT_EXEC_TYPES

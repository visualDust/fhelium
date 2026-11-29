//===- MemoryOps.td - FHElium memory placement dialect -----*- tablegen -*-===//
//
// Value transfers between devices and host memory spaces inside a compiled
// function.
//
//===----------------------------------------------------------------------===//

#ifndef FHELIUM_DIALECT_MEMORY_OPS
#define FHELIUM_DIALECT_MEMORY_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Memory_Dialect : Dialect {
  let name = "fhelium_memory";
  let summary = "Value placement across devices and host memory spaces";
  let cppNamespace = "::fhelium::memory";
}

def Memory_TransferOp
    : Op<Memory_Dialect, "transfer", [Pure, AllTypesMatch<["value", "result"]>]> {
  let summary = "Copy a value's payload to `device` in `memory_space`";
  let description = [{
    The residues and value state are unchanged. `device` is a PyTorch device
    string. `memory_space` is `default`, `pageable_host` or `pinned_host`;
    the host spaces require a CPU `device`.
  }];
  let arguments = (ins AnyType:$value, StrAttr:$device,
                       DefaultValuedStrAttr<StrAttr, "default">:$memory_space);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$value `to` $device attr-dict `:` type($value)";
}

#endif // FHELIUM_DIALECT_MEMORY_OPS

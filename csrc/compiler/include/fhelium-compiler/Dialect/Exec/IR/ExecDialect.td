//===- ExecDialect.td - FHElium execution schedule dialect ---*- tablegen -*-===//
//
// An exec function is the linked form of a compiled function: every Tensor
// value is a buffer with a storage class and, where link time determines it,
// a static layout. Operations call dispatcher operators by schema, launch
// prepared device kernels, create views, allocate, copy and zero storage, run
// process-group collectives, call other exec functions and call Python
// implementations. Host control flow uses `scf` and `arith` on index and f64
// scalars. Kernels, launch signatures, Python callables, resources and
// link-time constant Tensors are referenced by index into an object table
// that the caller supplies with the module.
//
// Schedules are imperative: `exec.copy`, `exec.zero`, launches and operators
// whose schema marks an argument as written update buffer operands in place.
//
//===----------------------------------------------------------------------===//

#ifndef FHELIUM_DIALECT_EXEC_DIALECT
#define FHELIUM_DIALECT_EXEC_DIALECT

include "mlir/IR/OpBase.td"

def Exec_Dialect : Dialect {
  let name = "exec";
  let summary = "Execution schedules over typed storage buffers";
  let description = [{
    Buffer storage classes: `input` buffers are function arguments;
    `output` buffers are allocated by the schedule and returned; `arena`
    buffers are schedule-owned temporaries; `pinned` buffers are page-locked
    host storage; `material` buffers are bound tables, keys, plaintexts and
    link-time constants; `state` buffers are mutable external state such as
    random streams; `internal` buffers are allocated by a functional
    operator; `view` buffers alias the storage of their source.
  }];
  let cppNamespace = "::fhelium::exec";
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
  let extraClassDeclaration = [{
    void registerTypes();
    void registerAttributes();
  }];
}

#endif // FHELIUM_DIALECT_EXEC_DIALECT

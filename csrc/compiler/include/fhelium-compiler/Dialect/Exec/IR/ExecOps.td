//===- ExecOps.td - exec operations ------------------------*- tablegen -*-===//

#ifndef FHELIUM_DIALECT_EXEC_OPS
#define FHELIUM_DIALECT_EXEC_OPS

include "fhelium-compiler/Dialect/Exec/IR/ExecAttributes.td"
include "fhelium-compiler/Dialect/Exec/IR/ExecTypes.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"

class Exec_Op<string mnemonic, list<Trait> traits = []>
    : Op<Exec_Dialect, mnemonic, traits>;

def Exec_CallOperatorOp : Exec_Op<"call_op"> {
  let summary = "Call one dispatcher operator with positional arguments";
  let description = [{
    `schema` is the qualified operator and overload name, such as
    `fhelium_rns_ops::add_standard` or `aten::select.int`. `arguments` lists
    every schema argument in order: `#exec.ref` selects an operand, arrays
    hold list arguments (`none` entries for absent optional Tensors),
    `#exec.torch` holds dtype, device, layout and memory-format arguments,
    and other attributes are scalar constants. Results are the returned
    Tensors, a returned Tensor list unpacked into `outputs`, or none for
    operators that only write arguments.
  }];
  let arguments = (ins StrAttr:$schema, ArrayAttr:$arguments,
                       Variadic<AnyType>:$inputs);
  let results = (outs Variadic<AnyType>:$outputs);
}

def Exec_LaunchOp : Exec_Op<"launch"> {
  let summary = "Launch one prepared device kernel";
  let description = [{
    `kernel` and `signature` are object-table indices of the prepared kernel
    and of its warm signature (dtypes for Tensor arguments, values
    otherwise). `device` is the CUDA device index. `arguments` lists the
    kernel parameters in order as `#exec.ref` operands and scalar constants;
    `grid` is the static launch grid.
  }];
  let arguments = (ins I64Attr:$kernel, I64Attr:$signature, I64Attr:$device,
                       ArrayAttr:$grid, ArrayAttr:$arguments,
                       Variadic<AnyType>:$inputs);
}

def Exec_AllocOp : Exec_Op<"alloc"> {
  let summary = "Allocate one buffer with the static layout of its result type";
  let results = (outs Exec_Buffer:$result);
}

def Exec_ViewOp : Exec_Op<"view"> {
  let summary = "View the storage of `source` with static sizes, strides and an element offset relative to the source view";
  let arguments = (ins AnyType:$source, ArrayAttr:$sizes, ArrayAttr:$strides,
                       I64Attr:$offset);
  let results = (outs Exec_Buffer:$result);
}

def Exec_CopyOp : Exec_Op<"copy"> {
  let summary = "Copy `source` into the storage of `target`";
  let arguments = (ins AnyType:$target, AnyType:$source);
}

def Exec_ZeroOp : Exec_Op<"zero"> {
  let summary = "Set every element of `target` to zero";
  let arguments = (ins AnyType:$target);
}

def Exec_MaterialOp : Exec_Op<"material"> {
  let summary = "Read the material `symbol` bound when the schedule's Runner is built: a table, key or plaintext";
  let arguments = (ins StrAttr:$symbol);
  let results = (outs Exec_Buffer:$result);
}

def Exec_ConstantOp : Exec_Op<"constant"> {
  let summary = "Read the link-time constant Tensor at object-table index `object`";
  let arguments = (ins I64Attr:$object);
  let results = (outs Exec_Buffer:$result);
}

def Exec_StateOp : Exec_Op<"state"> {
  let summary = "Read the mutable Tensor `field` of the resource at object-table index `resource`";
  let arguments = (ins I64Attr:$resource, StrAttr:$kind, StrAttr:$field);
  let results = (outs Exec_Buffer:$result);
}

def Exec_ResourceOp : Exec_Op<"resource"> {
  let summary = "Read the live resource at object-table index `object`";
  let arguments = (ins I64Attr:$object);
  let results = (outs Exec_Resource:$result);
}

def Exec_CallScheduleOp : Exec_Op<"call", [CallOpInterface]> {
  let summary = "Call the exec function `callee` with buffer and host scalar operands";
  let description = [{
    With `destinations`, the trailing operands are storage for the callee
    results at those positions, which the callee writes instead of
    allocating; `outputs` are the remaining results. Without it the
    translation places every callee result that the callee alone allocates
    with a static CUDA layout in caller-allocated storage.
  }];
  let arguments = (ins FlatSymbolRefAttr:$callee,
                       OptionalAttr<DenseI64ArrayAttr>:$destinations,
                       Variadic<AnyType>:$inputs);
  let results = (outs Variadic<AnyType>:$outputs);
  let extraClassDeclaration = [{
    ::mlir::CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<::mlir::SymbolRefAttr>("callee");
    }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callee) {
      (*this)->setAttr("callee", ::llvm::cast<::mlir::SymbolRefAttr>(callee));
    }
    ::mlir::Operation::operand_range getArgOperands() { return getInputs(); }
    ::mlir::MutableOperandRange getArgOperandsMutable() {
      return getInputsMutable();
    }
    ::mlir::ArrayAttr getArgAttrsAttr() { return nullptr; }
    ::mlir::ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(::mlir::ArrayAttr) {}
    void setResAttrsAttr(::mlir::ArrayAttr) {}
    ::mlir::Attribute removeArgAttrsAttr() { return nullptr; }
    ::mlir::Attribute removeResAttrsAttr() { return nullptr; }
  }];
}

def Exec_PythonCallOp : Exec_Op<"python_call"> {
  let summary = "Call the Python implementation at object-table index `callee`";
  let description = [{
    The callable receives the operands and returns the result Tensors.
    Regions are schedules passed to it as callables over Tensor tuples; each
    ends with `exec.yield`.
  }];
  let arguments = (ins I64Attr:$callee, Variadic<AnyType>:$inputs);
  let results = (outs Variadic<AnyType>:$outputs);
  let regions = (region VariadicRegion<AnyRegion>:$bodies);
}

def Exec_GroupQueryOp : Exec_Op<"group_query"> {
  let summary = "Read this process's `rank` or the `size` of the process group `group`";
  let arguments = (ins StrAttr:$kind, Exec_Resource:$group);
  let results = (outs Index:$result);
}

def Exec_CollectiveOp : Exec_Op<"collective"> {
  let summary = "Run one collective of the process group `group` and wait for it on the current stream";
  let description = [{
    The first `input_count` buffer operands are read and the others written.
    `all_gather` writes the input of group rank r to index r of the leading
    dimension of its output; `broadcast` writes the input of group rank
    `options[0]` to its output on every rank.
  }];
  let arguments = (ins StrAttr:$kind, ArrayAttr:$options, I64Attr:$input_count,
                       Exec_Resource:$group, Variadic<AnyType>:$buffers);
}

def Exec_YieldOp : Exec_Op<"yield", [Terminator]> {
  let summary = "Return buffers from a Python-call body";
  let arguments = (ins Variadic<AnyType>:$values);
}

#endif // FHELIUM_DIALECT_EXEC_OPS

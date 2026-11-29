// FHElium exec dialect: execution schedules over typed storage buffers.
#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"

#include "fhelium-compiler/Dialect/Exec/IR/ExecDialect.h.inc"
#define GET_ATTRDEF_CLASSES
#include "fhelium-compiler/Dialect/Exec/IR/ExecAttrs.h.inc"
#define GET_TYPEDEF_CLASSES
#include "fhelium-compiler/Dialect/Exec/IR/ExecTypes.h.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/Exec/IR/ExecOps.h.inc"

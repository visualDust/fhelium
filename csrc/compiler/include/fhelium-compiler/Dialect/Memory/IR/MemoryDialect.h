// FHElium memory placement dialect: value transfers between devices and host
// memory spaces.
#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "fhelium-compiler/Dialect/Memory/IR/MemoryDialect.h.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/Memory/IR/MemoryOps.h.inc"

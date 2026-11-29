// FHElium collective dialect: process groups and rank-local collectives.
#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "fhelium-compiler/Dialect/Dist/IR/DistDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "fhelium-compiler/Dialect/Dist/IR/DistTypes.h.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/Dist/IR/DistOps.h.inc"

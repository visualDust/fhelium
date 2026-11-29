// FHElium RNS dialect: residue-level operations, numerical tables and fused
// regions.
#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "fhelium-compiler/Dialect/RNS/IR/RNSTypes.h.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/RNS/IR/RNSOps.h.inc"

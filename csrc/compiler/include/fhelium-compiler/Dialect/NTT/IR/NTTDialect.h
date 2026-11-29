// FHElium NTT dialect: negacyclic NTT transitions and slot automorphisms.
#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "fhelium-compiler/Dialect/NTT/IR/NTTDialect.h.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/NTT/IR/NTTOps.h.inc"

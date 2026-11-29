// FHElium CKKS dialect: modulus-chain attributes, value types, operations and
// the scale multiplier of depth transitions.
#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace fhelium::ckks {
// The Engine random stream that stochastic rounding draws from.
struct RandomStream : mlir::SideEffects::Resource::Base<RandomStream> {
  mlir::StringRef getName() const final { return "fhelium.random_stream"; }
  bool isAddressable() const override { return false; }
};
}  // namespace fhelium::ckks

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h.inc"
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSAttrs.h.inc"
#define GET_TYPEDEF_CLASSES
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSTypes.h.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSOps.h.inc"

namespace fhelium::ckks {
/// The multiplier $\mathrm{round}(\Delta_t D/(\Delta_s R))$, ties to even,
/// that scales a value of actual scale `sourceScale` at depth `source` so that
/// one rescale onto the basis of `target` gives `targetScale`; $D$ and $R$ are
/// the products of the Q primes the transition drops and adds. The signless
/// value carries one sign bit and is nonnegative.
llvm::APInt transitionMultiplier(ChainAttr chain,
                                 int64_t source,
                                 int64_t target,
                                 double sourceScale,
                                 double targetScale);
}  // namespace fhelium::ckks

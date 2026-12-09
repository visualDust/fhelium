// FHElium CKKS dialect: prime-pool and chain attributes, value types,
// operations and the scale multiplier of basis transitions.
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
/// The prime pool and default chain of the program that contains an
/// operation or value: the `fhelium_ckks.primes` and `fhelium_ckks.chain`
/// attributes of its nearest enclosing operation that carries them.
struct Parameters {
  PrimesAttr primes;
  ChainAttr chain;
  /// Pool primes outside every chain basis: the auxiliary rows of a QP
  /// value.
  llvm::SmallVector<int64_t> spare;

  explicit operator bool() const { return primes && chain; }
  int64_t ringDimension() const { return primes.getRingDimension(); }
  int64_t modulus(int64_t id) const { return primes.getModuli()[id]; }
  /// Rows of a value on the Q basis `ids` in `basis`.
  int64_t rows(llvm::ArrayRef<int64_t> ids, ModulusBasis basis) const {
    return static_cast<int64_t>(ids.size()) +
           (basis == ModulusBasis::QP ? static_cast<int64_t>(spare.size()) : 0);
  }
  /// Prime ids of a value on the Q basis `ids` in `basis`.
  llvm::SmallVector<int64_t> rowIds(llvm::ArrayRef<int64_t> ids,
                                    ModulusBasis basis) const;
};
Parameters parametersOf(mlir::Operation* op);
Parameters parametersOf(mlir::Value value);

/// Whether every prime of `target` belongs to `source`.
bool isSubbasis(llvm::ArrayRef<int64_t> source, llvm::ArrayRef<int64_t> target);

/// The multiplier $\mathrm{round}(\Delta_t D/(\Delta_s R))$, ties to even,
/// that scales a value of actual scale `sourceScale` on basis `source` so
/// that one rescale onto `target` gives `targetScale`; $D$ and $R$ are the
/// products of the primes the transition drops and adds. The signless value
/// carries one sign bit and is nonnegative.
llvm::APInt transitionMultiplier(const Parameters& parameters,
                                 llvm::ArrayRef<int64_t> source,
                                 llvm::ArrayRef<int64_t> target,
                                 double sourceScale,
                                 double targetScale);

/// The result type of rescaling `source` onto chain basis `target` of
/// `chain`: chain position `targetIndex`, actual scale divided by the
/// binary64 rescale divisor of the preceding chain transition.
CiphertextType rescaledType(CiphertextType source,
                            ChainAttr chain,
                            int64_t targetIndex);

/// The result type of mod-switching `source` onto chain basis `targetIndex`
/// of `chain`: the source scale for a subbasis, otherwise the chain's
/// default scale of the target.
CiphertextType switchedType(CiphertextType source,
                            ChainAttr chain,
                            int64_t targetIndex);
}  // namespace fhelium::ckks

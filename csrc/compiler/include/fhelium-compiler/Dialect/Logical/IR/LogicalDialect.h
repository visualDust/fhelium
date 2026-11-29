// FHElium logical dialect: managed slot-vector operations, their materialized
// states and the alignment of managed joins.
#pragma once

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"

#include <string>

#include "fhelium-compiler/Dialect/Logical/IR/LogicalDialect.h.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/Logical/IR/LogicalOps.h.inc"

namespace fhelium::logical {
/// `type` as a 2-component coefficient/standard ciphertext.
ckks::CiphertextType materialized(ckks::CiphertextType type);
/// A slot rotation step modulo $S = N/2$ in $[-S/2, S/2)$.
int64_t normalizeStep(int64_t step, int64_t ringDimension);
/// The random-stream effects of logical operation `op`: encoding a Tensor
/// operand or rounding a real scalar draws from the stream.
void randomEffects(mlir::Operation* op,
                   llvm::SmallVectorImpl<mlir::SideEffects::EffectInstance<
                       mlir::MemoryEffects::Effect>>& effects);

/// How a managed join aligns two materialized operands to one depth and
/// actual scale. `modSwitch` moves operand `adjusted` to `target`. `scale`
/// optionally moves the other operand to `target` (`switchOther`, equal
/// depths) and operand `adjusted` to `target - 1` (`preSwitch`), multiplies
/// it by the integer `multiplier`, rescales it to `target` and records
/// `scale`.
struct Alignment {
  enum class Kind { none, modSwitch, scale };
  Kind kind = Kind::none;
  unsigned adjusted = 0;
  int64_t target = 0;
  double scale = 0.0;
  bool switchOther = false;
  bool preSwitch = false;
  llvm::APInt multiplier;
};
/// The alignment of `lhs` and `rhs`; `error` describes a failure. With
/// `depthOnly` (ciphertext products) only the depths are aligned: the operand
/// with the lower depth is ModSwitched to the other's depth, and `scale` is
/// its scale after the switch.
mlir::FailureOr<Alignment> planAlignment(ckks::CiphertextType lhs,
                                         ckks::CiphertextType rhs,
                                         std::string& error,
                                         bool depthOnly = false);
}  // namespace fhelium::logical

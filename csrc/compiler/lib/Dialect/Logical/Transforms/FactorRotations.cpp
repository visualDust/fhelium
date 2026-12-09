// Rotation factoring: one rotation of a sum replaces the sum of rotations by
// one shift.

#include "fhelium-compiler/Dialect/Logical/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"
#include "fhelium-compiler/Dialect/Logical/IR/LogicalDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_FACTORROTATIONS
#include "fhelium-compiler/Dialect/Logical/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

struct FactorRotationsPass
    : public fhelium::impl::FactorRotationsBase<FactorRotationsPass> {
  using FactorRotationsBase::FactorRotationsBase;

  // roll(x, k) ± roll(y, k) → roll(x ± y, k).
  bool factorLogical(Operation* join) {
    auto lhs = join->getOperand(0).getDefiningOp<logical::RollOp>();
    auto rhs = join->getOperand(1).getDefiningOp<logical::RollOp>();
    if (!lhs || !rhs || lhs == rhs || !lhs->hasOneUse() || !rhs->hasOneUse())
      return false;
    auto type = ciphertextType(lhs.getSource());
    if (!type || !ciphertextType(rhs.getSource())) return false;
    int64_t ring = ringDimension;
    int64_t step = logical::normalizeStep(lhs.getShift(), ring);
    if (step != logical::normalizeStep(rhs.getShift(), ring)) return false;
    OpBuilder builder(join);
    Value sum = isa<logical::AddOp>(join)
                    ? builder
                          .create<logical::AddOp>(
                              join->getLoc(), lhs.getSource(), rhs.getSource())
                          .getResult()
                    : builder
                          .create<logical::SubtractOp>(
                              join->getLoc(), lhs.getSource(), rhs.getSource())
                          .getResult();
    Value rolled = builder.create<logical::RollOp>(
        builder.getFusedLoc({lhs.getLoc(), rhs.getLoc()}),
        sum,
        builder.getI64IntegerAttr(step));
    join->getResult(0).replaceAllUsesWith(rolled);
    join->erase();
    lhs->erase();
    rhs->erase();
    ++factored;
    return true;
  }

  // rotate(x, key, k) ± rotate(y, key, k) → rotate(x ± y, key, k).
  bool factorWritten(Operation* join) {
    auto lhs = join->getOperand(0).getDefiningOp<RotateOp>();
    auto rhs = join->getOperand(1).getDefiningOp<RotateOp>();
    if (!lhs || !rhs || lhs == rhs || !lhs->hasOneUse() || !rhs->hasOneUse() ||
        lhs.getKey() != rhs.getKey() || lhs.getStep() != rhs.getStep() ||
        lhs->getDiscardableAttrDictionary() !=
            rhs->getDiscardableAttrDictionary() ||
        lhs->getPropertiesAsAttribute() != rhs->getPropertiesAsAttribute() ||
        lhs.getSource().getType() != rhs.getSource().getType())
      return false;
    OpBuilder builder(join);
    Operation* sum = builder.clone(*join);
    sum->setOperands({lhs.getSource(), rhs.getSource()});
    reinferResultTypes(sum);
    Operation* rotated = builder.clone(*lhs);
    rotated->setLoc(builder.getFusedLoc({lhs.getLoc(), rhs.getLoc()}));
    rotated->setOperand(0, sum->getResult(0));
    reinferResultTypes(rotated);
    join->getResult(0).replaceAllUsesWith(rotated->getResult(0));
    join->erase();
    lhs->erase();
    rhs->erase();
    ++factored;
    return true;
  }

  int64_t ringDimension = 0;

  void runOnOperation() override {
    ringDimension = parametersOf(getOperation().getOperation()).ringDimension();
    Block& body = getOperation().getBody().front();
    bool changed = true;
    while (changed) {
      changed = false;
      for (Operation& op : llvm::make_early_inc_range(body)) {
        if (isa<logical::AddOp, logical::SubtractOp>(op))
          changed |= factorLogical(&op);
        else if (explicitOps && isa<AddOp, SubtractOp>(op))
          changed |= factorWritten(&op);
        else if (auto rotate = dyn_cast<RotateOp>(op); rotate && explicitOps) {
          if (logical::normalizeStep(rotate.getStep(), ringDimension) == 0 &&
              rotate.getSource().getType() == rotate.getType()) {
            rotate.getResult().replaceAllUsesWith(rotate.getSource());
            rotate->erase();
            ++factored;
            changed = true;
          }
        }
      }
    }
  }
};

}  // namespace

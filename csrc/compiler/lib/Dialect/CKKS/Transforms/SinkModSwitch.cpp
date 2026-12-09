// Sinking of row-selection mod_switch through single-use residue-preserving
// operations.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_SINKMODSWITCH
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

struct SinkModSwitchPass
    : public fhelium::impl::SinkModSwitchBase<SinkModSwitchPass> {
  void runOnOperation() override {
    SmallVector<ModSwitchOp> worklist;
    getOperation().walk([&](ModSwitchOp op) { worklist.push_back(op); });
    while (!worklist.empty()) {
      ModSwitchOp op = worklist.pop_back_val();
      auto type = ciphertextType(op.getSource());
      ArrayRef<int64_t> target = op.getType().getPrimeIds();
      if (type.getPrimeIds().empty() || !isSubbasis(type.getPrimeIds(), target))
        continue;
      Operation* producer = op.getSource().getDefiningOp();
      if (!producer || !producer->hasOneUse() ||
          !isa<AddOp, SubtractOp, NegateOp, MultiplyIntegerScalarOp>(producer))
        continue;
      OpBuilder builder(producer);
      SmallVector<Value> selected;
      for (Value operand : producer->getOperands()) {
        auto from = ciphertextType(operand);
        auto selection = builder.create<ModSwitchOp>(
            op.getLoc(), from.withBasis(target, from.getScale()), operand);
        selected.push_back(selection);
        worklist.push_back(selection);
        ++sunk;
      }
      Operation* moved = builder.clone(*producer);
      moved->setOperands(selected);
      reinferResultTypes(moved);
      op.getResult().replaceAllUsesWith(moved->getResult(0));
      op->erase();
      producer->erase();
    }
  }
};

}  // namespace

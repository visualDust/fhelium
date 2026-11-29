// CKKS depth assignment.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_ASSIGNCKKSDEPTHS
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

struct AssignCkksDepthsPass
    : public fhelium::impl::AssignCkksDepthsBase<AssignCkksDepthsPass> {
  using AssignCkksDepthsBase::AssignCkksDepthsBase;

  // Place an unplaced encode feeding `plaintext` at `depth` and refresh the
  // types of the conversions between them. Scale assignment gives the
  // encode its scale.
  void place(Value plaintext, int64_t depth) {
    SmallVector<Operation*> path;
    Operation* op = plaintext.getDefiningOp();
    while (op && !isa<EncodeOp>(op)) {
      path.push_back(op);
      op = op->getNumOperands() ? op->getOperand(0).getDefiningOp() : nullptr;
    }
    auto encode = dyn_cast_or_null<EncodeOp>(op);
    if (!encode || encode.getDepthAttr().getInt() >= 0) return;
    OpBuilder builder(encode);
    encode.setDepthAttr(builder.getI64IntegerAttr(depth));
    reinferResultTypes(encode);
    for (Operation* conversion : llvm::reverse(path))
      reinferResultTypes(conversion);
    ++placed;
  }

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    Block& body = function.getBody().front();
    for (BlockArgument argument : body.getArguments()) {
      auto type = dyn_cast<CiphertextType>(argument.getType());
      if (!type || type.getDepth() >= 0 || entryDepth < 0) continue;
      argument.setType(type.withDepth(entryDepth, type.getScale()));
    }
    OpBuilder builder(&getContext());
    uint64_t inserted = 0;
    for (Operation& op : llvm::make_early_inc_range(body)) {
      if (isa<AddOp, SubtractOp, MultiplyOp>(op)) {
        auto lhs = cast<CiphertextType>(op.getOperand(0).getType());
        auto rhs = cast<CiphertextType>(op.getOperand(1).getType());
        if (lhs.getDepth() >= 0 && rhs.getDepth() >= 0 &&
            lhs.getDepth() != rhs.getDepth()) {
          unsigned lower = lhs.getDepth() < rhs.getDepth() ? 0 : 1;
          int64_t target = std::max(lhs.getDepth(), rhs.getDepth());
          builder.setInsertionPoint(&op);
          Value aligned =
              builder.create<ModSwitchOp>(op.getLoc(),
                                          op.getOperand(lower),
                                          builder.getI64IntegerAttr(target));
          op.setOperand(lower, aligned);
          ++inserted;
        }
      } else if (isa<MultiplyPlaintextOp, AddPlaintextOp>(op)) {
        auto source = cast<CiphertextType>(op.getOperand(0).getType());
        auto plain = dyn_cast<PlaintextType>(op.getOperand(1).getType());
        if (plain && source.getDepth() >= 0 && plain.getDepth() < 0)
          place(op.getOperand(1), source.getDepth());
      }
      if (reinferResultTypes(&op)) ++retyped;
    }
    updateSignature(function);
    switched += inserted;
  }
};

}  // namespace

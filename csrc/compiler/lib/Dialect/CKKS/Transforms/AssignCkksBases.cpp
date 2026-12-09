// CKKS prime-basis assignment.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_ASSIGNCKKSBASES
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

struct AssignCkksBasesPass
    : public fhelium::impl::AssignCkksBasesBase<AssignCkksBasesPass> {
  using AssignCkksBasesBase::AssignCkksBasesBase;

  // Place an unplaced encode feeding `plaintext` on `basis` and refresh the
  // types of the conversions between them. Scale assignment gives the
  // encode its scale.
  void place(Value plaintext, ArrayRef<int64_t> basis) {
    SmallVector<Operation*> path;
    Operation* op = plaintext.getDefiningOp();
    while (op && !isa<EncodeOp>(op)) {
      path.push_back(op);
      op = op->getNumOperands() ? op->getOperand(0).getDefiningOp() : nullptr;
    }
    auto encode = dyn_cast_or_null<EncodeOp>(op);
    if (!encode || !encode.getPrimeIds().empty()) return;
    OpBuilder builder(encode);
    encode.setPrimeIdsAttr(builder.getDenseI64ArrayAttr(basis));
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
      if (!type || !type.getPrimeIds().empty() || entryBasis.empty()) continue;
      SmallVector<int64_t> basis(entryBasis.begin(), entryBasis.end());
      argument.setType(type.withBasis(basis, type.getScale()));
    }
    Parameters parameters = parametersOf(function.getOperation());
    OpBuilder builder(&getContext());
    uint64_t inserted = 0;
    for (Operation& op : llvm::make_early_inc_range(body)) {
      if (isa<AddOp, SubtractOp, MultiplyOp>(op)) {
        auto lhs = cast<CiphertextType>(op.getOperand(0).getType());
        auto rhs = cast<CiphertextType>(op.getOperand(1).getType());
        std::optional<int64_t> left = parameters.chain.level(lhs.getPrimeIds());
        std::optional<int64_t> right =
            parameters.chain.level(rhs.getPrimeIds());
        if (left && right && *left != *right) {
          unsigned earlier = *left > *right ? 0 : 1;
          int64_t target = std::min(*left, *right);
          builder.setInsertionPoint(&op);
          Value aligned = builder.create<ModSwitchOp>(
              op.getLoc(),
              switchedType(earlier ? rhs : lhs, parameters.chain, target),
              op.getOperand(earlier));
          op.setOperand(earlier, aligned);
          ++inserted;
        }
      } else if (isa<MultiplyPlaintextOp, AddPlaintextOp>(op)) {
        auto source = cast<CiphertextType>(op.getOperand(0).getType());
        auto plain = dyn_cast<PlaintextType>(op.getOperand(1).getType());
        if (plain && !source.getPrimeIds().empty() &&
            plain.getPrimeIds().empty())
          place(op.getOperand(1), source.getPrimeIds());
      }
      if (reinferResultTypes(&op)) ++retyped;
      if (!isa<RescaleOp, RelinearizeOp, RotationSumOp>(op)) continue;
      auto source = cast<CiphertextType>(op.getOperand(0).getType());
      auto result = cast<CiphertextType>(op.getResult(0).getType());
      bool rescales = true;
      if (auto relinearize = dyn_cast<RelinearizeOp>(op))
        rescales = relinearize.getRescale();
      if (auto sum = dyn_cast<RotationSumOp>(op)) rescales = sum.getRescale();
      if (!rescales || source.getPrimeIds().empty() ||
          result.getPrimeIds() != source.getPrimeIds())
        continue;
      op.emitOpError() << "rescales a value whose basis has no next chain "
                          "basis; bootstrap before this operation or enter "
                          "on an earlier basis";
      return signalPassFailure();
    }
    updateSignature(function);
    switched += inserted;
  }
};

}  // namespace

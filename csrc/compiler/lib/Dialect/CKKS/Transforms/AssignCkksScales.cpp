// CKKS actual-scale assignment.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_ASSIGNCKKSSCALES
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

static double scaleOf(Type type) {
  if (auto value = dyn_cast<CiphertextType>(type)) return value.getScaleValue();
  if (auto value = dyn_cast<PlaintextType>(type)) return value.getScaleValue();
  if (auto value = dyn_cast<CompressedPlaintextType>(type))
    return value.getScaleValue();
  return 0.0;
}

namespace {

struct AssignCkksScalesPass
    : public fhelium::impl::AssignCkksScalesBase<AssignCkksScalesPass> {
  using AssignCkksScalesBase::AssignCkksScalesBase;

  // Give the unscaled encode that produces `plaintext` the actual scale
  // `scale` and refresh the conversions between them.
  void place(Value plaintext, double scale) {
    SmallVector<Operation*> path;
    Operation* op = plaintext.getDefiningOp();
    while (op && !isa<EncodeOp, PrepareCompressedOp>(op) &&
           op->getNumOperands() == 1) {
      path.push_back(op);
      op = op->getOperand(0).getDefiningOp();
    }
    if (!op || !isa<EncodeOp, PrepareCompressedOp>(op) ||
        scaleOf(op->getResult(0).getType()) != 0.0)
      return;
    op->setAttr("scale",
                FloatAttr::get(Float64Type::get(&getContext()), scale));
    reinferResultTypes(op);
    for (Operation* conversion : llvm::reverse(path))
      reinferResultTypes(conversion);
    ++assigned;
  }

  // The chain default at the depth of a placed, unscaled encode.
  void placeDefault(Operation* op) {
    int64_t depth = op->getAttrOfType<IntegerAttr>("depth").getInt();
    if (depth < 0 || op->getAttrOfType<FloatAttr>("scale").getValueAsDouble())
      return;
    auto chain = op->getAttrOfType<ChainAttr>("chain");
    op->setAttr("scale",
                FloatAttr::get(Float64Type::get(&getContext()),
                               chain.getScales()[depth]));
    reinferResultTypes(op);
    ++assigned;
  }

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    Block& body = function.getBody().front();
    for (BlockArgument argument : body.getArguments()) {
      auto type = dyn_cast<CiphertextType>(argument.getType());
      if (!type || type.getDepth() < 0 || type.getScaleValue() != 0.0) continue;
      double scale = entryScale > 0.0
                         ? double(entryScale)
                         : type.getChain().getScales()[type.getDepth()];
      argument.setType(type.withScale(
          FloatAttr::get(Float64Type::get(&getContext()), scale)));
      ++assigned;
    }
    for (Operation& op : body) {
      if (auto add = dyn_cast<AddPlaintextOp>(op)) {
        double scale = scaleOf(add.getCiphertext().getType());
        if (scale != 0.0) place(add.getPlaintext(), scale);
      }
      if (isa<EncodeOp, PrepareCompressedOp>(op)) {
        // Encodes consumed only by additions wait for the ciphertext's scale.
        bool added =
            llvm::any_of(op.getResult(0).getUsers(), [](Operation* user) {
              while (user && user->getNumResults() == 1 &&
                     isa<ToRnsOp, ToMontgomeryOp, ToNttOp, FromNttOp>(user)) {
                if (!user->getResult(0).hasOneUse()) break;
                user = *user->getResult(0).getUsers().begin();
              }
              return isa<AddPlaintextOp>(user);
            });
        if (!added) placeDefault(&op);
      }
      if (reinferResultTypes(&op)) ++retyped;
      if (failed(check(op))) return signalPassFailure();
    }
    // Encodes whose addition never received an assigned ciphertext scale.
    for (Operation& op : body)
      if (isa<EncodeOp, PrepareCompressedOp>(op)) placeDefault(&op);
    auto terminator = cast<func::ReturnOp>(body.getTerminator());
    function.setType(FunctionType::get(
        &getContext(), body.getArgumentTypes(), terminator.getOperandTypes()));
  }

  LogicalResult check(Operation& op) {
    if (!isa<AddOp, SubtractOp, AddPlaintextOp>(op)) return success();
    double lhs = scaleOf(op.getOperand(0).getType());
    double rhs = scaleOf(op.getOperand(1).getType());
    if (lhs == 0.0 || rhs == 0.0 || lhs == rhs) return success();
    return op.emitOpError("joins actual scales ") << lhs << " and " << rhs;
  }
};

}  // namespace

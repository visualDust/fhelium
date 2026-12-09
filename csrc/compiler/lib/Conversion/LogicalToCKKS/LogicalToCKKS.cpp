// Lowering of placed logical operations to CKKS operations.

#include "fhelium-compiler/Conversion/LogicalToCKKS/LogicalToCKKS.h"

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"
#include "fhelium-compiler/Dialect/Logical/IR/LogicalDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_LOWERLOGICALTOCKKS
#include "fhelium-compiler/Conversion/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

struct LowerLogicalToCkksPass
    : public fhelium::impl::LowerLogicalToCkksBase<LowerLogicalToCkksPass> {
  // The RNS Montgomery coefficient plaintext of `message` on `type`'s basis
  // at its actual scale, for addition.
  static Value addend(OpBuilder& builder,
                      Location loc,
                      Value message,
                      CiphertextType type) {
    Value plain = builder.create<EncodeOp>(
        loc,
        message,
        builder.getDenseI64ArrayAttr(type.getPrimeIds()),
        builder.getF64FloatAttr(type.getScaleValue()));
    plain = builder.create<ToRnsOp>(loc, plain);
    return builder.create<ToMontgomeryOp>(loc, plain);
  }

  static Value rotate(OpBuilder& builder,
                      Location loc,
                      Materials& materials,
                      Value source,
                      int64_t step) {
    return builder.create<RotateOp>(loc,
                                    source,
                                    materials.rotation(step),
                                    builder.getI64IntegerAttr(step),
                                    builder.getStringAttr("coefficient"));
  }

  static Value lower(Operation* op,
                     OpBuilder& builder,
                     Materials& materials,
                     const Parameters& parameters) {
    Location loc = op->getLoc();
    // The chain's default scale of the basis of `type`.
    auto defaultScale = [&](CiphertextType type) {
      return builder.getF64FloatAttr(
          parameters.chain
              .getScales()[*parameters.chain.level(type.getPrimeIds())]);
    };
    auto cipherOperand = [&]() {
      return ciphertextType(op->getOperand(0)) ? op->getOperand(0)
                                               : op->getOperand(1);
    };
    if (isa<logical::AddOp, logical::SubtractOp>(op)) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      bool subtract = isa<logical::SubtractOp>(op);
      if (ciphertextType(lhs) && ciphertextType(rhs)) {
        if (subtract) return builder.create<SubtractOp>(loc, lhs, rhs);
        return builder.create<AddOp>(loc, lhs, rhs);
      }
      Value ct = cipherOperand();
      Value message = ct == lhs ? rhs : lhs;
      Value plain = addend(builder, loc, message, ciphertextType(ct));
      if (!subtract) return builder.create<AddPlaintextOp>(loc, ct, plain);
      // x - t = -(-x + t); t - x = -x + t.
      Value sum = builder.create<AddPlaintextOp>(
          loc, builder.create<NegateOp>(loc, ct), plain);
      return ct == lhs ? builder.create<NegateOp>(loc, sum).getResult() : sum;
    }
    if (auto multiply = dyn_cast<logical::MultiplyOp>(op)) {
      Value lhs = multiply.getLhs(), rhs = multiply.getRhs();
      if (ciphertextType(lhs) && ciphertextType(rhs)) {
        Value left = builder.create<ToNttOp>(loc, lhs);
        Value right =
            rhs == lhs ? left : builder.create<ToNttOp>(loc, rhs).getResult();
        return builder.create<MultiplyOp>(loc, left, right);
      }
      Value ct = cipherOperand();
      Value message = ct == lhs ? rhs : lhs;
      CiphertextType type = ciphertextType(ct);
      Value plain = builder.create<EncodeOp>(
          loc,
          message,
          builder.getDenseI64ArrayAttr(type.getPrimeIds()),
          defaultScale(type));
      plain = builder.create<ToRnsOp>(loc, plain);
      plain = builder.create<ToMontgomeryOp>(loc, plain);
      plain = builder.create<ToNttOp>(loc, plain);
      Value product = builder.create<MultiplyPlaintextOp>(
          loc, builder.create<ToNttOp>(loc, ct), plain);
      return builder.create<FromNttOp>(loc, product);
    }
    if (auto scalar = dyn_cast<logical::MultiplyScalarOp>(op)) {
      if (auto integer = dyn_cast<IntegerAttr>(scalar.getScalarAttr()))
        return builder.create<MultiplyIntegerScalarOp>(
            loc, scalar.getSource(), integer);
      CiphertextType type = ciphertextType(scalar.getSource());
      return builder.create<MultiplyScalarOp>(
          loc,
          scalar.getSource(),
          cast<FloatAttr>(scalar.getScalarAttr()),
          defaultScale(type));
    }
    if (auto negate = dyn_cast<logical::NegateOp>(op))
      return builder.create<NegateOp>(loc, negate.getSource());
    if (auto scalar = dyn_cast<logical::AddScalarOp>(op))
      return builder.create<AddScalarOp>(
          loc,
          scalar.getSource(),
          scalar.getScalarAttr(),
          builder.getF64FloatAttr(
              ciphertextType(scalar.getSource()).getScaleValue()));
    if (auto roll = dyn_cast<logical::RollOp>(op)) {
      int64_t step =
          logical::normalizeStep(roll.getShift(), parameters.ringDimension());
      if (step == 0) return roll.getSource();
      return rotate(builder, loc, materials, roll.getSource(), step);
    }
    auto sum = cast<logical::SumOp>(op);
    Value total = sum.getSource();
    int64_t ring = parameters.ringDimension();
    for (int64_t step = 1; step < ring / 2; step *= 2)
      total = builder.create<AddOp>(loc,
                                    total,
                                    rotate(builder,
                                           loc,
                                           materials,
                                           total,
                                           logical::normalizeStep(step, ring)));
    return total;
  }

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    Materials materials(function);
    Parameters parameters = parametersOf(function.getOperation());
    OpBuilder builder(&getContext());
    Block& body = function.getBody().front();
    for (Operation& op : llvm::make_early_inc_range(body)) {
      if (!isa<logical::LogicalDialect>(op.getDialect())) continue;
      builder.setInsertionPoint(&op);
      Value lowered = lower(&op, builder, materials, parameters);
      if (lowered.getType() != op.getResult(0).getType()) {
        op.emitOpError("lowers to ")
            << lowered.getType() << " but its placed state is "
            << op.getResult(0).getType();
        return signalPassFailure();
      }
      op.getResult(0).replaceAllUsesWith(lowered);
      op.erase();
    }
    updateSignature(function);
  }
};

}  // namespace

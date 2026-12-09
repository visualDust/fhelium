// Placement of relinearization, rescaling and join alignment for managed
// values.

#include "fhelium-compiler/Dialect/Logical/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"
#include "fhelium-compiler/Dialect/Logical/IR/LogicalDialect.h"

#include "llvm/ADT/DenseMap.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_PLACECKKSMANAGEMENT
#include "fhelium-compiler/Dialect/Logical/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

// The current form of a value seen by managed operations: its present SSA
// value, whether a rescale is pending, and the materialized type that other
// operations expect.
struct Managed {
  Value current;
  bool pending = false;
  CiphertextType materialized;
  // Not produced by a managed operation: used without in-place updates and
  // brought to the coefficient-domain CT2 form before managed arithmetic.
  bool written = false;
};

struct PlaceCkksManagementPass
    : public fhelium::impl::PlaceCkksManagementBase<PlaceCkksManagementPass> {
  using PlaceCkksManagementBase::PlaceCkksManagementBase;

  llvm::DenseMap<Value, Managed> values;
  std::optional<Materials> materials;
  OpBuilder* builder = nullptr;
  LocationAttr location;
  Parameters parameters;

  // The managed form of `value`; values that no managed operation produced
  // are used without in-place updates.
  Managed& form(Value value, Managed& scratch) {
    auto found = values.find(value);
    if (found != values.end()) return found->second;
    scratch = Managed{value, false, ciphertextType(value), true};
    return scratch;
  }

  Value relinearize(Value source, bool rescale) {
    auto op =
        builder->create<RelinearizeOp>(location,
                                       source.getType(),
                                       source,
                                       materials->relinearization(),
                                       builder->getStringAttr("coefficient"));
    if (rescale) {
      op.setRescale(true);
      ++rescaled;
    } else {
      ++relinearized;
    }
    reinferResultTypes(op);
    return op.getResult();
  }

  // Rescale `source` onto the next chain basis.
  Value nextBasis(Value source) {
    auto op = builder->create<RescaleOp>(location, source.getType(), source);
    reinferResultTypes(op);
    return op.getResult();
  }

  Value rescale(Value source) {
    ++rescaled;
    return nextBasis(source);
  }

  // Apply a pending relinearization; a pending rescale stays.
  void relin(Managed& value) {
    if (ciphertextType(value.current).getComponents() == 3)
      value.current = relinearize(value.current, false);
  }

  // Apply everything pending, giving a 2-component value.
  void full(Managed& value) {
    if (ciphertextType(value.current).getComponents() == 3)
      value.current = relinearize(value.current, value.pending);
    else if (value.pending)
      value.current = rescale(value.current);
    value.pending = false;
  }

  // Bring `value` to the type its other users expect.
  void materialize(Managed& value) {
    if (ciphertextType(value.current).getComponents() == 3 &&
        value.materialized.getComponents() == 2)
      value.current = relinearize(value.current, value.pending);
    else if (value.pending)
      value.current = rescale(value.current);
    value.pending = false;
  }

  // Apply everything pending and return the coefficient-domain CT2 form;
  // the NTT-to-coefficient conversion is not recorded in place.
  Value ready(Managed& value) {
    full(value);
    if (ciphertextType(value.current).getDomain() == Domain::ntt)
      return builder->create<FromNttOp>(location, value.current);
    return value.current;
  }

  // Align two 2-component values to one basis and actual scale, or to one
  // basis only for a ciphertext product.
  LogicalResult align(Operation* op, Value& lhs, Value& rhs, bool product) {
    std::string error;
    FailureOr<logical::Alignment> plan = logical::planAlignment(
        parameters, ciphertextType(lhs), ciphertextType(rhs), error, product);
    if (failed(plan)) return op->emitOpError(error);
    if (plan->kind == logical::Alignment::Kind::none) return success();
    ++aligned;
    Value& moved = plan->adjusted ? rhs : lhs;
    Value& other = plan->adjusted ? lhs : rhs;
    auto modSwitch = [&](Value value, int64_t target) -> Value {
      return builder->create<ModSwitchOp>(
          location,
          switchedType(ciphertextType(value), parameters.chain, target),
          value);
    };
    if (plan->kind == logical::Alignment::Kind::modSwitch) {
      moved = modSwitch(moved, plan->target);
      return success();
    }
    if (plan->switchOther) other = modSwitch(other, plan->target);
    if (plan->preSwitch) moved = modSwitch(moved, plan->target + 1);
    moved = builder->create<MultiplyIntegerScalarOp>(
        location,
        moved,
        builder->getIntegerAttr(
            builder->getIntegerType(plan->multiplier.getBitWidth()),
            plan->multiplier));
    moved = nextBasis(moved);
    if (ciphertextType(moved).getScaleValue() != plan->scale)
      moved = builder->create<ReinterpretScaleOp>(
          location, moved, builder->getF64FloatAttr(plan->scale));
    return success();
  }

  static bool sameState(const Managed& a, const Managed& b) {
    return a.pending == b.pending && a.current.getType() == b.current.getType();
  }

  // The chain's default scale of the basis of `type`.
  double defaultScale(CiphertextType type) const {
    return parameters.chain
        .getScales()[*parameters.chain.level(type.getPrimeIds())];
  }

  // The state of `op`'s result after its operands were placed.
  CiphertextType pendingType(Operation* op) {
    auto lhs = ciphertextType(op->getOperand(0));
    if (op->getNumOperands() == 2 && !lhs)
      lhs = ciphertextType(op->getOperand(1));
    if (auto multiply = dyn_cast<logical::MultiplyOp>(op)) {
      auto left = ciphertextType(multiply.getLhs()),
           right = ciphertextType(multiply.getRhs());
      if (left && right)
        return CiphertextType::get(
            left.getPrimeIds(),
            builder->getF64FloatAttr(left.getScaleValue() *
                                     right.getScaleValue()),
            Domain::ntt,
            Residues::montgomery,
            3,
            left.getModulusBasis(),
            left.getBatchShape());
      return lhs.withScale(
          builder->getF64FloatAttr(lhs.getScaleValue() * defaultScale(lhs)));
    }
    if (auto scalar = dyn_cast<logical::MultiplyScalarOp>(op);
        scalar && isa<FloatAttr>(scalar.getScalarAttr()))
      return lhs.withScale(
          builder->getF64FloatAttr(lhs.getScaleValue() * defaultScale(lhs)));
    return lhs;
  }

  // Place the operands of the managed operation `op`; returns whether its
  // result has a pending rescale.
  FailureOr<bool> placeLogical(Operation* op) {
    Managed scratch[2];
    auto operand = [&](unsigned index) -> Managed& {
      return form(op->getOperand(index), scratch[index]);
    };
    bool binary =
        isa<logical::AddOp, logical::SubtractOp, logical::MultiplyOp>(op);
    if (binary && ciphertextType(op->getOperand(0)) &&
        ciphertextType(op->getOperand(1))) {
      Managed &a = operand(0), &b = operand(1);
      bool product = isa<logical::MultiplyOp>(op);
      bool pending = product;
      Value lhs, rhs;
      if (!product && sameState(a, b)) {
        lhs = a.current;
        rhs = b.current;
        pending = a.pending;
      } else {
        lhs = ready(a);
        rhs = op->getOperand(1) == op->getOperand(0) ? lhs : ready(b);
        if (failed(align(op, lhs, rhs, product))) return failure();
      }
      op->setOperand(0, lhs);
      op->setOperand(1, rhs);
      return pending;
    }
    unsigned index = ciphertextType(op->getOperand(0)) ? 0 : 1;
    Managed& source = operand(index);
    bool pending = false;
    Value value;
    auto roll = dyn_cast<logical::RollOp>(op);
    if (roll && logical::normalizeStep(roll.getShift(),
                                       parameters.ringDimension()) == 0) {
      value = source.current;
      pending = source.pending;
    } else if (isa<logical::RollOp, logical::SumOp>(op)) {
      if (source.written)
        source.current = ready(source);
      else
        relin(source);
      value = source.current;
      pending = source.pending;
    } else if (isa<logical::NegateOp>(op)) {
      value = source.current;
      pending = source.pending;
    } else if (auto scalar = dyn_cast<logical::MultiplyScalarOp>(op);
               scalar && isa<IntegerAttr>(scalar.getScalarAttr())) {
      value = source.current;
      pending = source.pending;
    } else {
      // Tensor and scalar arithmetic encode at the operand's actual scale or
      // the default scale of its basis, after everything pending.
      value = ready(source);
      pending = isa<logical::MultiplyOp, logical::MultiplyScalarOp>(op);
    }
    op->setOperand(index, value);
    return pending;
  }

  // Written operations that `explicit` lets placement defer or follow.
  FailureOr<bool> placeWritten(Operation* op) {
    Managed scratch[2];
    auto operand = [&](unsigned index) -> Managed& {
      return form(op->getOperand(index), scratch[index]);
    };
    if (auto relin = dyn_cast<RelinearizeOp>(op)) {
      Managed source = operand(0);
      if (source.pending && relin.getRescale()) full(source);
      values[relin.getResult()] = Managed{source.current,
                                          source.pending || relin.getRescale(),
                                          relin.getType()};
      return true;
    }
    if (auto rescaling = dyn_cast<RescaleOp>(op)) {
      Managed source = operand(0);
      if (source.pending) full(source);
      values[rescaling.getResult()] =
          Managed{source.current, true, rescaling.getType()};
      return true;
    }
    bool pending = false;
    if (isa<AddOp, SubtractOp>(op)) {
      Managed &a = operand(0), &b = operand(1);
      if (!sameState(a, b)) {
        materialize(a);
        if (op->getOperand(1) != op->getOperand(0)) materialize(b);
      }
      pending = a.pending;
      Value lhs = a.current;
      Value rhs = op->getOperand(1) == op->getOperand(0) ? lhs : b.current;
      op->setOperand(0, lhs);
      op->setOperand(1, rhs);
    } else {
      Managed& source = operand(0);
      if (isa<RotateOp>(op)) relin(source);
      pending = source.pending;
      op->setOperand(0, source.current);
    }
    CiphertextType written = ciphertextType(op->getResult(0));
    reinferResultTypes(op);
    values[op->getResult(0)] = Managed{op->getResult(0), pending, written};
    return false;
  }

  static bool deferrable(Operation* op) {
    if (auto relin = dyn_cast<RelinearizeOp>(op))
      return defaultKeySwitch(op) && relin.getRescaleRounding() == "nearest";
    if (auto rescaling = dyn_cast<RescaleOp>(op))
      return rescaling.getRounding() == "nearest";
    return isa<AddOp, SubtractOp, NegateOp, MultiplyIntegerScalarOp, RotateOp>(
        op);
  }

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    Block& body = function.getBody().front();
    values.clear();
    parameters = parametersOf(function.getOperation());
    materials.emplace(function);
    OpBuilder local(&getContext());
    builder = &local;
    SmallVector<Operation*> deferred;
    for (Operation& op : llvm::make_early_inc_range(body)) {
      local.setInsertionPoint(&op);
      location = op.getLoc();
      if (isa<logical::LogicalDialect>(op.getDialect())) {
        auto written = cast<CiphertextType>(op.getResult(0).getType());
        FailureOr<bool> pending = placeLogical(&op);
        if (failed(pending)) return signalPassFailure();
        // The pending state keeps the inferred broadcast batch shape.
        op.getResult(0).setType(
            withBatch(pendingType(&op), written.getBatchShape()));
        // Results without a pending rescale are ordinary values.
        if (*pending || explicitOps)
          values[op.getResult(0)] = Managed{op.getResult(0), *pending, written};
        continue;
      }
      if (explicitOps && deferrable(&op)) {
        FailureOr<bool> removed = placeWritten(&op);
        if (failed(removed)) return signalPassFailure();
        if (*removed) deferred.push_back(&op);
        continue;
      }
      bool changed = false;
      for (OpOperand& use : op.getOpOperands()) {
        auto found = values.find(use.get());
        if (found == values.end()) continue;
        materialize(found->second);
        use.set(found->second.current);
        changed = true;
      }
      if (changed) reinferResultTypes(&op);
      if (explicitOps)
        for (Value result : op.getResults())
          if (auto type = ciphertextType(result))
            values[result] = Managed{result, false, type};
    }
    for (Operation* op : llvm::reverse(deferred))
      if (op->use_empty()) op->erase();
    updateSignature(function);
  }
};

}  // namespace

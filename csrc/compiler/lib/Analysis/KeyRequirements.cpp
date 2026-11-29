// Evaluation keys required by the operations of a program.

#include "fhelium-compiler/Analysis/KeyRequirements.h"

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"
#include "fhelium-compiler/Dialect/Logical/IR/LogicalDialect.h"

#include <set>

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

KeyRequirements fhelium::requiredKeys(Operation* root) {
  KeyRequirements found;
  std::set<int64_t> steps;
  std::set<std::string> roles;
  auto rotations = [&](Value source, ArrayRef<int64_t> values) {
    int64_t ring = ciphertextType(source).getChain().getRingDimension();
    for (int64_t step : values)
      if (int64_t normal = logical::normalizeStep(step, ring))
        steps.insert(normal);
  };
  root->walk([&](Operation* op) {
    if (auto multiply = dyn_cast<logical::MultiplyOp>(op)) {
      if (ciphertextType(multiply.getLhs()) &&
          ciphertextType(multiply.getRhs()))
        found.relinearization = true;
    } else if (auto roll = dyn_cast<logical::RollOp>(op)) {
      rotations(roll.getSource(), {int64_t(roll.getShift())});
    } else if (auto sum = dyn_cast<logical::SumOp>(op)) {
      int64_t ring =
          ciphertextType(sum.getSource()).getChain().getRingDimension();
      for (int64_t step = 1; step < ring / 2; step *= 2)
        rotations(sum.getSource(), {step});
    } else if (auto rotate = dyn_cast<RotateOp>(op)) {
      rotations(rotate.getSource(), {int64_t(rotate.getStep())});
    } else if (auto many = dyn_cast<RotateManyOp>(op)) {
      rotations(many.getSource(), many.getSteps());
    } else if (auto summed = dyn_cast<RotationSumOp>(op)) {
      rotations(summed.getSources().front(), summed.getSteps());
    }
    for (Value operand : op->getOperands()) {
      auto key = dyn_cast<KeyType>(operand.getType());
      if (!key) continue;
      StringRef role = key.getRole();
      if (role == "relinearization")
        found.relinearization = true;
      else if (role == "conjugation")
        found.conjugation = true;
      else if (role != "rotation")
        roles.insert(role.str());
    }
  });
  found.rotationSteps.assign(steps.begin(), steps.end());
  found.otherRoles.assign(roles.begin(), roles.end());
  return found;
}

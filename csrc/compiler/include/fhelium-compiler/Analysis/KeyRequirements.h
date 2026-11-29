// Evaluation keys required by the operations of a program.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mlir {
class Operation;
}

namespace fhelium {
/// Key requirements of the operations nested in an operation.
struct KeyRequirements {
  bool relinearization = false;
  bool conjugation = false;
  /// Normalized rotation steps, ascending.
  std::vector<int64_t> rotationSteps;
  /// Roles of other key operands, ascending.
  std::vector<std::string> otherRoles;
};
KeyRequirements requiredKeys(mlir::Operation* root);
}  // namespace fhelium

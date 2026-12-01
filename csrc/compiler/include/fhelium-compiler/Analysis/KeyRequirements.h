// Depths at which the operations of a program use its key materials.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mlir {
class Operation;
}

namespace fhelium {
/// (symbol, depth) pairs of the `fhelium_ckks.material` operations with a
/// `!fhelium_ckks.key` result nested in `root`, sorted and unique. A use is an
/// operation with the key as an operand, followed into `fhelium_rns.fused`
/// regions; its depth is that of its first ciphertext operand, the input of the
/// key switch.
std::vector<std::pair<std::string, int64_t>> keyUses(mlir::Operation* root);
}  // namespace fhelium

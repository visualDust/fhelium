// Depths at which the operations of a program use its key materials.

#include "fhelium-compiler/Analysis/KeyRequirements.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"
#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"

#include <set>

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

static void collect(Value key, std::set<int64_t>& depths) {
  for (OpOperand& use : key.getUses()) {
    Operation* owner = use.getOwner();
    if (auto fused = dyn_cast<rns::FusedOp>(owner)) {
      collect(fused.getBody().front().getArgument(use.getOperandNumber()),
              depths);
      continue;
    }
    // A called specialization uses the keys passed to it at its own depths.
    if (isa<CallOp>(owner)) continue;
    for (Value operand : owner->getOperands())
      if (CiphertextType type = ciphertextType(operand)) {
        depths.insert(type.getDepth());
        break;
      }
  }
}

std::vector<std::pair<std::string, int64_t>> fhelium::keyUses(Operation* root) {
  std::set<std::pair<std::string, int64_t>> found;
  root->walk([&](MaterialOp material) {
    if (!isa<KeyType>(material.getResult().getType())) return;
    std::set<int64_t> depths;
    collect(material.getResult(), depths);
    for (int64_t depth : depths)
      found.emplace(material.getSymbol().str(), depth);
  });
  return {found.begin(), found.end()};
}

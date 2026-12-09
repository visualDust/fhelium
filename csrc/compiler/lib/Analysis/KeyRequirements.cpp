// Source bases on which the operations of a program use its key materials.

#include "fhelium-compiler/Analysis/KeyRequirements.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"
#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"

#include <set>

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

static void collect(Value key, std::set<std::vector<int64_t>>& bases) {
  for (OpOperand& use : key.getUses()) {
    Operation* owner = use.getOwner();
    if (auto fused = dyn_cast<rns::FusedOp>(owner)) {
      collect(fused.getBody().front().getArgument(use.getOperandNumber()),
              bases);
      continue;
    }
    // A called specialization uses the keys passed to it on its own bases.
    if (isa<CallOp>(owner)) continue;
    for (Value operand : owner->getOperands())
      if (CiphertextType type = ciphertextType(operand)) {
        bases.emplace(type.getPrimeIds().begin(), type.getPrimeIds().end());
        break;
      }
  }
}

std::vector<std::pair<std::string, std::vector<int64_t>>> fhelium::keyUses(
    Operation* root) {
  std::set<std::pair<std::string, std::vector<int64_t>>> found;
  root->walk([&](MaterialOp material) {
    if (!isa<KeyType>(material.getResult().getType())) return;
    std::set<std::vector<int64_t>> bases;
    collect(material.getResult(), bases);
    for (const std::vector<int64_t>& basis : bases)
      found.emplace(material.getSymbol().str(), basis);
  });
  return {found.begin(), found.end()};
}

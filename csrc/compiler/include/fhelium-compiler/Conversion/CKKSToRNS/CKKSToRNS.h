// Lowering of CKKS arithmetic and representation transitions to RNS and NTT
// operations.
#pragma once

#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DECL_LOWERCKKSTORNS
#include "fhelium-compiler/Conversion/Passes.h.inc"
}  // namespace fhelium

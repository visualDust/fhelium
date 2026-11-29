// RNS passes: grouping of RNS and NTT operations into fused regions.
#pragma once

#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DECL
#include "fhelium-compiler/Dialect/RNS/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "fhelium-compiler/Dialect/RNS/Transforms/Passes.h.inc"
}  // namespace fhelium

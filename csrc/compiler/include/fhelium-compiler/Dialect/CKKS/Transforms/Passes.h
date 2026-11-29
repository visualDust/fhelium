// CKKS passes: depth and actual-scale assignment, mod_switch sinking,
// rotation hoisting and outlining of the ciphertext-independent preparation.
#pragma once

#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DECL
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

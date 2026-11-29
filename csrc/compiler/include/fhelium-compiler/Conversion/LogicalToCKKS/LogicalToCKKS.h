// Lowering of placed logical operations to CKKS operations.
#pragma once

#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DECL_LOWERLOGICALTOCKKS
#include "fhelium-compiler/Conversion/Passes.h.inc"
}  // namespace fhelium

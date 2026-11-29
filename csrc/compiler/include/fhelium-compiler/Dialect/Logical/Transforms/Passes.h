// Logical dialect passes: rotation factoring and placement of relinearization,
// rescaling and join alignment for managed values.
#pragma once

#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DECL
#include "fhelium-compiler/Dialect/Logical/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "fhelium-compiler/Dialect/Logical/Transforms/Passes.h.inc"
}  // namespace fhelium

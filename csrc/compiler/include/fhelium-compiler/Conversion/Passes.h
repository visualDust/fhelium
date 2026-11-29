// FHElium dialect conversions.
#pragma once

#include "fhelium-compiler/Conversion/CKKSToRNS/CKKSToRNS.h"
#include "fhelium-compiler/Conversion/LogicalToCKKS/LogicalToCKKS.h"

namespace fhelium {
#define GEN_PASS_REGISTRATION
#include "fhelium-compiler/Conversion/Passes.h.inc"
}  // namespace fhelium

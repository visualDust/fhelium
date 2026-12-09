// C API registration of the FHElium passes.
#ifndef FHELIUM_COMPILER_C_PASSES_H
#define FHELIUM_COMPILER_C_PASSES_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

// Registers the logical dialect passes, the logical-to-CKKS lowering and the
// CKKS basis, scale, mod_switch and preparation passes.
MLIR_CAPI_EXPORTED void fheliumRegisterCompilerPasses(void);

// Registers the CKKS-to-RNS lowering, rotation hoisting and RNS fusion.
MLIR_CAPI_EXPORTED void fheliumRegisterBackendPasses(void);

#ifdef __cplusplus
}
#endif

#endif  // FHELIUM_COMPILER_C_PASSES_H

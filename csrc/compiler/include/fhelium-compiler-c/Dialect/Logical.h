// C API registration of the FHElium logical dialect.
#ifndef FHELIUM_COMPILER_C_DIALECT_LOGICAL_H
#define FHELIUM_COMPILER_C_DIALECT_LOGICAL_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(FHEliumLogical, fhelium_logical);

#ifdef __cplusplus
}
#endif

#endif  // FHELIUM_COMPILER_C_DIALECT_LOGICAL_H

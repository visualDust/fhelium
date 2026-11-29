// C API registration of the FHElium collective dialect.
#ifndef FHELIUM_COMPILER_C_DIALECT_DIST_H
#define FHELIUM_COMPILER_C_DIALECT_DIST_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(FHEliumDist, fhelium_dist);

#ifdef __cplusplus
}
#endif

#endif  // FHELIUM_COMPILER_C_DIALECT_DIST_H

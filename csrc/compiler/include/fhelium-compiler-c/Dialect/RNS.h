// C API registration of the FHElium RNS dialect.
#ifndef FHELIUM_COMPILER_C_DIALECT_RNS_H
#define FHELIUM_COMPILER_C_DIALECT_RNS_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(FHEliumRNS, fhelium_rns);

#ifdef __cplusplus
}
#endif

#endif  // FHELIUM_COMPILER_C_DIALECT_RNS_H

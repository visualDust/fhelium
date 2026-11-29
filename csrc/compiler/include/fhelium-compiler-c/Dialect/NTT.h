// C API registration of the FHElium NTT dialect.
#ifndef FHELIUM_COMPILER_C_DIALECT_NTT_H
#define FHELIUM_COMPILER_C_DIALECT_NTT_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(FHEliumNTT, fhelium_ntt);

#ifdef __cplusplus
}
#endif

#endif  // FHELIUM_COMPILER_C_DIALECT_NTT_H

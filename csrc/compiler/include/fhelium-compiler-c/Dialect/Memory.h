// C API registration of the FHElium memory placement dialect.
#ifndef FHELIUM_COMPILER_C_DIALECT_MEMORY_H
#define FHELIUM_COMPILER_C_DIALECT_MEMORY_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(FHEliumMemory, fhelium_memory);

#ifdef __cplusplus
}
#endif

#endif  // FHELIUM_COMPILER_C_DIALECT_MEMORY_H

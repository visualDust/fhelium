#include "fhelium-compiler-c/Dialect/Memory.h"

#include "fhelium-compiler/Dialect/Memory/IR/MemoryDialect.h"
#include "mlir/CAPI/Registration.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(FHEliumMemory,
                                      fhelium_memory,
                                      fhelium::memory::MemoryDialect)

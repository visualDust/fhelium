#include "fhelium-compiler-c/Dialect/Logical.h"

#include "fhelium-compiler/Dialect/Logical/IR/LogicalDialect.h"
#include "mlir/CAPI/Registration.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(FHEliumLogical,
                                      fhelium_logical,
                                      fhelium::logical::LogicalDialect)

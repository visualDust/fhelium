#include "fhelium-compiler-c/Dialect/Dist.h"

#include "fhelium-compiler/Dialect/Dist/IR/DistDialect.h"
#include "mlir/CAPI/Registration.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(FHEliumDist,
                                      fhelium_dist,
                                      fhelium::dist::DistDialect)

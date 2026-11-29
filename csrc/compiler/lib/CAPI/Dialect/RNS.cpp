#include "fhelium-compiler-c/Dialect/RNS.h"

#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"
#include "mlir/CAPI/Registration.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(FHEliumRNS,
                                      fhelium_rns,
                                      fhelium::rns::RNSDialect)

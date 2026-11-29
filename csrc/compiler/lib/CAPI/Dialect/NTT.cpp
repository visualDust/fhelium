#include "fhelium-compiler-c/Dialect/NTT.h"

#include "fhelium-compiler/Dialect/NTT/IR/NTTDialect.h"
#include "mlir/CAPI/Registration.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(FHEliumNTT,
                                      fhelium_ntt,
                                      fhelium::ntt::NTTDialect)

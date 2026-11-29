// FHElium NTT dialect.

#include "fhelium-compiler/Dialect/NTT/IR/NTTDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;

#include "fhelium-compiler/Dialect/NTT/IR/NTTDialect.cpp.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/NTT/IR/NTTOps.cpp.inc"

namespace fhelium::ntt {
void NTTDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "fhelium-compiler/Dialect/NTT/IR/NTTOps.cpp.inc"
      >();
}
}  // namespace fhelium::ntt

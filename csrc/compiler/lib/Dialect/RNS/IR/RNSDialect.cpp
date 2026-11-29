// FHElium RNS dialect.

#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"

#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;

#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "fhelium-compiler/Dialect/RNS/IR/RNSTypes.cpp.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/RNS/IR/RNSOps.cpp.inc"

namespace fhelium::rns {
void RNSDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "fhelium-compiler/Dialect/RNS/IR/RNSTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "fhelium-compiler/Dialect/RNS/IR/RNSOps.cpp.inc"
      >();
}
}  // namespace fhelium::rns

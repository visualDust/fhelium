// FHElium collective dialect.

#include "fhelium-compiler/Dialect/Dist/IR/DistDialect.h"

#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;

#include "fhelium-compiler/Dialect/Dist/IR/DistDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "fhelium-compiler/Dialect/Dist/IR/DistTypes.cpp.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/Dist/IR/DistOps.cpp.inc"

namespace fhelium::dist {
void DistDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "fhelium-compiler/Dialect/Dist/IR/DistTypes.cpp.inc"
      >();
  addOperations<AllReduceAddCiphertextOp, BroadcastOp, AllGatherOp, GatherOp>();
}
}  // namespace fhelium::dist

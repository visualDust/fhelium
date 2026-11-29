// FHElium memory placement dialect.

#include "fhelium-compiler/Dialect/Memory/IR/MemoryDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;

#include "fhelium-compiler/Dialect/Memory/IR/MemoryDialect.cpp.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/Memory/IR/MemoryOps.cpp.inc"

namespace fhelium::memory {
void MemoryDialect::initialize() { addOperations<TransferOp>(); }
}  // namespace fhelium::memory

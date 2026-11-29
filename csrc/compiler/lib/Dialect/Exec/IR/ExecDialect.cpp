// FHElium exec dialect: registration and buffer/operand-reference syntax.

#include "fhelium-compiler/Dialect/Exec/IR/ExecDialect.h"

#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;
using namespace fhelium::exec;

#include "fhelium-compiler/Dialect/Exec/IR/ExecDialect.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "fhelium-compiler/Dialect/Exec/IR/ExecAttrs.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "fhelium-compiler/Dialect/Exec/IR/ExecTypes.cpp.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/Exec/IR/ExecOps.cpp.inc"

void ExecDialect::initialize() {
  registerAttributes();
  registerTypes();
  addOperations<
#define GET_OP_LIST
#include "fhelium-compiler/Dialect/Exec/IR/ExecOps.cpp.inc"
      >();
}

void ExecDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "fhelium-compiler/Dialect/Exec/IR/ExecAttrs.cpp.inc"
      >();
}

void ExecDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "fhelium-compiler/Dialect/Exec/IR/ExecTypes.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// !exec.buffer<"storage", sizes | none, strides | none, "dtype", "device">
//===----------------------------------------------------------------------===//

// Parse `none`, `[a, b]` or `[a : i64, b : i64]`; a null attribute is `none`.
static ParseResult parseIntegers(AsmParser& parser, DenseI64ArrayAttr& result) {
  if (succeeded(parser.parseOptionalKeyword("none"))) {
    result = nullptr;
    return success();
  }
  SmallVector<int64_t> values;
  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&] {
        int64_t value;
        if (parser.parseInteger(value)) return failure();
        if (succeeded(parser.parseOptionalColon())) {
          Type type;
          if (parser.parseType(type)) return failure();
        }
        values.push_back(value);
        return success();
      }))
    return failure();
  result = DenseI64ArrayAttr::get(parser.getContext(), values);
  return success();
}

static void printIntegers(AsmPrinter& printer, DenseI64ArrayAttr values) {
  if (!values) {
    printer << "none";
    return;
  }
  printer << '[';
  llvm::interleaveComma(values.asArrayRef(), printer);
  printer << ']';
}

Type BufferType::parse(AsmParser& parser) {
  std::string storage, dtype, device;
  DenseI64ArrayAttr sizes, strides;
  if (parser.parseLess() || parser.parseString(&storage) ||
      parser.parseComma() || parseIntegers(parser, sizes) ||
      parser.parseComma() || parseIntegers(parser, strides) ||
      parser.parseComma() || parser.parseString(&dtype) ||
      parser.parseComma() || parser.parseString(&device) ||
      parser.parseGreater())
    return {};
  return BufferType::get(
      parser.getContext(), storage, sizes, strides, dtype, device);
}

void BufferType::print(AsmPrinter& printer) const {
  printer << "<\"" << getStorage() << "\", ";
  printIntegers(printer, getSizes());
  printer << ", ";
  printIntegers(printer, getStrides());
  printer << ", \"" << getDtype() << "\", \"" << getDevice() << "\">";
}

//===----------------------------------------------------------------------===//
// #exec.ref<index>
//===----------------------------------------------------------------------===//

Attribute OperandRefAttr::parse(AsmParser& parser, Type) {
  int64_t index;
  if (parser.parseLess() || parser.parseInteger(index) || parser.parseGreater())
    return {};
  return OperandRefAttr::get(parser.getContext(), index);
}

void OperandRefAttr::print(AsmPrinter& printer) const {
  printer << '<' << getIndex() << '>';
}

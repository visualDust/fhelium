// Rewriting helpers shared by the passes that create CKKS operations.

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include "mlir/IR/Builders.h"

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

bool fhelium::reinferResultTypes(Operation* op) {
  auto inferring = dyn_cast<InferTypeOpInterface>(op);
  if (!inferring) return false;
  SmallVector<Type, 1> types;
  if (failed(inferring.inferReturnTypes(op->getContext(),
                                        op->getLoc(),
                                        op->getOperands(),
                                        op->getRawDictionaryAttrs(),
                                        op->getPropertiesStorage(),
                                        op->getRegions(),
                                        types)))
    return false;
  bool changed = false;
  for (auto [result, type] : llvm::zip(op->getResults(), types)) {
    if (result.getType() == type) continue;
    result.setType(type);
    changed = true;
  }
  return changed;
}

void fhelium::updateSignature(func::FuncOp function) {
  Block& body = function.getBody().front();
  auto terminator = cast<func::ReturnOp>(body.getTerminator());
  function.setType(FunctionType::get(function.getContext(),
                                     body.getArgumentTypes(),
                                     terminator.getOperandTypes()));
}

CiphertextType fhelium::ckks::ciphertextType(Value value) {
  return dyn_cast<CiphertextType>(value.getType());
}

bool fhelium::ckks::defaultKeySwitch(Operation* op) {
  auto named = [&](StringRef name, StringRef value) {
    auto attr = op->getAttrOfType<StringAttr>(name);
    return !attr || attr.getValue() == value;
  };
  return named("output_domain", "coefficient") &&
         named("moddown_rounding", "nearest") &&
         named("basis_conversion", "exact");
}

static std::string rotationSymbol(int64_t step) {
  return "rotation_key_" + std::to_string(step);
}

Value Materials::key(StringRef symbol, StringRef role) {
  Value& found = keys[symbol];
  if (!found) {
    for (auto material : function.getOps<MaterialOp>())
      if (material.getSymbol() == symbol) found = material.getResult();
  }
  if (!found) {
    OpBuilder builder(function.getContext());
    builder.setInsertionPointToStart(&function.getBody().front());
    found =
        builder.create<MaterialOp>(function.getLoc(),
                                   KeyType::get(function.getContext(), role),
                                   builder.getStringAttr(symbol));
  }
  return found;
}

Value Materials::relinearization() {
  return key("relinearization_key", "relinearization");
}

Value Materials::rotation(int64_t step) {
  return key(rotationSymbol(step), "rotation");
}

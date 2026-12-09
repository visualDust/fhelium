// Link plans: the operations of one function grouped by lowering key.

#include "fhelium-compiler/Analysis/LinkPlan.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"

#include <map>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"

using namespace mlir;

namespace {
// Body structure of a fused region: operations with their attributes and
// result types, and operands numbered in body order.
void appendBody(fhelium::rns::FusedOp fused, std::vector<const void*>& key) {
  llvm::DenseMap<Value, intptr_t> numbers;
  intptr_t next = 0;
  Block& body = fused.getBody().front();
  for (BlockArgument argument : body.getArguments()) numbers[argument] = next++;
  for (Operation& op : body) {
    key.push_back(op.getName().getAsOpaquePointer());
    key.push_back(op.getPropertiesAsAttribute().getAsOpaquePointer());
    key.push_back(op.getDiscardableAttrDictionary().getAsOpaquePointer());
    key.push_back(reinterpret_cast<const void*>(intptr_t(op.getNumOperands())));
    for (Value operand : op.getOperands())
      key.push_back(reinterpret_cast<const void*>(numbers.lookup(operand)));
    for (Value result : op.getResults()) {
      key.push_back(result.getType().getAsOpaquePointer());
      numbers[result] = next++;
    }
  }
}
}  // namespace

std::vector<const void*> fhelium::loweringKey(Operation& op) {
  std::vector<const void*> key{
      op.getName().getAsOpaquePointer(),
      op.getPropertiesAsAttribute().getAsOpaquePointer(),
      op.getDiscardableAttrDictionary().getAsOpaquePointer()};
  for (Type type : op.getOperandTypes())
    key.push_back(type.getAsOpaquePointer());
  key.push_back(nullptr);
  for (Type type : op.getResultTypes())
    key.push_back(type.getAsOpaquePointer());
  if (auto fused = dyn_cast<fhelium::rns::FusedOp>(op)) appendBody(fused, key);
  return key;
}

namespace {
// Flattens `func.call` bodies into the plan: each callee's roots take one id
// shared by its calls, and its operations share lowering keys across calls.
struct PlanBuilder {
  explicit PlanBuilder(fhelium::LinkPlan& plan) : plan(plan) {}

  fhelium::LinkPlan& plan;
  SymbolTableCollection symbols;
  llvm::DenseMap<Value, int64_t> rootIds;
  llvm::DenseSet<Operation*> collected;
  std::map<std::vector<const void*>, int64_t> keys;
  int64_t next = 0;

  func::FuncOp callee(func::CallOp call) {
    return symbols.lookupNearestSymbolFrom<func::FuncOp>(call,
                                                         call.getCalleeAttr());
  }

  void collectRoots(func::FuncOp function) {
    if (!collected.insert(function).second) return;
    for (Operation& op : function.getBody().front()) {
      if (isa<fhelium::ckks::MaterialOp, fhelium::rns::TableOp>(op)) {
        plan.roots.push_back(&op);
        rootIds[op.getResult(0)] = next++;
      } else if (auto call = dyn_cast<func::CallOp>(op)) {
        collectRoots(callee(call));
      }
    }
  }

  // Appends the calls of `function` whose arguments have `arguments` ids and
  // returns the ids of its results.
  SmallVector<int64_t> emit(func::FuncOp function,
                            ArrayRef<int64_t> arguments) {
    Block& body = function.getBody().front();
    llvm::DenseMap<Value, int64_t> ids;
    for (BlockArgument argument : body.getArguments())
      ids[argument] = arguments[argument.getArgNumber()];
    auto id = [&](Value value) {
      auto found = ids.find(value);
      return found != ids.end() ? found->second : rootIds.lookup(value);
    };
    SmallVector<int64_t> results;
    for (Operation& op : body) {
      if (auto ret = dyn_cast<func::ReturnOp>(op)) {
        for (Value value : ret.getOperands()) results.push_back(id(value));
        continue;
      }
      if (isa<fhelium::ckks::MaterialOp, fhelium::rns::TableOp>(op)) continue;
      if (auto call = dyn_cast<func::CallOp>(op)) {
        SmallVector<int64_t> operands;
        for (Value operand : call.getOperands())
          operands.push_back(id(operand));
        for (auto [result, value] :
             llvm::zip(call.getResults(), emit(callee(call), operands)))
          ids[result] = value;
        continue;
      }
      auto [found, inserted] =
          keys.try_emplace(fhelium::loweringKey(op), plan.keys.size());
      if (inserted) plan.keys.push_back(&op);
      plan.operations.push_back(&op);
      plan.calls.push_back(found->second);
      plan.calls.push_back(op.getNumOperands());
      for (Value operand : op.getOperands()) plan.calls.push_back(id(operand));
      plan.calls.push_back(op.getNumResults());
      for (Value result : op.getResults()) {
        ids[result] = next;
        plan.calls.push_back(next++);
      }
    }
    return results;
  }
};
}  // namespace

fhelium::LinkPlan fhelium::buildLinkPlan(func::FuncOp function) {
  LinkPlan plan;
  PlanBuilder builder(plan);
  plan.arguments = function.getNumArguments();
  builder.next = plan.arguments;
  builder.collectRoots(function);
  SmallVector<int64_t> arguments;
  for (int64_t index = 0; index < plan.arguments; ++index)
    arguments.push_back(index);
  SmallVector<int64_t> outputs = builder.emit(function, arguments);
  plan.outputs.assign(outputs.begin(), outputs.end());
  return plan;
}

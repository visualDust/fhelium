// Outlining of the ciphertext-independent slice into a preparation function.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"

#include "llvm/ADT/SetVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_OUTLINEPREPARATION
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

// A material or a batch selection of one, which the function reads without
// preparation work.
bool bound(Value value) {
  Operation* op = value.getDefiningOp();
  while (auto select = dyn_cast_or_null<SelectBatchOp>(op))
    op = select.getSource().getDefiningOp();
  return isa_and_nonnull<MaterialOp>(op);
}

struct OutlinePreparationPass
    : public fhelium::impl::OutlinePreparationBase<OutlinePreparationPass> {
  void outline(func::FuncOp function) {
    Block& body = function.getBody().front();
    DenseSet<Value> dependent(body.getArguments().begin(),
                              body.getArguments().end());
    SetVector<Value> boundary;
    for (Operation& op : body) {
      bool fromArguments = llvm::any_of(op.getOperands(), [&](Value value) {
        return dependent.contains(value);
      });
      // Collectives consume the current process-group state, including a
      // broadcast receiver whose only operand is the bound group.
      bool collective = op.getName().getDialectNamespace() == "fhelium_dist";
      if (fromArguments || collective || op.hasTrait<OpTrait::IsTerminator>()) {
        dependent.insert(op.result_begin(), op.result_end());
        for (Value value : op.getOperands())
          if (!dependent.contains(value) && !bound(value))
            boundary.insert(value);
      }
    }
    if (boundary.empty()) return;

    // The backward slice of the boundary, in program order.
    DenseSet<Operation*> slice;
    SmallVector<Value> pending(boundary.begin(), boundary.end());
    while (!pending.empty()) {
      Operation* op = pending.pop_back_val().getDefiningOp();
      if (!slice.insert(op).second) continue;
      pending.append(op->operand_begin(), op->operand_end());
    }

    OpBuilder builder(function);
    builder.setInsertionPointAfter(function);
    std::string name = (function.getSymName() + "_prepare").str();
    auto prepare = builder.create<func::FuncOp>(
        function.getLoc(), name, builder.getFunctionType({}, {}));
    Block* entry = prepare.addEntryBlock();
    builder.setInsertionPointToStart(entry);
    IRMapping mapping;
    SmallVector<Operation*> moved;
    for (Operation& op : body) {
      if (!slice.contains(&op)) continue;
      builder.clone(op, mapping);
      moved.push_back(&op);
    }
    SmallVector<Value> results;
    for (Value value : boundary) results.push_back(mapping.lookup(value));
    builder.create<func::ReturnOp>(function.getLoc(), results);
    prepare.setType(
        builder.getFunctionType({}, ValueRange(results).getTypes()));

    builder.setInsertionPointToStart(&body);
    for (unsigned index = 0; index < boundary.size(); ++index) {
      Value value = boundary[index];
      Value material = builder.create<MaterialOp>(
          value.getLoc(),
          value.getType(),
          builder.getStringAttr("prepared_" + std::to_string(index)));
      value.replaceAllUsesWith(material);
    }
    for (Operation* op : llvm::reverse(moved))
      if (op->use_empty()) op->erase();
    function->setAttr("fhelium_ckks.preparation",
                      FlatSymbolRefAttr::get(prepare.getSymNameAttr()));
  }

  void runOnOperation() override {
    SmallVector<func::FuncOp> functions;
    for (auto function : getOperation().getOps<func::FuncOp>())
      if (!function.isExternal() && !function.isPrivate() &&
          !function->hasAttr("fhelium_ckks.preparation") &&
          !function.getSymName().ends_with("_prepare"))
        functions.push_back(function);
    for (func::FuncOp function : functions) outline(function);
  }
};

}  // namespace

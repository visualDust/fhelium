// One plaintext operand for the plaintexts of a weighted sum.
//
// A `sum_plaintext_products` whose plaintexts are the batch items of one
// value, in order, reads that value. One whose plaintexts are materials or
// batch items of materials of one type reads a new material whose `members`
// and `items` name them, which execution binds as a table of their
// addresses. Other sums keep their operands.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_GROUPPLAINTEXTOPERANDS
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

// Item `index` of the leading batch axis of `source`, when `value` is one.
bool selects(Value value, Value source, int64_t index) {
  auto select = value.getDefiningOp<SelectBatchOp>();
  return select && select.getSource() == source && select.getDim() == 0 &&
         select.getIndex() == index;
}

// The value whose leading batch axes `[n]` or `[groups, n / groups]` hold
// `plaintexts` in order, or null.
Value stackedSource(ValueRange plaintexts, int64_t groups) {
  const auto count = static_cast<int64_t>(plaintexts.size());
  auto first = plaintexts[0].getDefiningOp<SelectBatchOp>();
  if (!first || first.getDim() != 0) return {};
  Value source = first.getSource();
  ArrayRef<int64_t> batch = batchOf(source.getType());
  if (!batch.empty() && batch[0] == count) {
    for (int64_t index = 0; index < count; ++index)
      if (!selects(plaintexts[index], source, index)) return {};
    return source;
  }
  // Items of the group rows selected from one [groups, terms] value.
  auto row = source.getDefiningOp<SelectBatchOp>();
  if (!row || row.getDim() != 0 || groups < 2) return {};
  Value whole = row.getSource();
  const int64_t terms = count / groups;
  batch = batchOf(whole.getType());
  if (batch.size() < 2 || batch[0] != groups || batch[1] != terms) return {};
  for (int64_t index = 0; index < count; ++index) {
    auto item = plaintexts[index].getDefiningOp<SelectBatchOp>();
    if (!item || !selects(item.getSource(), whole, index / terms) ||
        !selects(plaintexts[index], item.getSource(), index % terms))
      return {};
  }
  return whole;
}

struct GroupPlaintextOperands
    : fhelium::impl::GroupPlaintextOperandsBase<GroupPlaintextOperands> {
  void runOnOperation() override {
    func::FuncOp function = getOperation();
    SmallVector<SumPlaintextProductsOp> sums;
    function.walk([&](SumPlaintextProductsOp sum) {
      if (sum.getPlaintexts().size() > 1) sums.push_back(sum);
    });
    llvm::SmallPtrSet<Operation*, 16> replaced;
    for (SumPlaintextProductsOp sum : sums) {
      ValueRange plaintexts = sum.getPlaintexts();
      for (Value plaintext : plaintexts)
        if (Operation* definition = plaintext.getDefiningOp())
          replaced.insert(definition);
      int64_t groups = 1;
      if (auto count = sum.getGroupCountAttr()) groups = count.getInt();
      Value operand = stackedSource(plaintexts, groups);
      if (operand) {
        ++stacked;
      } else {
        operand = table(sum, function);
        if (!operand) continue;
      }
      items += plaintexts.size();
      sum.getPlaintextsMutable().assign(operand);
    }
    // Selections and materials that only the sums read.
    while (!replaced.empty()) {
      SmallVector<Operation*> unused;
      for (Operation* op : replaced)
        if (op->use_empty()) unused.push_back(op);
      if (unused.empty()) break;
      for (Operation* op : unused) {
        replaced.erase(op);
        if (auto select = dyn_cast<SelectBatchOp>(op))
          if (Operation* source = select.getSource().getDefiningOp())
            replaced.insert(source);
        op->erase();
      }
    }
  }

  // A material listing the plaintexts of `sum`, or null.
  Value table(SumPlaintextProductsOp sum, func::FuncOp function) {
    ValueRange plaintexts = sum.getPlaintexts();
    Type item = plaintexts[0].getType();
    SmallVector<Attribute> members;
    SmallVector<int64_t> indices;
    OpBuilder builder(sum);
    for (Value plaintext : plaintexts) {
      if (plaintext.getType() != item) return {};
      int64_t index = -1;
      Value member = plaintext;
      if (auto select = plaintext.getDefiningOp<SelectBatchOp>()) {
        if (select.getDim() != 0) return {};
        index = select.getIndex();
        member = select.getSource();
      }
      auto material = member.getDefiningOp<MaterialOp>();
      if (!material || material->hasAttr("members")) return {};
      members.push_back(material.getSymbolAttr());
      indices.push_back(index);
    }
    SmallVector<int64_t> batch{static_cast<int64_t>(plaintexts.size())};
    llvm::append_range(batch, batchOf(item));
    std::string symbol =
        (function.getSymName() + "/plaintexts" + std::to_string(tables++))
            .str();
    auto material = builder.create<MaterialOp>(
        sum.getLoc(), withBatch(item, batch), builder.getStringAttr(symbol));
    material->setAttr("members", builder.getArrayAttr(members));
    material->setAttr("items", builder.getDenseI64ArrayAttr(indices));
    ++grouped;
    return material.getResult();
  }

  int64_t tables = 0;
};

}  // namespace

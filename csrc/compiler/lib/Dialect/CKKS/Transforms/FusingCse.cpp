// Common subexpression elimination that keeps the locations of merged
// operations: the kept operation's location fuses its own and those of the
// operations it replaces.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/CSE.h"

namespace fhelium {
#define GEN_PASS_DEF_FUSINGCSE
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;

namespace {

struct FusingListener : RewriterBase::Listener {
  void notifyOperationReplaced(Operation* op,
                               ValueRange replacements) override {
    llvm::SmallPtrSet<Operation*, 4> seen;
    for (Value value : replacements) {
      Operation* kept = value.getDefiningOp();
      if (kept && seen.insert(kept).second)
        kept->setLoc(
            FusedLoc::get(op->getContext(), {kept->getLoc(), op->getLoc()}));
    }
  }
};

struct FusingCsePass : public fhelium::impl::FusingCseBase<FusingCsePass> {
  void runOnOperation() override {
    FusingListener listener;
    IRRewriter rewriter(&getContext(), &listener);
    bool changed = false;
    int64_t replaced = 0, dead = 0;
    eliminateCommonSubExpressions(rewriter,
                                  getAnalysis<DominanceInfo>(),
                                  getOperation(),
                                  &changed,
                                  &replaced,
                                  &dead);
    merged += replaced;
    erased += dead;
    if (!changed) markAllAnalysesPreserved();
  }
};

}  // namespace

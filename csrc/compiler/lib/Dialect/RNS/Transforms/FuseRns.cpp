// Group RNS and NTT operations into regions executed by generated kernels.
//
// The ready scan forms producer-consumer regions. Remaining operations may
// join a region reading the same data value, when their program-order uses
// allow the move. Parameters and constant materials do not connect regions.
// Region growth reuses expression binding and feasibility; a completed
// region is planned once. The pass option sites bounds each kernel.

#include "fhelium-compiler/Dialect/RNS/Transforms/Passes.h"

#include "fhelium-compiler/Cost/Fusion.h"
#include "fhelium-compiler/Cost/Graph.h"
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/NTT/IR/NTTDialect.h"
#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"
#include "fhelium/fusion.h"

#include <set>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_FUSERNS
#include "fhelium-compiler/Dialect/RNS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;

namespace {

bool view(Operation* op) {
  return isa<rns::ExtractComponentOp,
             rns::PackTwoComponentsOp,
             rns::PackThreeComponentsOp>(op);
}

// The values that `members` read from outside and the results that
// operations outside use.
void boundary(ArrayRef<Operation*> members,
              const llvm::DenseSet<Operation*>& inside,
              std::vector<Value>& inputs,
              std::vector<Value>& outputs) {
  llvm::DenseSet<Value> seen;
  for (Operation* op : members) {
    for (Value operand : op->getOperands()) {
      Operation* owner = operand.getDefiningOp();
      if ((!owner || !inside.contains(owner)) && seen.insert(operand).second)
        inputs.push_back(operand);
    }
    for (Value result : op->getResults())
      if (llvm::any_of(result.getUsers(),
                       [&](Operation* u) { return !inside.contains(u); }))
        outputs.push_back(result);
  }
}

class Partition {
 public:
  Partition(Block& block, const cost::Pricing& pricing, int64_t sites)
      : pricing_(pricing), sites_(sites) {
    for (Operation& op : block) {
      if (isa<ckks::MaterialOp, rns::TableOp, func::ReturnOp>(&op)) continue;
      position_[&op] = static_cast<int64_t>(ops_.size());
      ops_.push_back(&op);
    }
  }

  // Scans the operations in program order, choosing each next operation from
  // those whose operands exist; regions are the runs of consecutive chosen
  // operations that a region takes.
  void run() {
    const int64_t n = static_cast<int64_t>(ops_.size());
    std::vector<int64_t> pending(n, 0);
    std::vector<SmallVector<int64_t>> readers(n);
    for (int64_t p = 0; p < n; ++p)
      for (Value operand : ops_[p]->getOperands())
        if (Operation* owner = operand.getDefiningOp())
          if (auto at = position_.find(owner); at != position_.end()) {
            ++pending[p];
            readers[at->second].push_back(p);
          }
    std::set<int64_t> ready;
    for (int64_t p = 0; p < n; ++p)
      if (!pending[p]) ready.insert(p);
    // The open region and its members.
    SmallVector<int64_t> region;
    std::unique_ptr<cost::RegionPlanner> planner;
    llvm::DenseSet<Operation*> inside;
    auto joinable = [&](int64_t p) {
      return cost::generated(ops_[p]) || view(ops_[p]);
    };
    auto related = [&](int64_t p) {
      if (region.empty() || !joinable(p)) return false;
      return llvm::any_of(ops_[p]->getOperands(), [&](Value operand) {
        Operation* owner = operand.getDefiningOp();
        return owner && inside.contains(owner);
      });
    };
    auto emit = [&](int64_t p) {
      ready.erase(p);
      order_.push_back(p);
      for (int64_t r : readers[p])
        if (!--pending[r]) ready.insert(r);
    };
    auto join = [&](int64_t p) {
      region.push_back(p);
      inside.insert(ops_[p]);
      emit(p);
    };
    // Operations that no region joined.
    SmallVector<int64_t> alone;
    auto close = [&]() {
      SmallVector<int64_t> arithmetic;
      for (int64_t p : region)
        if (!view(ops_[p])) arithmetic.push_back(p);
      if (arithmetic.size() >= 2) {
        regions_.push_back(region);
        planners_.push_back(std::move(planner));
      } else {
        alone.append(arithmetic);
        planner.reset();
      }
      region.clear();
      inside.clear();
    };
    while (!ready.empty()) {
      if (!region.empty()) {
        int64_t next = -1;
        for (int64_t p : ready)
          if (related(p) && planner->append({ops_[p]})) {
            next = p;
            break;
          }
        if (next >= 0) {
          join(next);
          continue;
        }
        close();
      }
      int64_t p = *ready.begin();
      if (cost::generated(ops_[p])) {
        planner = std::make_unique<cost::RegionPlanner>(pricing_, sites_);
        if (planner->append({ops_[p]})) {
          join(p);
          continue;
        }
        planner.reset();
      }
      emit(p);
    }
    if (!region.empty()) close();
    group(alone);
  }

  // Adds each operation of `alone`, with the component selections and packs
  // outside regions that produce its operands, to the earliest region or
  // group that reads one of their operands, when they can execute at the end
  // of that region or group: their operands are defined before that point,
  // their other readers follow it and the plan admits them. Otherwise the
  // operation starts a group.
  void group(ArrayRef<int64_t> alone) {
    // Ranks of the order chosen; operations that join rank directly behind
    // the last member.
    std::vector<double> rank(ops_.size());
    for (auto [index, p] : llvm::enumerate(order_)) rank[p] = index;
    const double behind = 1.0 / static_cast<double>(ops_.size() + 1);
    std::vector<SmallVector<int64_t>> groups(regions_.begin(), regions_.end());
    const size_t formed = groups.size();
    auto planners = std::move(planners_);
    std::vector<bool> grouped(ops_.size(), false);
    // Groups by the values they read.
    llvm::DenseMap<Value, SmallVector<size_t>> readers;
    auto add = [&](size_t g, int64_t p) {
      groups[g].push_back(p);
      grouped[p] = true;
      for (Value operand : ops_[p]->getOperands()) {
        if (!data(operand)) continue;
        auto& list = readers[operand];
        if (list.empty() || list.back() != g) list.push_back(g);
      }
    };
    for (size_t g = 0; g < formed; ++g) {
      SmallVector<int64_t> members = std::move(groups[g]);
      groups[g].clear();
      for (int64_t q : members) add(g, q);
    }
    auto positionOf = [&](Operation* op) -> int64_t {
      auto at = op ? position_.find(op) : position_.end();
      return at == position_.end() ? -1 : at->second;
    };
    for (int64_t p : alone) {
      SmallVector<int64_t> moved;
      for (Value operand : ops_[p]->getOperands())
        if (int64_t q = positionOf(operand.getDefiningOp());
            q >= 0 && !grouped[q] && view(ops_[q]) &&
            !llvm::is_contained(moved, q))
          moved.push_back(q);
      llvm::sort(moved,
                 [&](int64_t a, int64_t b) { return rank[a] < rank[b]; });
      moved.push_back(p);
      double defined = -1, used = static_cast<double>(ops_.size());
      for (int64_t q : moved) {
        for (Value operand : ops_[q]->getOperands())
          if (int64_t r = positionOf(operand.getDefiningOp());
              r >= 0 && !llvm::is_contained(moved, r))
            defined = std::max(defined, rank[r]);
        for (Operation* user : ops_[q]->getUsers())
          if (int64_t r = positionOf(user);
              r >= 0 && !llvm::is_contained(moved, r))
            used = std::min(used, rank[r]);
      }
      SmallVector<std::pair<double, size_t>> candidates;
      for (int64_t q : moved)
        for (Value operand : ops_[q]->getOperands())
          if (auto it = readers.find(operand); it != readers.end())
            for (size_t g : it->second) {
              const double end = rank[groups[g].back()];
              if (defined <= end && end < used) candidates.push_back({end, g});
            }
      llvm::sort(candidates);
      candidates.erase(llvm::unique(candidates), candidates.end());
      SmallVector<Operation*> additions;
      for (int64_t q : moved) additions.push_back(ops_[q]);
      auto joined = llvm::find_if(candidates, [&](auto candidate) {
        return planners[candidate.second]->append(additions);
      });
      if (joined != candidates.end()) {
        for (int64_t q : moved) {
          rank[q] = rank[groups[joined->second].back()] + behind;
          add(joined->second, q);
        }
      } else {
        auto planner = std::make_unique<cost::RegionPlanner>(pricing_, sites_);
        if (planner->append({ops_[p]})) {
          groups.emplace_back();
          planners.push_back(std::move(planner));
          add(groups.size() - 1, p);
        }
      }
    }
    regions_.clear();
    for (size_t g = 0; g < groups.size(); ++g)
      if (g < formed ||
          llvm::count_if(
              groups[g], [&](int64_t q) { return !view(ops_[q]); }) >= 2) {
        regions_.push_back(std::move(groups[g]));
        planners_.push_back(std::move(planners[g]));
      }
    llvm::stable_sort(order_,
                      [&](int64_t a, int64_t b) { return rank[a] < rank[b]; });
  }

  // Replaces the regions by fused operations.
  LogicalResult fuse(Block& block, int64_t& regions, int64_t& fused) {
    for (int64_t p : order_) ops_[p]->moveBefore(block.getTerminator());
    for (auto [index, stored] : llvm::enumerate(regions_)) {
      ArrayRef<int64_t> region = stored;
      std::string error = planners_[index]->finish();
      if (!error.empty())
        return ops_[region.back()]->emitError("cannot plan fused region: ")
               << error;
      SmallVector<Operation*> members;
      for (int64_t p : region) members.push_back(ops_[p]);
      llvm::DenseSet<Operation*> inside(members.begin(), members.end());
      std::vector<Value> inputs, outputs;
      boundary(members, inside, inputs, outputs);
      Operation* last = members.back();
      OpBuilder builder(last);
      SmallVector<Type> types;
      for (Value value : outputs) types.push_back(value.getType());
      auto fusedOp =
          builder.create<rns::FusedOp>(last->getLoc(),
                                       types,
                                       inputs,
                                       builder.getStringAttr("triton-fused"),
                                       builder.getI64IntegerAttr(sites_));
      Block* body = new Block();
      fusedOp.getBody().push_back(body);
      IRMapping mapping;
      for (Value input : inputs)
        mapping.map(input, body->addArgument(input.getType(), input.getLoc()));
      OpBuilder inner = OpBuilder::atBlockEnd(body);
      for (Operation* op : members) inner.clone(*op, mapping);
      SmallVector<Value> yielded;
      for (Value value : outputs) yielded.push_back(mapping.lookup(value));
      inner.create<rns::YieldOp>(last->getLoc(), yielded);
      for (auto [value, replacement] : llvm::zip(outputs, fusedOp.getResults()))
        value.replaceUsesWithIf(replacement, [&](OpOperand& use) {
          return !inside.contains(use.getOwner());
        });
      for (Operation* op : llvm::reverse(members)) op->erase();
      ++regions;
      fused += static_cast<int64_t>(members.size());
    }
    return success();
  }

 private:
  // Input data may be a function argument or a computed polynomial value.
  // Component views inherit whether their source is constant material.
  bool data(Value value) {
    auto found = data_.find(value);
    if (found != data_.end()) return found->second;
    bool result = isa<ckks::CiphertextType,
                      ckks::PlaintextType,
                      ckks::CompressedPlaintextType>(value.getType());
    if (Operation* owner = value.getDefiningOp()) {
      if (isa<ckks::MaterialOp>(owner))
        result = false;
      else if (view(owner))
        result = llvm::any_of(owner->getOperands(),
                              [&](Value source) { return data(source); });
    }
    data_[value] = result;
    return result;
  }

  const cost::Pricing& pricing_;
  // Montgomery sites per kernel of the regions formed.
  int64_t sites_;
  std::vector<Operation*> ops_;
  llvm::DenseMap<Operation*, int64_t> position_;
  // Operations in the order chosen, and the regions formed.
  std::vector<int64_t> order_;
  std::vector<SmallVector<int64_t>> regions_;
  std::vector<std::unique_ptr<cost::RegionPlanner>> planners_;
  llvm::DenseMap<Value, bool> data_;
};

struct FuseRnsPass : public fhelium::impl::FuseRnsBase<FuseRnsPass> {
  using FuseRnsBase::FuseRnsBase;

  void runOnOperation() override {
    // The provider prices the residue width and NTT algorithm of the
    // generated kernels; without one no region forms.
    cost::Provider* provider = cost::provider(&getContext());
    if (!provider) return;
    Block& block = getOperation().getBody().front();
    Partition partition(block, provider->pricing(), sites);
    partition.run();
    int64_t formed = 0, members = 0;
    if (failed(partition.fuse(block, formed, members)))
      return signalPassFailure();
    regions += formed;
    fused += members;
  }
};

}  // namespace

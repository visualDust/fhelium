// Group RNS and NTT operations into regions executed by generated kernels.
//
// The schedule follows the Backend fusion scheduler: within a window of pure
// operations between key-switch stages, the earliest ready operation that
// extends the current region is scheduled next; when none does, the region
// closes and the earliest ready operation starts the next one.

#include "fhelium-compiler/Dialect/RNS/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/NTT/IR/NTTDialect.h"
#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"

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
using namespace fhelium::ckks;

namespace {

// Whether the key rows of the digit's active Q primes are consecutive.
bool contiguousKeyRows(rns::KeySwitchDigitProductOp product) {
  auto digit = cast<CiphertextType>(product->getOperand(0).getType());
  auto key = cast<KeyType>(product->getOperand(1).getType());
  ArrayRef<int64_t> rows = key.getPrimeIds();
  int64_t previous = -1;
  for (int64_t id : digit.getChain().primeIds(digit.getDepth())) {
    const int64_t* found = llvm::find(rows, id);
    if (found == rows.end()) return false;
    int64_t row = found - rows.begin();
    if (previous >= 0 && row != previous + 1) return false;
    previous = row;
  }
  return true;
}

bool plumbing(Operation* op) {
  return isa<rns::ExtractComponentOp,
             rns::PackTwoComponentsOp,
             rns::PackThreeComponentsOp>(op);
}

// Whether `op` is one of the four NTT transforms.
bool isAnchor(Operation* op) {
  return isa<ntt::CoefficientStandardToNttMontgomeryOp,
             ntt::CoefficientMontgomeryToNttMontgomeryOp,
             ntt::NttMontgomeryToCoefficientStandardOp,
             ntt::NttMontgomeryToCoefficientMontgomeryOp>(op);
}

// Operations a generated region replaces, or -1 when `op` cannot join one.
// A tensor product replaces five native kernels and counts two.
int64_t weight(Operation* op, bool includeNtt) {
  if (plumbing(op)) return 1;
  // Generated plaintext sums add to component zero in the NTT domain only.
  if (isa<rns::AddPlaintextOp>(op)) {
    auto domain = op->getAttrOfType<StringAttr>("polynomial_domain");
    return domain && domain.getValue() == "ntt" ? 1 : -1;
  }
  // Generated key products read the active Q rows of the key as one slice.
  if (auto product = dyn_cast<rns::KeySwitchDigitProductOp>(op))
    return contiguousKeyRows(product) ? 1 : -1;
  if (isa<rns::AddStandardOp,
          rns::SubtractStandardOp,
          rns::NegateStandardOp,
          rns::MultiplyPlaintextOp,
          rns::MultiplyCompressedPlaintextOp,
          rns::AddCompressedPlaintextOp,
          rns::StandardToMontgomeryOp,
          rns::MontgomeryToStandardOp,
          rns::AddMontgomeryLazyOp>(op))
    return 1;
  if (isa<rns::TensorProductOp>(op)) return 2;
  // A generated NTT automorphism gathers its operand on the first read.
  if (isa<ntt::AutomorphismOp>(op)) return 1;
  if (includeNtt && isAnchor(op)) return 1;
  return -1;
}

}  // namespace

namespace {

// Prime basis of a ciphertext or dense plaintext value; compressed
// plaintexts and tables have none.
std::optional<std::pair<int64_t, ModulusBasis>> basisOf(Type type) {
  if (auto c = dyn_cast<CiphertextType>(type))
    return std::pair(c.getDepth(), c.getModulusBasis());
  if (auto p = dyn_cast<PlaintextType>(type))
    return std::pair(p.getDepth(), p.getModulusBasis());
  return std::nullopt;
}

ArrayRef<int64_t> batchOf(Type type) {
  if (auto c = dyn_cast<CiphertextType>(type)) return c.getBatchShape();
  return {};
}

struct Region {
  int64_t maxAnchors;
  std::optional<std::pair<int64_t, ModulusBasis>> basis;
  int64_t count = 0;
  int64_t anchors = 0;
  bool arithmetic = false;
  SmallVector<Operation*> ops;
  llvm::DenseSet<Operation*> members;

  void reset() {
    basis.reset();
    count = anchors = 0;
    arithmetic = false;
    ops.clear();
    members.clear();
  }

  // Escaping results and transform inputs share one batch shape.
  bool boundaryConsistent(Operation* extra) const {
    std::optional<ArrayRef<int64_t>> shape;
    auto agree = [&](Value value) {
      ArrayRef<int64_t> batch = batchOf(value.getType());
      if (!shape) shape = batch;
      return *shape == batch;
    };
    auto inside = [&](Operation* user) {
      return user == extra || members.contains(user);
    };
    auto check = [&](Operation* op) {
      if (isAnchor(op) && !agree(op->getOperand(0))) return false;
      for (Value result : op->getResults())
        if (llvm::any_of(result.getUsers(),
                         [&](Operation* u) { return !inside(u); }) &&
            !agree(result))
          return false;
      return true;
    };
    for (Operation* op : ops)
      if (!check(op)) return false;
    return check(extra);
  }

  // Whether `op` can extend the region.
  bool accepts(Operation* op, int64_t opWeight) const {
    if (opWeight < 0) return false;
    // The gather reads every evaluation of its operand, so the operand must
    // be stored before the region runs.
    // A component selection of a stored value reads that value.
    if (isa<ntt::AutomorphismOp>(op)) {
      Value operand = op->getOperand(0);
      while (auto select = operand.getDefiningOp<rns::ExtractComponentOp>())
        operand = select->getOperand(0);
      if (Operation* owner = operand.getDefiningOp())
        if (members.contains(owner)) return false;
    }
    std::optional<std::pair<int64_t, ModulusBasis>> found = basis;
    auto agree = [&](Value value) {
      auto b = basisOf(value.getType());
      if (!b) return true;
      if (!found) found = b;
      return *found == *b;
    };
    // The Q rows a forward transform reuses are read at their own rows.
    for (OpOperand& operand : op->getOpOperands())
      if (!(operand.getOperandNumber() == 1 && op->hasAttr("reuse_start")) &&
          !agree(operand.get()))
        return false;
    for (Value result : op->getResults())
      if (!agree(result)) return false;
    int64_t a = anchors + isAnchor(op);
    if (a > maxAnchors) return false;
    return a == 0 || boundaryConsistent(op);
  }

  void append(Operation* op, int64_t opWeight) {
    for (Value value : op->getOperands())
      if (!basis) basis = basisOf(value.getType());
    if (!basis) basis = basisOf(op->getResult(0).getType());
    count += opWeight;
    anchors += isAnchor(op);
    arithmetic |= !plumbing(op);
    ops.push_back(op);
    members.insert(op);
  }
};

struct Segment {
  SmallVector<Operation*> ops;
  int64_t count;
  int64_t anchors;
  bool arithmetic;
};

// The automorphism and the ModDown of a lowered key switch delimit
// windows, as whole key switches do: regions form within the digit
// products of one key switch and within the work between key switches.
bool barrier(Operation* op) {
  if (isa<rns::FusedOp,
          rns::CoefficientAutomorphismOp,
          rns::ModDownQpToQOp,
          rns::ModDownNttQpToQOp,
          rns::ModDownAddRescaleOp>(op))
    return true;
  return !isa<rns::RNSDialect, ntt::NTTDialect>(op->getDialect());
}

struct FuseRnsPass : public fhelium::impl::FuseRnsBase<FuseRnsPass> {
  using FuseRnsBase::FuseRnsBase;

  void schedule(ArrayRef<Operation*> items,
                Operation* end,
                SmallVectorImpl<Segment>& segments) {
    llvm::DenseMap<Operation*, int64_t> position;
    for (auto [index, op] : llvm::enumerate(items)) position[op] = index;
    SmallVector<int64_t> pending(items.size(), 0);
    SmallVector<SmallVector<int64_t>> consumers(items.size());
    SmallVector<int64_t> weights(items.size());
    std::set<int64_t> ready;
    for (auto [index, op] : llvm::enumerate(items)) {
      weights[index] = weight(op, includeNtt);
      llvm::DenseSet<Operation*> producers;
      for (Value operand : op->getOperands())
        if (Operation* owner = operand.getDefiningOp())
          if (position.count(owner) && producers.insert(owner).second) {
            ++pending[index];
            consumers[position[owner]].push_back(index);
          }
      if (!pending[index]) ready.insert(index);
    }
    Region region{maxAnchors};
    auto close = [&]() {
      if (!region.ops.empty())
        segments.push_back(
            {region.ops, region.count, region.anchors, region.arithmetic});
      region.reset();
    };
    while (!ready.empty()) {
      int64_t chosen = -1;
      for (int64_t index : ready)
        if (region.accepts(items[index], weights[index])) {
          chosen = index;
          break;
        }
      if (chosen < 0) {
        close();
        chosen = *ready.begin();
        if (region.accepts(items[chosen], weights[chosen]))
          region.append(items[chosen], weights[chosen]);
      } else {
        region.append(items[chosen], weights[chosen]);
      }
      ready.erase(chosen);
      items[chosen]->moveBefore(end);
      for (int64_t consumer : consumers[chosen])
        if (!--pending[consumer]) ready.insert(consumer);
    }
    close();
  }

  void fuse(const Segment& segment) {
    llvm::DenseSet<Operation*> inside(segment.ops.begin(), segment.ops.end());
    SmallVector<Value> inputs;
    llvm::DenseSet<Value> seen;
    SmallVector<Value> escaping;
    for (Operation* op : segment.ops) {
      for (Value operand : op->getOperands()) {
        Operation* owner = operand.getDefiningOp();
        if ((!owner || !inside.contains(owner)) && seen.insert(operand).second)
          inputs.push_back(operand);
      }
      for (Value result : op->getResults())
        if (llvm::any_of(result.getUsers(),
                         [&](Operation* u) { return !inside.contains(u); }))
          escaping.push_back(result);
    }
    Operation* first = segment.ops.front();
    OpBuilder builder(first);
    SmallVector<Type> types;
    for (Value value : escaping) types.push_back(value.getType());
    auto region = builder.create<rns::FusedOp>(
        first->getLoc(),
        types,
        inputs,
        builder.getStringAttr(segment.anchors ? "triton-ntt-fused"
                                              : "triton-rns-fused"),
        builder.getI64IntegerAttr(segment.count));
    Block* body = new Block();
    region.getBody().push_back(body);
    IRMapping mapping;
    for (Value input : inputs)
      mapping.map(input, body->addArgument(input.getType(), input.getLoc()));
    OpBuilder inner = OpBuilder::atBlockEnd(body);
    for (Operation* op : segment.ops) inner.clone(*op, mapping);
    SmallVector<Value> yielded;
    for (Value value : escaping) yielded.push_back(mapping.lookup(value));
    inner.create<rns::YieldOp>(first->getLoc(), yielded);
    for (auto [value, replacement] : llvm::zip(escaping, region.getResults()))
      value.replaceUsesWithIf(replacement, [&](OpOperand& use) {
        return !inside.contains(use.getOwner());
      });
    for (Operation* op : llvm::reverse(segment.ops)) op->erase();
    ++regions;
    fused += segment.ops.size();
  }

  void runOnOperation() override {
    Block& block = getOperation().getBody().front();
    SmallVector<Segment> segments;
    SmallVector<Operation*> window;
    for (Operation& op : llvm::make_early_inc_range(block)) {
      // Materials and tables define values without reading any; scheduled
      // operations only move later, past them, so they delimit no window.
      if (isa<MaterialOp, rns::TableOp>(&op)) continue;
      if (!barrier(&op)) {
        window.push_back(&op);
        continue;
      }
      if (!window.empty()) schedule(window, &op, segments);
      window.clear();
    }
    for (const Segment& segment : segments)
      // A region of selections and packs alone moves no arithmetic.
      if (segment.arithmetic && segment.count >= minOperations) fuse(segment);
  }
};

}  // namespace

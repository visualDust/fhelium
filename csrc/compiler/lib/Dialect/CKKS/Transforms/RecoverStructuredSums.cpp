// Recovery of term-wise sums written one operation at a time.
//
// An addition tree is a tree of `add` operations whose inner sums have no
// other use. A tree whose leaves are single-use plaintext products becomes
// `sum_plaintext_products`; trees over the same ciphertexts form one grouped
// operation. A tree of single-use rotations of distinct sources, possibly
// with unrotated terms, becomes `rotation_sum`. A recovered operation's
// location fuses the locations of the operations it replaces. Matching is
// local: each `add` belongs to one tree, so the pass is linear in the number of
// operations.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

#include <map>
#include <vector>

namespace fhelium {
#define GEN_PASS_DEF_RECOVERSTRUCTUREDSUMS
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

// The single-use `add` operations of the tree rooted at `root`, root first,
// and its leaves in operand order.
struct Tree {
  AddOp root;
  SmallVector<AddOp> sums;
  SmallVector<Value> leaves;
};

// Whether `value` is an inner sum of a tree: an `add` result whose only
// use is in its block.
bool inner(Value value) {
  auto sum = value.getDefiningOp<AddOp>();
  return sum && value.hasOneUse() && isa<AddOp>(*value.getUsers().begin()) &&
         sum->getBlock() == (*value.getUsers().begin())->getBlock();
}

Tree collect(AddOp root) {
  Tree tree{root, {}, {}};
  // Depth-first, left operand first, so that leaves keep program order.
  SmallVector<Value> stack{root.getResult()};
  while (!stack.empty()) {
    Value value = stack.pop_back_val();
    auto sum = value.getDefiningOp<AddOp>();
    if (sum && (sum == root || inner(value))) {
      tree.sums.push_back(sum);
      stack.push_back(sum.getRhs());
      stack.push_back(sum.getLhs());
    } else {
      tree.leaves.push_back(value);
    }
  }
  return tree;
}

double plaintextScale(Type type) {
  if (auto plain = dyn_cast<PlaintextType>(type)) return plain.getScaleValue();
  if (auto packed = dyn_cast<CompressedPlaintextType>(type))
    return packed.getScaleValue();
  return -1;
}

bool plainBatch(Type type) {
  ArrayRef<int64_t> shape;
  if (auto plain = dyn_cast<PlaintextType>(type))
    shape = plain.getBatchShape();
  else
    shape = cast<CompressedPlaintextType>(type).getBatchShape();
  return llvm::all_of(shape, [](int64_t extent) { return extent == 1; });
}

// The products of a tree whose leaves are all single-use plaintext products
// of ciphertexts in one NTT/Montgomery state, with plaintexts of one scale.
std::optional<SmallVector<MultiplyPlaintextOp>> products(const Tree& tree) {
  SmallVector<MultiplyPlaintextOp> found;
  for (Value leaf : tree.leaves) {
    auto product = leaf.getDefiningOp<MultiplyPlaintextOp>();
    if (!product || !leaf.hasOneUse()) return std::nullopt;
    found.push_back(product);
  }
  MultiplyPlaintextOp first = found.front();
  auto state = cast<CiphertextType>(first.getCiphertext().getType());
  if (state.getDomain() != Domain::ntt ||
      state.getResidues() != Residues::montgomery)
    return std::nullopt;
  double scale = plaintextScale(first.getPlaintext().getType());
  for (MultiplyPlaintextOp product : found) {
    Type plaintext = product.getPlaintext().getType();
    auto packed = dyn_cast<CompressedPlaintextType>(plaintext);
    if (product.getCiphertext().getType() != state ||
        plaintextScale(plaintext) != scale || !plainBatch(plaintext) ||
        (packed && packed.getLayout() == CompressionLayout::strided_sparse))
      return std::nullopt;
  }
  return found;
}

struct Products {
  Tree tree;
  SmallVector<MultiplyPlaintextOp> terms;
};

// The locations of the sums of `tree`, root first, and of the leaf
// operations `terms` that the recovered operation replaces.
Location fused(Tree& tree, ArrayRef<Operation*> terms) {
  SmallVector<Location> locations;
  for (AddOp sum : tree.sums) locations.push_back(sum.getLoc());
  for (Operation* term : terms) locations.push_back(term->getLoc());
  return FusedLoc::get(tree.root.getContext(), locations);
}

Location fused(Tree& tree, ArrayRef<MultiplyPlaintextOp> terms) {
  SmallVector<Operation*> operations(terms.begin(), terms.end());
  return fused(tree, operations);
}

// Erase a tree whose root has no uses left.
void erase(Tree& tree) {
  for (AddOp sum : tree.sums) sum->erase();
  for (Value leaf : tree.leaves)
    if (Operation* definition = leaf.getDefiningOp();
        definition && definition->use_empty())
      definition->erase();
}

Operation* firstUse(Value value) {
  Operation* first = nullptr;
  Block* block = value.getDefiningOp()->getBlock();
  for (Operation* user : value.getUsers()) {
    Operation* ancestor = block->findAncestorOpInBlock(*user);
    if (ancestor && (!first || ancestor->isBeforeInBlock(first)))
      first = ancestor;
  }
  return first;
}

bool precedes(Value value, Operation* anchor) {
  Operation* definition = value.getDefiningOp();
  return !definition || definition->getBlock() != anchor->getBlock() ||
         definition->isBeforeInBlock(anchor);
}

// Whether `value` is available at `anchor`, possibly after moving the
// `material` or `select_batch` that defines it there; the source of a
// moved `select_batch` must precede `anchor`.
bool available(Value value, Operation* anchor, SmallVector<Operation*>& moved) {
  if (precedes(value, anchor)) return true;
  Operation* definition = value.getDefiningOp();
  if (!isa<MaterialOp, SelectBatchOp>(definition) ||
      !llvm::all_of(definition->getOperands(),
                    [&](Value operand) { return precedes(operand, anchor); }))
    return false;
  moved.push_back(definition);
  return true;
}

struct RecoverStructuredSumsPass
    : public fhelium::impl::RecoverStructuredSumsBase<
          RecoverStructuredSumsPass> {
  void runOnOperation() override {
    for (Block& block : getOperation().getBody()) {
      recoverProducts(block);
      recoverRotations(block);
    }
  }

  void recoverProducts(Block& block) {
    // Trees of one result type over the same multiset of ciphertexts, in
    // program order.
    std::map<std::vector<const void*>, size_t> index;
    SmallVector<SmallVector<Products>> clusters;
    for (Operation& op : block) {
      auto root = dyn_cast<AddOp>(op);
      if (!root || inner(root.getResult()) || root.getResult().use_empty())
        continue;
      Tree tree = collect(root);
      auto terms = products(tree);
      if (!terms) continue;
      std::vector<const void*> key;
      for (MultiplyPlaintextOp term : *terms)
        key.push_back(term.getCiphertext().getAsOpaquePointer());
      llvm::sort(key);
      key.push_back(root.getType().getAsOpaquePointer());
      auto [found, fresh] = index.try_emplace(key, clusters.size());
      if (fresh) clusters.emplace_back();
      clusters[found->second].push_back({std::move(tree), *terms});
    }
    for (SmallVector<Products>& members : clusters) {
      // The grouped operation precedes the first use of every member's sum;
      // members with an operand defined later are recovered alone.
      Operation* anchor = nullptr;
      for (Products& member : members) {
        Operation* use = firstUse(member.tree.root.getResult());
        if (!anchor || use->isBeforeInBlock(anchor)) anchor = use;
      }
      SmallVector<Products*> grouped;
      SmallVector<Operation*> moved;
      for (Products& member : members) {
        size_t mark = moved.size();
        bool placed = llvm::all_of(member.terms, [&](MultiplyPlaintextOp term) {
          return precedes(term.getCiphertext(), anchor) &&
                 available(term.getPlaintext(), anchor, moved);
        });
        if (placed) {
          grouped.push_back(&member);
        } else {
          moved.truncate(mark);
          single(member);
        }
      }
      if (grouped.size() > 1)
        for (Operation* select : moved) select->moveBefore(anchor);
      if (grouped.size() == 1)
        single(*grouped.front());
      else if (grouped.size() > 1)
        group(grouped, anchor);
    }
  }

  void single(Products& member) {
    OpBuilder builder(member.tree.root);
    SmallVector<Value> ciphertexts, plaintexts;
    for (MultiplyPlaintextOp term : member.terms) {
      ciphertexts.push_back(term.getCiphertext());
      plaintexts.push_back(term.getPlaintext());
    }
    auto sum =
        builder.create<SumPlaintextProductsOp>(fused(member.tree, member.terms),
                                               ciphertexts,
                                               plaintexts,
                                               StringAttr(),
                                               IntegerAttr(),
                                               IntegerAttr());
    if (sum.getType() != member.tree.root.getType()) {
      sum->erase();
      return;
    }
    member.tree.root.getResult().replaceAllUsesWith(sum.getResult());
    erase(member.tree);
    ++sums;
    terms += member.terms.size();
  }

  void group(ArrayRef<Products*> members, Operation* anchor) {
    // Rows follow the ciphertext order of the first member.
    SmallVector<Value> ciphertexts;
    for (MultiplyPlaintextOp term : members.front()->terms)
      ciphertexts.push_back(term.getCiphertext());
    SmallVector<Value> plaintexts;
    for (Products* member : members) {
      llvm::DenseMap<Value, SmallVector<Value, 1>> pending;
      for (MultiplyPlaintextOp term : llvm::reverse(member->terms))
        pending[term.getCiphertext()].push_back(term.getPlaintext());
      for (Value ciphertext : ciphertexts)
        plaintexts.push_back(pending[ciphertext].pop_back_val());
    }
    OpBuilder builder(anchor);
    SmallVector<Location> locations;
    for (Products* member : members)
      locations.push_back(fused(member->tree, member->terms));
    auto sum = builder.create<SumPlaintextProductsOp>(
        builder.getFusedLoc(locations),
        ciphertexts,
        plaintexts,
        StringAttr(),
        IntegerAttr(),
        builder.getI64IntegerAttr(members.size()));
    SmallVector<SelectBatchOp> selected;
    for (size_t index = 0; index < members.size(); ++index)
      selected.push_back(builder.create<SelectBatchOp>(
          locations[index], sum.getResult(), index, 0));
    if (selected.front().getType() != members.front()->tree.root.getType()) {
      for (SelectBatchOp select : selected) select->erase();
      sum->erase();
      for (Products* member : members) single(*member);
      return;
    }
    for (auto [member, select] : llvm::zip_equal(members, selected)) {
      member->tree.root.getResult().replaceAllUsesWith(select.getResult());
      erase(member->tree);
      terms += member->terms.size();
    }
    ++sums;
    ++groups;
  }

  void recoverRotations(Block& block) {
    SmallVector<Tree> trees;
    for (Operation& op : block) {
      auto root = dyn_cast<AddOp>(op);
      if (root && !inner(root.getResult()) && !root.getResult().use_empty())
        trees.push_back(collect(root));
    }
    for (Tree& tree : trees) rotations(tree);
  }

  void rotations(Tree& tree) {
    Type type = tree.root.getType();
    SmallVector<Value> sources, keys;
    SmallVector<int64_t> steps;
    SmallVector<Operation*> rotations;
    llvm::SmallPtrSet<Value, 8> rotated;
    RotateOp first;
    for (Value leaf : tree.leaves) {
      auto rotation = leaf.getDefiningOp<RotateOp>();
      if (!rotation || !leaf.hasOneUse()) {
        if (leaf.getType() != type) return;
        sources.push_back(leaf);
        steps.push_back(0);
        continue;
      }
      if (!first) first = rotation;
      auto attribute = [](RotateOp op, StringRef name) {
        return op->getAttr(name);
      };
      if (rotation.getStep() == 0 ||
          rotation.getKey().getType() != first.getKey().getType() ||
          rotation.getSource().getType() != first.getSource().getType() ||
          !rotated.insert(rotation.getSource()).second ||
          llvm::any_of(
              ArrayRef<StringRef>{
                  "output_domain", "moddown_rounding", "basis_conversion"},
              [&](StringRef name) {
                return attribute(rotation, name) != attribute(first, name);
              }))
        return;
      rotations.push_back(rotation);
      sources.push_back(rotation.getSource());
      keys.push_back(rotation.getKey());
      steps.push_back(rotation.getStep());
    }
    if (keys.size() < 2 || first.getOutputDomain() != "coefficient" ||
        first.getBasisConversion() != "exact")
      return;
    // Unrotated terms join the sources, which share one state.
    for (Value source : sources)
      if (source.getType() != type) return;
    OpBuilder builder(tree.root);
    auto sum = builder.create<RotationSumOp>(fused(tree, rotations),
                                             type,
                                             sources,
                                             keys,
                                             steps,
                                             false,
                                             first.getModdownRounding(),
                                             first.getBasisConversion());
    tree.root.getResult().replaceAllUsesWith(sum.getResult());
    erase(tree);
    ++rotationSums;
    rotationTerms += sources.size();
  }
};

}  // namespace

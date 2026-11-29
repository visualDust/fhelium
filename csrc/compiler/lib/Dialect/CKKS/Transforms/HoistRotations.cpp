// Share the key-switch decomposition among rotations of one ciphertext.
//
// Rotations of the same coefficient-domain Q ciphertext with one key layout
// and equal key-switch options become `rotate_many` groups. A group is placed
// before the first use of any of its results; operand-free definitions of its
// keys move ahead of it, other operands must already precede it.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_HOISTROTATIONS
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

using Group = SmallVector<RotateOp>;

// Rotations sharing one decomposition: source, key layout, and options and
// discardable attributes.
using Signature = std::tuple<const void*, const void*, const void*>;

}  // namespace

namespace {

bool eligible(RotateOp rotation) {
  auto type = cast<CiphertextType>(rotation.getSource().getType());
  auto key = cast<KeyType>(rotation.getKey().getType());
  return rotation.getStep() != 0 && type.getDomain() == Domain::coefficient &&
         type.getResidues() == Residues::standard &&
         type.getModulusBasis() == ModulusBasis::Q &&
         !key.getPrimeIds().empty();
}

Signature signature(RotateOp rotation) {
  Operation* op = rotation.getOperation();
  SmallVector<NamedAttribute> options;
  for (NamedAttribute attribute : op->getAttrs())
    if (attribute.getName() != "step") options.push_back(attribute);
  return {rotation.getSource().getAsOpaquePointer(),
          rotation.getKey().getType().getAsOpaquePointer(),
          DictionaryAttr::get(op->getContext(), options).getAsOpaquePointer()};
}

// The operation before which `group` is placed, or null when an operand that
// cannot move is defined after the first use of a result.
Operation* placement(ArrayRef<RotateOp> group, Block& block) {
  Operation* anchor = block.getTerminator();
  for (RotateOp rotation : group)
    for (Operation* user : rotation->getUsers()) {
      Operation* ancestor = block.findAncestorOpInBlock(*user);
      if (ancestor && ancestor->isBeforeInBlock(anchor)) anchor = ancestor;
    }
  for (RotateOp rotation : group)
    for (Value operand : rotation->getOperands()) {
      Operation* definition = operand.getDefiningOp();
      if (!definition || definition->getBlock() != &block ||
          definition->getNumOperands() == 0)
        continue;
      if (!definition->isBeforeInBlock(anchor)) return nullptr;
    }
  return anchor;
}

// Rotations per shared decomposition at which doubling the group saves less
// than 5% of the per-rotation traffic. Traffic counts input ring rows: the
// shared part reads the L active rows and lifts and transforms each of the D
// active digits to the K key rows, F = L + 5DK; each rotation reads its key
// and the digits, ModDowns a key-basis pair and finishes its result,
// r = 3DK + 4K + 6L.
int64_t trafficGroupSize(RotateOp rotation) {
  auto type = cast<CiphertextType>(rotation.getSource().getType());
  auto key = cast<KeyType>(rotation.getKey().getType());
  ArrayRef<int64_t> active = type.getChain().primeIds(type.getDepth());
  int64_t digits = 0;
  for (int64_t digit = 0; digit < key.getDigitCount(); ++digit)
    digits += llvm::any_of(key.digitPrimeIds(digit), [&](int64_t id) {
      return llvm::is_contained(active, id);
    });
  double l = active.size(), d = digits, k = key.getPrimeIds().size();
  double fixed = l + 5 * d * k, each = 3 * d * k + 4 * k + 6 * l;
  int64_t size = 1;
  while (fixed / (2 * (size * each + fixed)) >= 0.05) size *= 2;
  return size;
}

struct HoistRotationsPass
    : public fhelium::impl::HoistRotationsBase<HoistRotationsPass> {
  using HoistRotationsBase::HoistRotationsBase;

  void runOnOperation() override {
    for (Block& block : getOperation().getBody()) hoist(block);
  }

  void hoist(Block& block) {
    llvm::MapVector<Signature, SmallVector<Group>> candidates;
    for (Operation& op : block) {
      auto rotation = dyn_cast<RotateOp>(op);
      if (!rotation || !eligible(rotation)) continue;
      SmallVector<Group>& groups = candidates[signature(rotation)];
      bool joined = false;
      for (Group& group : groups) {
        Group extended(group);
        extended.push_back(rotation);
        if (placement(extended, block)) {
          group.push_back(rotation);
          joined = true;
          break;
        }
      }
      if (!joined) groups.push_back(Group{rotation});
    }
    SmallVector<Group> formed;
    for (auto& entry : candidates)
      for (Group& group : entry.second)
        if (group.size() >= 2) formed.push_back(group);
    if (formed.empty()) return;
    size_t longest = 0;
    for (Group& group : formed) longest = std::max(longest, group.size());
    int64_t size = maxGroupSize > 0
                       ? maxGroupSize.getValue()
                       : std::min<int64_t>(
                             longest, trafficGroupSize(formed.front().front()));
    if (memoryLimit > 0) {
      SmallVector<int64_t> live = liveBytes(block);
      int64_t low = 1, high = size;
      while (low < high) {
        int64_t middle = (low + high + 1) / 2;
        if (fits(formed, middle, block, live))
          low = middle;
        else
          high = middle - 1;
      }
      size = low;
    }
    if (size < 2) return;
    for (Group& group : formed)
      for (size_t start = 0; start < group.size(); start += size) {
        ArrayRef<RotateOp> chunk = ArrayRef<RotateOp>(group).slice(
            start, std::min<size_t>(size, group.size() - start));
        if (chunk.size() >= 2) rewrite(chunk, block);
      }
  }

  // Bytes of one residue row of every batched polynomial of `type`.
  int64_t rowBytes(CiphertextType type) const {
    int64_t batch = 1;
    for (int64_t extent : type.getBatchShape()) batch *= extent;
    return batch * type.getChain().getRingDimension() * residueBytes;
  }

  int64_t bytes(Type type) const {
    auto ciphertext = dyn_cast<CiphertextType>(type);
    if (!ciphertext) return 0;
    ChainAttr chain = ciphertext.getChain();
    int64_t rows =
        chain.primeIds(ciphertext.getDepth()).size() +
        (ciphertext.getModulusBasis() == ModulusBasis::QP ? chain.getPCount()
                                                          : 0);
    return ciphertext.getComponents() * rows * rowBytes(ciphertext);
  }

  // Bytes of the ciphertexts the block computes that are live at each
  // operation; arguments and operand-free definitions are resident already.
  SmallVector<int64_t> liveBytes(Block& block) const {
    llvm::DenseMap<Operation*, int64_t> positions;
    int64_t count = 0;
    for (Operation& op : block) positions[&op] = count++;
    SmallVector<int64_t> change(count + 1, 0);
    for (Operation& op : block) {
      if (op.getNumOperands() == 0) continue;
      int64_t first = positions[&op], last = first;
      for (Operation* user : op.getUsers())
        if (Operation* ancestor = block.findAncestorOpInBlock(*user))
          last = std::max(last, positions[ancestor]);
      for (Value result : op.getResults()) {
        int64_t size = bytes(result.getType());
        change[first] += size;
        change[last + 1] -= size;
      }
    }
    SmallVector<int64_t> live;
    int64_t total = 0;
    for (int64_t index = 0; index < count; ++index)
      live.push_back(total += change[index]);
    return live;
  }

  // Whether the block's live bytes stay within `memoryLimit` with every
  // chunk of `size` placed before its first use: each result is live from
  // there to its rotation's position, and the chunk's workspace (the
  // source's ModUp for every key digit and, with several digits, one
  // key-basis accumulator pair per rotation) at the placement.
  bool fits(ArrayRef<Group> groups,
            int64_t size,
            Block& block,
            ArrayRef<int64_t> live) const {
    llvm::DenseMap<Operation*, int64_t> positions;
    int64_t count = 0;
    for (Operation& op : block) positions[&op] = count++;
    SmallVector<int64_t> change(count + 1, 0);
    for (const Group& group : groups)
      for (size_t start = 0; start < group.size(); start += size) {
        ArrayRef<RotateOp> chunk = ArrayRef<RotateOp>(group).slice(
            start, std::min<size_t>(size, group.size() - start));
        if (chunk.size() < 2) continue;
        Operation* anchor = placement(chunk, block);
        if (!anchor) return false;
        int64_t position = positions[anchor];
        RotateOp first = chunk.front();
        auto key = cast<KeyType>(first.getKey().getType());
        int64_t digits = key.getDigitCount();
        int64_t pairs = digits > 1 ? chunk.size() : 1;
        int64_t workspace =
            (digits + 2 * pairs) * key.getPrimeIds().size() *
            rowBytes(cast<CiphertextType>(first.getSource().getType()));
        change[position] += workspace;
        change[position + 1] -= workspace;
        for (RotateOp rotation : chunk) {
          int64_t original = positions[rotation.getOperation()];
          if (original > position) {
            change[position] += bytes(rotation.getType());
            change[original] -= bytes(rotation.getType());
          }
        }
      }
    int64_t total = 0;
    for (int64_t index = 0; index < count; ++index) {
      total += change[index];
      if (live[index] + total > memoryLimit) return false;
    }
    return true;
  }

  void rewrite(ArrayRef<RotateOp> chunk, Block& block) {
    Operation* anchor = placement(chunk, block);
    if (!anchor) return;
    for (RotateOp rotation : chunk) {
      Operation* definition = rotation.getKey().getDefiningOp();
      if (definition && definition->getBlock() == &block &&
          !definition->isBeforeInBlock(anchor))
        definition->moveBefore(anchor);
    }
    RotateOp first = chunk.front();
    OpBuilder builder(anchor);
    OperationState state(first.getLoc(), RotateManyOp::getOperationName());
    state.addOperands(first.getSource());
    SmallVector<int64_t> steps;
    for (RotateOp rotation : chunk) {
      state.addOperands(rotation.getKey());
      state.addTypes(rotation.getType());
      steps.push_back(rotation.getStep());
    }
    for (NamedAttribute attribute : first->getAttrs())
      if (attribute.getName() != "step")
        state.addAttribute(attribute.getName(), attribute.getValue());
    state.addAttribute("steps", builder.getDenseI64ArrayAttr(steps));
    state.addAttribute("use_hoisting", builder.getBoolAttr(true));
    Operation* hoisted = builder.create(state);
    for (auto [index, rotation] : llvm::enumerate(chunk)) {
      RotateOp erased = rotation;
      erased.getResult().replaceAllUsesWith(hoisted->getResult(index));
      erased->erase();
    }
    ++groups;
    rotations += chunk.size();
  }
};

}  // namespace

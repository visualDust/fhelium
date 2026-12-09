// Share the key-switch decomposition among rotations of one ciphertext.
//
// Rotations of the same coefficient-domain Q ciphertext with one key layout
// and equal key-switch options become `rotate_many` groups. A group is placed
// before the first use of any of its results; operand-free definitions of its
// keys move ahead of it, other operands must already precede it. The group
// size minimizes the estimated seconds of the rotations, separate or hoisted
// in groups of that size, plus the memory price times the workspace; the
// registered cost provider (Cost/Graph.h) supplies the work of each choice as
// it executes.

#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"

#include "fhelium-compiler/Cost/Graph.h"
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include <limits>
#include <set>
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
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
    if (attribute.getName() != "step" &&
        !attribute.getName().getValue().starts_with("fhelium.strategy."))
      options.push_back(attribute);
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

// The rotate_many operation of `chunk` before `anchor`.
Operation* createHoisted(ArrayRef<RotateOp> chunk, Operation* anchor) {
  RotateOp first = chunk.front();
  OpBuilder builder(anchor);
  SmallVector<Location> locations;
  for (RotateOp rotation : chunk) locations.push_back(rotation.getLoc());
  OperationState state(builder.getFusedLoc(locations),
                       RotateManyOp::getOperationName());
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
  return builder.create(state);
}

// Estimated seconds and workspace bytes of the first `size` rotations of
// `group`: the rotation alone for size 1, else their rotate_many, each as
// lowered and executed alone (Cost/Graph.h). Without a registered provider,
// 1/size seconds, which prefers the largest groups.
std::pair<double, double> groupCost(ArrayRef<RotateOp> group, int64_t size) {
  cost::Provider* provider = cost::provider(group.front()->getContext());
  if (!provider || !provider->pricing().calibrated) return {1.0 / size, 0.0};
  if (size == 1) {
    cost::OperationCost found = cost::estimate(group.front(), *provider);
    return {found.seconds, static_cast<double>(found.workspace)};
  }
  Operation* hoisted = createHoisted(
      group.take_front(size), group.front()->getBlock()->getTerminator());
  cost::OperationCost found = cost::estimate(hoisted, *provider);
  hoisted->erase();
  return {found.seconds, static_cast<double>(found.workspace)};
}

struct HoistRotationsPass
    : public fhelium::impl::HoistRotationsBase<HoistRotationsPass> {
  using HoistRotationsBase::HoistRotationsBase;

  Parameters parameters;

  void runOnOperation() override {
    parameters = parametersOf(getOperation().getOperation());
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
    int64_t limit = maxGroupSize > 0
                        ? std::min<int64_t>(maxGroupSize.getValue(), longest)
                        : longest;
    SmallVector<int64_t> live = liveBytes(block);
    int64_t budget = memoryLimit > 0 ? memoryLimit.getValue()
                                     : deviceMemoryLimit(getOperation(), 0.9);
    int64_t available = budget > 0 ? budget - residentBytes(block)
                                   : std::numeric_limits<int64_t>::max();
    double memoryPrice = 0;
    if (auto module = getOperation()->getParentOfType<ModuleOp>())
      if (auto attr =
              module->getAttrOfType<FloatAttr>("fhelium.strategy.memory_price"))
        memoryPrice = attr.getValueAsDouble();
    std::set<int64_t> sizes{1, limit};
    if (maxGroupSize <= 0)
      for (int64_t candidate = 2; candidate < limit; candidate *= 2)
        sizes.insert(candidate);
    int64_t size = 1;
    double minimum = std::numeric_limits<double>::infinity();
    for (int64_t candidate : sizes) {
      if (candidate > 1 && !fits(formed, candidate, block, live, available))
        continue;
      double seconds = 0, workspace = 0;
      for (Group& group : formed) {
        auto full = groupCost(group, candidate);
        seconds += (group.size() / candidate) * full.first;
        workspace = std::max(workspace, full.second);
        if (int64_t remainder = group.size() % candidate) {
          auto rest = groupCost(group, remainder);
          seconds += rest.first;
          workspace = std::max(workspace, rest.second);
        }
      }
      double score = seconds + memoryPrice * workspace;
      if (score < minimum) {
        minimum = score;
        size = candidate;
      }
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
    return batch * parameters.ringDimension() * residueBytes;
  }

  int64_t bytes(Type type) const {
    auto ciphertext = dyn_cast<CiphertextType>(type);
    if (!ciphertext) return 0;
    int64_t rows =
        parameters.rows(ciphertext.getPrimeIds(), ciphertext.getModulusBasis());
    return ciphertext.getComponents() * rows * rowBytes(ciphertext);
  }

  // Bytes of a value the block reads without computing it: a ciphertext,
  // a plaintext, or a key-switching key.
  int64_t residentBytes(Type type) const {
    return valueBytes(type, residueBytes, parameters);
  }

  // Bytes of the block's arguments and of the distinct materials it reads,
  // which stay resident while it runs.
  int64_t residentBytes(Block& block) const {
    int64_t total = 0;
    for (BlockArgument argument : block.getArguments())
      total += residentBytes(argument.getType());
    llvm::StringSet<> symbols;
    for (Operation& op : block)
      if (auto material = dyn_cast<MaterialOp>(op))
        if (symbols.insert(material.getSymbol()).second)
          total += residentBytes(material.getType());
    return total;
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

  // Whether the block's live bytes stay within `available` with every
  // chunk of `size` placed before its first use: each result is live from
  // there to its rotation's position, and the chunk's workspace (the
  // source's ModUp for every key digit and, with several digits, one
  // key-basis accumulator pair per rotation) at the placement.
  bool fits(ArrayRef<Group> groups,
            int64_t size,
            Block& block,
            ArrayRef<int64_t> live,
            int64_t available) const {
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
      if (live[index] + total > available) return false;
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
    Operation* hoisted = createHoisted(chunk, anchor);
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

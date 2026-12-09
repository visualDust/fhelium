#include "fhelium-compiler/Cost/Graph.h"

#include "fhelium-compiler/Cost/Fusion.h"

#include "fhelium-compiler/Analysis/LinkPlan.h"
#include "fhelium-compiler/Cost/Placement.h"
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>

#include "llvm/ADT/SetVector.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/xxhash.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/SymbolTable.h"

using namespace mlir;

namespace fhelium::cost {

// The cost of `op` from the graph of its isolated module.
static OperationCost evaluateAlone(Operation* op, Provider& provider);

namespace {

// The registered provider of each context and whether the context ran
// passes on multiple threads before.
std::map<MLIRContext*, std::pair<std::shared_ptr<Provider>, bool>> registered;
std::mutex registeredLock;

// Arena placement alignment of Runner schedules.
constexpr int64_t kArenaAlignment = 256;
// Addresses of the arena and of the other storage of a function graph.
constexpr int64_t kArenaBase = int64_t{1} << 40;
constexpr int64_t kStorageBase = int64_t{1} << 44;

bool isRoot(Operation* op) {
  return op != nullptr && isa<ckks::MaterialOp, rns::TableOp>(op);
}

// Binary form of operation work in cache files.
template <typename T>
void put(std::ostream& out, const std::vector<T>& values) {
  const uint64_t size = values.size();
  out.write(reinterpret_cast<const char*>(&size), sizeof(size));
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(size * sizeof(T)));
}

void put(std::ostream& out, const std::string& text) {
  const uint64_t size = text.size();
  out.write(reinterpret_cast<const char*>(&size), sizeof(size));
  out.write(text.data(), static_cast<std::streamsize>(size));
}

template <typename T>
bool get(std::istream& in, std::vector<T>& values) {
  uint64_t size = 0;
  if (!in.read(reinterpret_cast<char*>(&size), sizeof(size))) return false;
  values.resize(size);
  return static_cast<bool>(
      in.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(size * sizeof(T))));
}

bool get(std::istream& in, std::string& text) {
  uint64_t size = 0;
  if (!in.read(reinterpret_cast<char*>(&size), sizeof(size))) return false;
  text.resize(size);
  return static_cast<bool>(
      in.read(text.data(), static_cast<std::streamsize>(size)));
}

// Visits the columns of a work graph in file order.
template <typename Graph, typename F>
void columns(Graph& g, F&& f) {
  f(g.kind);
  f(g.kernel);
  f(g.variant);
  f(g.blocks);
  f(g.threads);
  f(g.shared_bytes);
  f(g.registers);
  f(g.modmul32);
  f(g.modmul64);
  f(g.other_ops);
  f(g.instructions);
  f(g.access_end);
  f(g.role);
  f(g.value);
  f(g.address);
  f(g.read);
  f(g.write);
  f(g.sectors);
  f(g.requests);
  f(g.allocation_bytes);
}

constexpr uint64_t kFileVersion = 2;

void save(const std::filesystem::path& path, const OperationWork& work) {
  std::filesystem::create_directories(path.parent_path());
  auto temporary = path;
  temporary += "." + std::to_string(reinterpret_cast<uintptr_t>(&work));
  {
    std::ofstream out(temporary, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&kFileVersion),
              sizeof(kFileVersion));
    const uint64_t count = work.graph.strings.size();
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (const std::string& text : work.graph.strings) put(out, text);
    columns(work.graph, [&](const auto& column) { put(out, column); });
    const uint64_t slots = work.slots.size();
    out.write(reinterpret_cast<const char*>(&slots), sizeof(slots));
    for (const Slot& slot : work.slots) {
      put(out,
          std::vector<int64_t>{slot.kind,
                               slot.index,
                               slot.part,
                               slot.bytes,
                               slot.start,
                               slot.end});
      put(out, slot.token);
    }
  }
  std::filesystem::rename(temporary, path);
}

bool load(const std::filesystem::path& path, OperationWork& work) {
  std::ifstream in(path, std::ios::binary);
  uint64_t version = 0, count = 0;
  if (!in.read(reinterpret_cast<char*>(&version), sizeof(version)) ||
      version != kFileVersion ||
      !in.read(reinterpret_cast<char*>(&count), sizeof(count)))
    return false;
  work.graph.strings.resize(count);
  for (std::string& text : work.graph.strings)
    if (!get(in, text)) return false;
  bool ok = true;
  columns(work.graph, [&](auto& column) { ok = ok && get(in, column); });
  uint64_t slots = 0;
  if (!ok || !in.read(reinterpret_cast<char*>(&slots), sizeof(slots)))
    return false;
  work.slots.resize(slots);
  for (Slot& slot : work.slots) {
    std::vector<int64_t> fields;
    if (!get(in, fields) || fields.size() != 6 || !get(in, slot.token))
      return false;
    slot.kind = static_cast<Slot::Kind>(fields[0]);
    slot.index = fields[1];
    slot.part = fields[2];
    slot.bytes = fields[3];
    slot.start = fields[4];
    slot.end = fields[5];
  }
  return true;
}

class CachedProvider final : public Provider {
 public:
  CachedProvider(std::function<OperationWork(MlirModule)> lower,
                 Pricing pricing,
                 std::string identity,
                 std::string directory)
      : lower_(std::move(lower)),
        pricing_(std::move(pricing)),
        identity_(std::move(identity)),
        directory_(std::move(directory)) {}

  // Lookups modify the caches only after `lower` returns, so that an error it
  // raises leaves them unchanged.
  const OperationWork& work(Operation* op) override {
    if (auto fused = dyn_cast<rns::FusedOp>(op)) {
      // The generated kernels of the region (Fusion.h).
      Block& body = fused.getBody().front();
      std::vector<Operation*> ops;
      for (Operation& inner : body.without_terminator()) ops.push_back(&inner);
      std::vector<Value> inputs(body.args_begin(), body.args_end());
      std::vector<Value> outputs(body.getTerminator()->operand_begin(),
                                 body.getTerminator()->operand_end());
      // By the region's text: equal regions share their work.
      std::string text;
      {
        llvm::raw_string_ostream stream(text);
        op->print(stream, OpPrintingFlags().printGenericOpForm());
      }
      auto& found = fused_[std::move(text)];
      if (!found)
        found = std::make_unique<OperationWork>(
            regionWork(
                ops, inputs, outputs, pricing_, fused.getMontgomerySites())
                .work);
      return *found;
    }
    std::vector<const void*> key = signature(op);
    if (auto found = bySignature_.find(key); found != bySignature_.end()) {
      ++statistics_.signatures;
      return *found->second;
    }
    MlirModule module = isolate(op);
    std::string text = identity_;
    text.push_back('\n');
    {
      llvm::raw_string_ostream stream(text);
      unwrap(mlirModuleGetOperation(module))
          ->print(stream, OpPrintingFlags().printGenericOpForm());
    }
    if (const OperationWork* found = processed(text)) {
      ++statistics_.process;
      mlirModuleDestroy(module);
      return *(bySignature_[std::move(key)] = found);
    }
    auto work = std::make_unique<OperationWork>();
    std::filesystem::path path;
    if (!directory_.empty()) {
      char name[24];
      std::snprintf(name,
                    sizeof(name),
                    "%016llx.work",
                    static_cast<unsigned long long>(llvm::xxh3_64bits(text)));
      path = std::filesystem::path(directory_) / name;
    }
    if (!path.empty() && load(path, *work)) {
      ++statistics_.disk;
      mlirModuleDestroy(module);
    } else {
      const auto start = std::chrono::steady_clock::now();
      *work = lower_(module);
      statistics_.lower_seconds += std::chrono::duration<double>(
                                       std::chrono::steady_clock::now() - start)
                                       .count();
      ++statistics_.lowered;
      if (!path.empty()) save(path, *work);
    }
    return *(bySignature_[std::move(key)] =
                 store(std::move(text), std::move(work)));
  }

  OperationCost cost(Operation* op) override {
    std::vector<const void*> key = signature(op);
    if (auto found = costs_.find(key); found != costs_.end())
      return found->second;
    OperationCost found = evaluateAlone(op, *this);
    costs_.emplace(std::move(key), found);
    return found;
  }

  const Pricing& pricing() const override { return pricing_; }

  ProviderStatistics statistics_;

 private:
  // Works of the process by isolated text, shared by the providers of
  // contexts that run passes on different threads. Lowering a missing work
  // runs outside the lock, since it acquires the GIL.
  static std::unordered_map<std::string, std::unique_ptr<OperationWork>>
      process_;
  static std::mutex processLock_;

  static const OperationWork* processed(const std::string& text) {
    std::lock_guard lock(processLock_);
    auto found = process_.find(text);
    return found == process_.end() ? nullptr : found->second.get();
  }

  static const OperationWork* store(std::string text,
                                    std::unique_ptr<OperationWork> work) {
    std::lock_guard lock(processLock_);
    // A work stored meanwhile by another thread is equal; keep the first.
    return process_.try_emplace(std::move(text), std::move(work))
        .first->second.get();
  }

  std::function<OperationWork(MlirModule)> lower_;
  Pricing pricing_;
  std::string identity_;
  std::string directory_;
  std::map<std::vector<const void*>, const OperationWork*> bySignature_;
  std::map<std::vector<const void*>, OperationCost> costs_;
  std::unordered_map<std::string, std::unique_ptr<OperationWork>> fused_;
};

std::unordered_map<std::string, std::unique_ptr<OperationWork>>
    CachedProvider::process_;
std::mutex CachedProvider::processLock_;

}  // namespace

std::shared_ptr<Provider> cachedProvider(
    std::function<OperationWork(MlirModule)> lower,
    Pricing pricing,
    std::string identity,
    std::string directory) {
  return std::make_shared<CachedProvider>(std::move(lower),
                                          std::move(pricing),
                                          std::move(identity),
                                          std::move(directory));
}

ProviderStatistics statistics(const Provider& provider) {
  return static_cast<const CachedProvider&>(provider).statistics_;
}

void setProvider(MlirContext wrapped, std::shared_ptr<Provider> provider) {
  MLIRContext* context = unwrap(wrapped);
  std::lock_guard lock(registeredLock);
  auto found = registered.find(context);
  if (!provider) {
    if (found == registered.end()) return;
    if (found->second.second) context->enableMultithreading();
    registered.erase(found);
    return;
  }
  if (found == registered.end()) {
    found = registered
                .emplace(context,
                         std::pair{nullptr, context->isMultithreadingEnabled()})
                .first;
    context->disableMultithreading();
  }
  found->second.first = std::move(provider);
}

Provider* provider(MLIRContext* context) {
  std::lock_guard lock(registeredLock);
  auto found = registered.find(context);
  return found == registered.end() ? nullptr : found->second.first.get();
}

std::vector<const void*> signature(Operation* op) {
  std::vector<const void*> key = loweringKey(*op);
  for (Value operand : op->getOperands()) {
    Operation* root = operand.getDefiningOp();
    if (!isRoot(root)) {
      key.push_back(nullptr);
      continue;
    }
    key.push_back(root->getName().getAsOpaquePointer());
    key.push_back(root->getPropertiesAsAttribute().getAsOpaquePointer());
    key.push_back(root->getDiscardableAttrDictionary().getAsOpaquePointer());
    key.push_back(operand.getType().getAsOpaquePointer());
  }
  return key;
}

MlirModule isolate(Operation* op) {
  Location location = UnknownLoc::get(op->getContext());
  ModuleOp module = ModuleOp::create(location);
  SmallVector<Value> arguments;
  llvm::SetVector<Operation*> roots;
  for (Value operand : op->getOperands()) {
    if (isRoot(operand.getDefiningOp()))
      roots.insert(operand.getDefiningOp());
    else if (!llvm::is_contained(arguments, operand))
      arguments.push_back(operand);
  }
  SmallVector<Type> inputs;
  for (Value argument : arguments) inputs.push_back(argument.getType());
  OpBuilder builder(module.getBodyRegion());
  auto function = builder.create<func::FuncOp>(
      location, "entry", builder.getFunctionType(inputs, op->getResultTypes()));
  Block* block = function.addEntryBlock();
  IRMapping mapping;
  for (auto [argument, value] : llvm::zip(block->getArguments(), arguments))
    mapping.map(value, argument);
  builder.setInsertionPointToEnd(block);
  for (Operation* root : roots) builder.clone(*root, mapping);
  Operation* clone = builder.clone(*op, mapping);
  builder.create<func::ReturnOp>(location, clone->getResults());
  ModuleOp source = op->getParentOfType<ModuleOp>();
  // The prime pool and chain that the operation's types refer to.
  for (StringRef name : {"fhelium_ckks.primes", "fhelium_ckks.chain"})
    if (Attribute value = source ? source->getAttr(name) : Attribute())
      module->setAttr(name, value);
  llvm::SetVector<Operation*> symbols;
  SmallVector<Operation*> pending{op};
  while (source && !pending.empty()) {
    pending.pop_back_val()->walk([&](Operation* nested) {
      nested->getAttrDictionary().walk([&](SymbolRefAttr reference) {
        Operation* found =
            SymbolTable::lookupSymbolIn(source, reference.getRootReference());
        if (found && symbols.insert(found)) pending.push_back(found);
      });
    });
  }
  builder.setInsertionPointToEnd(module.getBody());
  for (Operation* symbol : symbols) builder.clone(*symbol);
  return wrap(module);
}

namespace {

// One operation of a joined graph: its work, the value of each of its slots,
// or -1 for a value of its own such as a workspace, the byte offset of each
// slot in its value, and the operation's index.
struct Call {
  const OperationWork* work = nullptr;
  std::vector<int64_t> values;
  std::vector<int64_t> offsets;
  int64_t operation = 0;
};

// Joins the work of `calls` in order. Value v has storage `storage[v]` and
// `bytes[v]` bytes, or for 0 the largest extent of its slots; arena results
// and workspaces are placed as Runner schedule planning places arena buffers,
// by node lifetime. Nodes depend on their predecessor.
FunctionGraph assemble(const std::vector<Call>& calls,
                       const std::vector<Storage>& storage,
                       const std::vector<int64_t>& bytes) {
  FunctionGraph out;
  WorkGraph& g = out.graph;
  std::unordered_map<std::string, int64_t> strings;
  auto intern = [&](const std::string& text) {
    auto [found, inserted] = strings.try_emplace(text, g.strings.size());
    if (inserted) g.strings.push_back(text);
    return found->second;
  };
  struct Stored {
    int64_t bytes = 0;
    Storage storage = Storage::arena;
    int64_t first = -1;
    int64_t last = -1;
  };
  std::vector<Stored> values(storage.size());
  for (size_t value = 0; value < storage.size(); ++value)
    values[value] = {bytes[value], storage[value]};
  std::vector<int64_t> offsets;
  for (const Call& call : calls) {
    const OperationWork& work = *call.work;
    const WorkGraph& w = work.graph;
    const int64_t base = static_cast<int64_t>(g.size());
    std::vector<int64_t> slotValue;
    for (size_t index = 0; index < work.slots.size(); ++index) {
      const Slot& slot = work.slots[index];
      int64_t value = call.values[index];
      if (value < 0) {
        value = static_cast<int64_t>(values.size());
        values.push_back({0,
                          Storage::arena,
                          base + slot.start,
                          base + std::max(slot.start, slot.end - 1)});
      }
      if (value >= static_cast<int64_t>(storage.size()) || bytes[value] == 0)
        values[value].bytes =
            std::max(values[value].bytes, call.offsets[index] + slot.bytes);
      slotValue.push_back(value);
    }
    const int64_t accessBase = static_cast<int64_t>(g.role.size());
    for (size_t node = 0; node < w.size(); ++node) {
      g.kind.push_back(w.kind[node]);
      g.kernel.push_back(w.kernel[node] >= 0 ? intern(w.strings[w.kernel[node]])
                                             : -1);
      g.variant.push_back(
          w.variant[node] >= 0 ? intern(w.strings[w.variant[node]]) : -1);
      g.blocks.push_back(w.blocks[node]);
      g.threads.push_back(w.threads[node]);
      g.shared_bytes.push_back(w.shared_bytes[node]);
      g.registers.push_back(w.registers[node]);
      g.modmul32.push_back(w.modmul32[node]);
      g.modmul64.push_back(w.modmul64[node]);
      g.other_ops.push_back(w.other_ops[node]);
      g.instructions.push_back(w.instructions[node]);
      g.access_end.push_back(accessBase + w.access_end[node]);
      out.operation.push_back(call.operation);
      const int64_t begin = node ? w.access_end[node - 1] : 0;
      const int64_t at = base + static_cast<int64_t>(node);
      for (int64_t access = begin; access < w.access_end[node]; ++access) {
        const int64_t slot = w.value[access];
        const int64_t value = slot >= 0 ? slotValue[slot] : -1;
        g.role.push_back(w.role[access]);
        g.value.push_back(value);
        g.read.push_back(w.read[access]);
        g.write.push_back(w.write[access]);
        g.sectors.push_back(w.sectors[access]);
        g.requests.push_back(w.requests[access]);
        g.allocation_bytes.push_back(w.allocation_bytes[access]);
        offsets.push_back(w.address[access] +
                          (slot >= 0 ? call.offsets[slot] : 0));
        if (value < 0) continue;
        Stored& stored = values[value];
        stored.first = stored.first < 0 ? at : std::min(stored.first, at);
        stored.last = std::max(stored.last, at);
      }
    }
    // The Runner allocates the results of an operation as it starts and
    // releases its operands as it ends.
    const int64_t end = static_cast<int64_t>(g.size()) - 1;
    for (size_t slot = 0; slot < work.slots.size(); ++slot) {
      Stored& stored = values[slotValue[slot]];
      if (work.slots[slot].kind == Slot::workspace || stored.last < base)
        continue;
      if (work.slots[slot].kind == Slot::result)
        stored.first = std::min(stored.first, base);
      stored.last = std::max(stored.last, end);
    }
  }
  const int64_t n = static_cast<int64_t>(g.size());
  // Arena values by node lifetime; the others in storage of their own.
  std::vector<int64_t> arena, sizes, first, last;
  for (size_t value = 0; value < values.size(); ++value)
    if (values[value].storage == Storage::arena && values[value].first >= 0) {
      arena.push_back(static_cast<int64_t>(value));
      sizes.push_back(values[value].bytes);
      first.push_back(values[value].first);
      last.push_back(values[value].last);
    }
  std::vector<int64_t> placed =
      place(sizes, first, last, std::max<int64_t>(n, 1), kArenaAlignment);
  std::vector<int64_t> address(values.size(), 0);
  for (size_t i = 0; i < arena.size(); ++i) {
    address[arena[i]] = kArenaBase + placed[i];
    out.arena_bytes = std::max(out.arena_bytes, placed[i] + sizes[i]);
  }
  int64_t next = kStorageBase;
  for (size_t value = 0; value < values.size(); ++value) {
    if (values[value].storage == Storage::arena) continue;
    address[value] = next;
    next += (values[value].bytes + kPageBytes - 1) / kPageBytes * kPageBytes +
            kPageBytes;
  }
  for (size_t access = 0; access < g.value.size(); ++access) {
    int64_t value = g.value[access];
    g.address.push_back(value >= 0 ? address[value] + offsets[access] : 0);
    if (value >= 0) g.allocation_bytes[access] = values[value].bytes;
  }
  for (const Stored& stored : values) {
    bool before =
        stored.storage == Storage::input || stored.storage == Storage::resident;
    if (stored.first < 0 && !before) continue;
    g.life_bytes.push_back(stored.bytes);
    g.life_start.push_back(before ? 0 : stored.first);
    g.life_end.push_back(stored.storage == Storage::arena ? stored.last + 1
                                                          : n);
    g.life_storage.push_back(static_cast<int8_t>(stored.storage));
  }
  for (int64_t node = 1; node < n; ++node) {
    g.edge_from.push_back(node - 1);
    g.edge_to.push_back(node);
  }
  return out;
}

}  // namespace

FunctionGraph build(Operation* function,
                    Provider& provider,
                    const Constants& constants) {
  LinkPlan plan = buildLinkPlan(cast<func::FuncOp>(function));
  std::vector<Storage> storage;
  std::vector<int64_t> bytes;
  std::unordered_map<std::string, int64_t> byStorage;
  std::map<std::pair<int64_t, int64_t>, int64_t> byId;
  std::unordered_map<std::string, int64_t> byToken;
  // Results that are another value or a range of it at a byte offset.
  std::unordered_map<int64_t, std::pair<int64_t, int64_t>> aliasOf;
  std::set<int64_t> outputs(plan.outputs.begin(), plan.outputs.end());
  const int64_t rootEnd =
      plan.arguments + static_cast<int64_t>(plan.roots.size());
  auto valueOf = [&](int64_t id, int64_t part, int64_t& offset) {
    for (auto found = aliasOf.find(id); found != aliasOf.end();
         found = aliasOf.find(id)) {
      id = found->second.first;
      offset += found->second.second;
    }
    auto [found, inserted] = byId.try_emplace({id, part}, storage.size());
    if (inserted) {
      storage.push_back(id < plan.arguments ? Storage::input
                        : id < rootEnd      ? Storage::resident
                        : outputs.count(id) ? Storage::output
                                            : Storage::arena);
      bytes.push_back(0);
    }
    return found->second;
  };
  std::vector<Call> calls;
  size_t position = 0;
  int64_t call = 0;
  while (position < plan.calls.size()) {
    ++position;
    int64_t operandCount = plan.calls[position++];
    const int64_t* operands = &plan.calls[position];
    position += operandCount;
    int64_t resultCount = plan.calls[position++];
    const int64_t* results = &plan.calls[position];
    position += resultCount;
    Operation* op = plan.operations[call++];
    if (isa<rns::AliasOp>(op)) {
      aliasOf[results[0]] = {operands[0], 0};
      continue;
    }
    Call joined{&provider.work(op), {}, {}, call - 1};
    for (const Slot& slot : joined.work->slots)
      if (slot.kind == Slot::view)
        aliasOf[results[slot.index]] = {operands[slot.part], slot.start};
    for (const Slot& slot : joined.work->slots) {
      int64_t value = -1;
      int64_t offset = 0;
      if (slot.kind == Slot::operand) {
        value = valueOf(operands[slot.index], slot.part, offset);
      } else if (slot.kind == Slot::result) {
        value = valueOf(results[slot.index], 0, offset);
      } else if (slot.kind == Slot::view) {
        value = valueOf(results[slot.index], 0, offset);
      } else if (slot.kind == Slot::constant) {
        std::optional<Constant> known;
        if (constants) known = constants(slot.token);
        auto [found, inserted] =
            known ? byStorage.try_emplace(known->storage, storage.size())
                  : byToken.try_emplace(slot.token, storage.size());
        if (inserted) {
          storage.push_back(Storage::resident);
          bytes.push_back(known ? known->bytes : 0);
        }
        value = found->second;
        if (known) offset = known->offset;
      }
      joined.values.push_back(value);
      joined.offsets.push_back(offset);
    }
    calls.push_back(std::move(joined));
  }
  return assemble(calls, storage, bytes);
}

FunctionGraph build(MlirOperation function,
                    Provider& provider,
                    const Constants& constants) {
  return build(unwrap(function), provider, constants);
}

OperationCost estimate(Operation* op, Provider& provider) {
  return provider.cost(op);
}

OperationCost evaluateAlone(Operation* op, Provider& provider) {
  MlirModule module = isolate(op);
  Operation* function = &unwrap(module).getBody()->front();
  FunctionGraph graph = build(function, provider);
  mlirModuleDestroy(module);
  Estimate estimate =
      evaluate(graph.graph, provider.pricing().prices, Options{});
  OperationCost cost;
  for (double seconds : estimate.seconds) cost.seconds += seconds;
  cost.workspace = graph.arena_bytes;
  return cost;
}

OperationCost estimate(MlirOperation op, Provider& provider) {
  return estimate(unwrap(op), provider);
}

}  // namespace fhelium::cost

#include "fhelium-compiler/Cost/Fusion.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/NTT/IR/NTTDialect.h"
#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"
#include "fhelium/fusion_plan.h"

#include <map>
#include <set>

#include "llvm/ADT/DenseMap.h"

using namespace mlir;
using namespace fhelium::ckks;

namespace fhelium::cost {

namespace {

DictionaryAttr tableOf(Value value) {
  // In the body of a fused operation, the operand that an argument binds.
  if (auto argument = dyn_cast<BlockArgument>(value))
    if (auto fused = dyn_cast<rns::FusedOp>(argument.getOwner()->getParentOp()))
      value = fused->getOperand(argument.getArgNumber());
  if (auto table = value.getDefiningOp<rns::TableOp>())
    return table.getDescription();
  return {};
}

StringRef kindOf(Value value) {
  if (DictionaryAttr d = tableOf(value))
    if (auto kind = d.getAs<StringAttr>("kind")) return kind.getValue();
  return {};
}

// Whether the key rows of the digit's active Q primes are consecutive, which
// lets generated code read them as one slice.
bool contiguousKeyRows(Operation* product) {
  auto digit = cast<CiphertextType>(product->getOperand(0).getType());
  auto key = cast<KeyType>(product->getOperand(1).getType());
  ArrayRef<int64_t> rows = key.getPrimeIds();
  int64_t previous = -1;
  for (int64_t id : digit.getPrimeIds()) {
    const int64_t* found = llvm::find(rows, id);
    if (found == rows.end()) return false;
    int64_t row = found - rows.begin();
    if (previous >= 0 && row != previous + 1) return false;
    previous = row;
  }
  return true;
}

access::Facts factsOf(Operation* op) {
  access::Facts facts;
  if (auto component = op->getAttrOfType<IntegerAttr>("component"))
    facts.component = component.getInt();
  if (auto reuse = op->getAttrOfType<IntegerAttr>("reuse_start"))
    facts.reuse_start = reuse.getInt();
  if (auto domain = op->getAttrOfType<StringAttr>("polynomial_domain"))
    facts.polynomial_domain = domain.getValue().str();
  for (Value operand : op->getOperands())
    if (auto p = dyn_cast<CompressedPlaintextType>(operand.getType()))
      facts.compression_layout =
          stringifyCompressionLayout(p.getLayout()).str();
  if (isa<rns::KeySwitchDigitProductOp>(op))
    facts.key_rows_consecutive = contiguousKeyRows(op);
  return facts;
}

// One IR value as region values: a strided-sparse compressed plaintext is
// stored as its values and its per-row implicit values, an NTT operand table
// as the per-row constants and the twiddle table.
struct Part {
  int32_t id;
  int64_t offset;
  Role role;
};

class Converter {
 public:
  Converter(const Pricing& pricing) : pricing_(pricing) {}

  fusion::Region region;
  // Region values by IR value, the slot (input or output position, -1 for
  // others), byte offset and role of every region value, and its bytes.
  llvm::DenseMap<Value, SmallVector<Part, 2>> parts;
  std::vector<int64_t> bytes;
  std::vector<int64_t> slot;
  std::vector<int64_t> offset;
  std::vector<Role> role;

  // The region value of a ciphertext or plaintext type; nullopt for keys and
  // tables.
  std::optional<fusion::Value> valueOf(Type type) const {
    if (auto c = dyn_cast<CiphertextType>(type))
      return fusion::Value{
          c.getComponents() > 1 ? c.getComponents() : 0,
          std::vector<int64_t>(c.getBatchShape().begin(),
                               c.getBatchShape().end()),
          parameters_.rows(c.getPrimeIds(), c.getModulusBasis()),
          parameters_.ringDimension()};
    if (auto p = dyn_cast<PlaintextType>(type))
      return fusion::Value{
          0,
          std::vector<int64_t>(p.getBatchShape().begin(),
                               p.getBatchShape().end()),
          parameters_.rows(p.getPrimeIds(), p.getModulusBasis()),
          parameters_.ringDimension()};
    if (auto p = dyn_cast<CompressedPlaintextType>(type))
      return fusion::Value{
          0,
          std::vector<int64_t>(p.getBatchShape().begin(),
                               p.getBatchShape().end()),
          parameters_.rows(p.getPrimeIds(), p.getModulusBasis()),
          p.getUniqueCount()};
    return std::nullopt;
  }

  int32_t add(fusion::Value value, int64_t size, Role r) {
    region.values.push_back(std::move(value));
    bytes.push_back(size);
    slot.push_back(-1);
    offset.push_back(0);
    role.push_back(r);
    return static_cast<int32_t>(region.values.size()) - 1;
  }

  // Region values of an input; `user` gives the rows of a key digit.
  SmallVector<Part, 2> input(Value value, Operation* user) {
    if (!parameters_) parameters_ = parametersOf(value);
    const int64_t rb = pricing_.residue_bytes;
    SmallVector<Part, 2> out;
    if (auto v = valueOf(value.getType())) {
      bool ciphertext = isa<CiphertextType>(value.getType());
      Role r = ciphertext ? Role::ciphertext : Role::plaintext;
      auto compressed = dyn_cast<CompressedPlaintextType>(value.getType());
      out.push_back({add(*v, v->count() * rb, r), 0, r});
      if (compressed &&
          compressed.getLayout() == CompressionLayout::strided_sparse) {
        fusion::Value implicit = *v;
        implicit.n = 1;
        out.push_back(
            {add(implicit, implicit.count() * rb, r), v->count() * rb, r});
      }
      return out;
    }
    if (isa<KeyType>(value.getType())) {
      auto digit = cast<CiphertextType>(user->getOperand(0).getType());
      fusion::Value key{
          2,
          {},
          parameters_.rows(digit.getPrimeIds(), digit.getModulusBasis()),
          parameters_.ringDimension()};
      out.push_back({add(key, key.count() * rb, Role::key), 0, Role::key});
      return out;
    }
    // Tables.
    int64_t rows = 0, n = 0;
    if (auto c = dyn_cast<CiphertextType>(user->getOperand(0).getType())) {
      rows = parameters_.rows(c.getPrimeIds(), c.getModulusBasis());
      n = parameters_.ringDimension();
    }
    StringRef kind = kindOf(value);
    int64_t basis = -1;
    if (DictionaryAttr d = tableOf(value))
      if (Attribute ids = d.get("prime_ids"))
        basis = bases_.try_emplace(ids.getAsOpaquePointer(), bases_.size())
                    .first->second;
    fusion::Value table{0, {}, rows, n, basis};
    if (kind == "rns_parameters" || kind == "ntt_operands") {
      int64_t constants = 8 * rows * rb;
      out.push_back({add(table, constants, Role::table), 0, Role::table});
      if (kind == "ntt_operands") {
        fusion::Value twiddles{0, {}, rows, n};
        out.push_back({add(twiddles, rows * n * rb, Role::table),
                       constants,
                       Role::table});
      }
      return out;
    }
    // Index tables of a coefficient permutation.
    fusion::Value index{0, {}, 1, n};
    out.push_back({add(index, n * 4, Role::table), 0, Role::table});
    return out;
  }

  void operation(Operation* op) {
    if (!parameters_) parameters_ = parametersOf(op);
    fusion::Operation converted;
    converted.name = op->getName().getStringRef().str();
    converted.facts = factsOf(op);
    converted.ntt_backend = pricing_.ntt_backend;
    for (Value operand : op->getOperands()) {
      auto found = parts.find(operand);
      if (found == parts.end()) {
        found = parts.try_emplace(operand, input(operand, op)).first;
        for (const Part& part : found->second) region.inputs.push_back(part.id);
      }
      for (const Part& part : found->second)
        converted.operands.push_back(part.id);
    }
    for (Value result : op->getResults()) {
      auto v = valueOf(result.getType());
      int64_t size = v ? v->count() * pricing_.residue_bytes : 0;
      int32_t id = add(v.value_or(fusion::Value{}), size, Role::ciphertext);
      parts[result] = {{id, 0, Role::ciphertext}};
      converted.results.push_back(id);
    }
    region.operations.push_back(std::move(converted));
  }

 private:
  const Pricing& pricing_;
  Parameters parameters_;
  std::map<const void*, int64_t> bases_;
};

}  // namespace

bool generated(Operation* op) {
  if (!isa<rns::RNSDialect, ntt::NTTDialect>(op->getDialect())) return false;
  int64_t count = op->getNumOperands();
  access::Facts facts = factsOf(op);
  // NTT operand tables and strided-sparse compressed rows are two Tensors.
  for (Value operand : op->getOperands()) {
    count += kindOf(operand) == "ntt_operands";
    if (auto p = dyn_cast<CompressedPlaintextType>(operand.getType()))
      count += p.getLayout() == CompressionLayout::strided_sparse;
  }
  auto a = access::of(op->getName().getStringRef(), count, facts);
  return a && fusion::generated(*a, fusion::kTriton);
}

namespace {

// Converts the region of `ops` with `inputs` and `outputs` into `c.region`,
// with the operand and result slots of its inputs and outputs; `outputSlot`
// maps an output's value id to its slot.
void convert(ArrayRef<Operation*> ops,
             ArrayRef<Value> inputs,
             ArrayRef<Value> outputs,
             Converter& c,
             std::vector<Slot>& slots,
             std::map<int32_t, int64_t>& outputSlot) {
  for (auto [index, value] : llvm::enumerate(inputs)) {
    Operation* user = nullptr;
    for (Operation* op : ops)
      if (llvm::is_contained(op->getOperands(), value)) {
        user = op;
        break;
      }
    auto parts = c.input(value, user);
    int64_t size = 0;
    for (const Part& part : parts) {
      c.slot[part.id] = static_cast<int64_t>(slots.size());
      c.offset[part.id] = part.offset;
      c.region.inputs.push_back(part.id);
      size = std::max(size, part.offset + c.bytes[part.id]);
    }
    c.parts[value] = std::move(parts);
    Slot s;
    s.kind = Slot::operand;
    s.index = static_cast<int64_t>(index);
    s.bytes = size;
    slots.push_back(s);
  }
  for (Operation* op : ops) c.operation(op);
  for (auto [index, value] : llvm::enumerate(outputs)) {
    int32_t id = c.parts[value][0].id;
    c.region.outputs.push_back(id);
    outputSlot[id] = static_cast<int64_t>(slots.size());
    Slot s;
    s.kind = Slot::result;
    s.index = static_cast<int64_t>(index);
    s.bytes = c.bytes[id];
    slots.push_back(s);
  }
}

}  // namespace

struct RegionPlanner::Impl {
  Impl(const Pricing& pricing, int64_t sites)
      : pricing(pricing),
        capability(selected(sites)),
        converter(pricing),
        binding(capability),
        feasibility(binding.bound, pricing.residue_bytes, capability) {}
  static fusion::Capability selected(int64_t sites) {
    auto result = fusion::kTriton;
    result.montgomery_sites = sites;
    return result;
  }
  const Pricing& pricing;
  fusion::Capability capability;
  Converter converter;
  fusion::Binding binding;
  fusion::Feasibility feasibility;
  SmallVector<Operation*> members;
  llvm::DenseMap<Value, int64_t> remaining;

  void outputs() {
    auto& region = converter.region;
    region.outputs.clear();
    for (Operation* op : members)
      for (Value result : op->getResults())
        if (remaining.lookup(result))
          region.outputs.push_back(converter.parts[result][0].id);
    binding.outputs(region);
  }
  bool append(ArrayRef<Operation*> added) {
    const auto mark = binding.mark();
    auto& region = converter.region;
    const size_t values = region.values.size(), inputs = region.inputs.size();
    const size_t operations = region.operations.size(), count = members.size();
    SmallVector<Value> inserted, consumed, results;
    auto restore = [&] {
      for (Value value : consumed) ++remaining[value];
      for (Value value : results) remaining.erase(value);
      for (Value value : inserted) converter.parts.erase(value);
      members.resize(count);
      region.values.resize(values);
      region.inputs.resize(inputs);
      region.operations.resize(operations);
      converter.bytes.resize(values);
      converter.slot.resize(values);
      converter.offset.resize(values);
      converter.role.resize(values);
      binding.restore(mark);
      feasibility.restore(mark.nodes, mark.anchors);
      outputs();
    };
    for (Operation* op : added) {
      for (Value value : op->getOperands()) {
        if (!converter.parts.contains(value) &&
            !llvm::is_contained(inserted, value))
          inserted.push_back(value);
        if (auto it = remaining.find(value); it != remaining.end()) {
          --it->second;
          consumed.push_back(value);
        }
      }
      for (Value value : op->getResults()) {
        inserted.push_back(value);
        results.push_back(value);
        remaining[value] = static_cast<int64_t>(
            std::distance(value.use_begin(), value.use_end()));
      }
      members.push_back(op);
      converter.operation(op);
      std::string error;
      if (!binding.append(region, region.operations.size() - 1, error)) {
        restore();
        return false;
      }
      outputs();
      int64_t root =
          binding.bound.values[region.operations.back().results[0]].root;
      if (!feasibility.check(region, root, error)) {
        restore();
        return false;
      }
    }
    return true;
  }
};

RegionPlanner::RegionPlanner(const Pricing& pricing, int64_t sites)
    : impl_(std::make_unique<Impl>(pricing, sites)) {}
RegionPlanner::~RegionPlanner() = default;
bool RegionPlanner::append(ArrayRef<Operation*> operations) {
  return impl_->append(operations);
}
std::string RegionPlanner::finish() {
  return fusion::plan_bound(impl_->converter.region,
                            impl_->binding.bound,
                            impl_->pricing.residue_bytes,
                            impl_->capability)
      .error;
}

RegionWork regionWork(ArrayRef<Operation*> ops,
                      ArrayRef<Value> inputs,
                      ArrayRef<Value> outputs,
                      const Pricing& pricing,
                      int64_t sites) {
  RegionWork out;
  Converter c(pricing);
  std::vector<Slot>& slots = out.work.slots;
  std::map<int32_t, int64_t> outputSlot;
  convert(ops, inputs, outputs, c, slots, outputSlot);
  auto capability = fusion::kTriton;
  capability.montgomery_sites = sites;
  fusion::Plan plan = fusion::plan(c.region, pricing.residue_bytes, capability);
  if (!plan.error.empty()) {
    out.error = plan.error;
    return out;
  }
  // Scratch of transform results: the output that a result is, else a
  // workspace over the kernels that access it.
  std::vector<int64_t> scratch(plan.anchors.size(), -1);
  for (size_t a = 0; a < plan.anchors.size(); ++a) {
    int32_t id = c.region.operations[plan.anchors[a]].results[0];
    auto found = std::find(
        plan.output_roots.begin(), plan.output_roots.end(), plan.anchors[a]);
    if (found != plan.output_roots.end()) {
      scratch[a] =
          outputSlot.at(c.region.outputs[found - plan.output_roots.begin()]);
      continue;
    }
    scratch[a] = static_cast<int64_t>(slots.size());
    Slot s;
    s.kind = Slot::workspace;
    s.bytes = c.bytes[id];
    s.start = -1;
    slots.push_back(s);
  }
  WorkGraph& g = out.work.graph;
  auto access = [&](int64_t s,
                    int64_t at,
                    Role r,
                    int64_t read,
                    int64_t write,
                    int64_t node) {
    g.role.push_back(static_cast<int8_t>(r));
    g.value.push_back(s);
    g.address.push_back(at);
    g.read.push_back(read);
    g.write.push_back(write);
    g.sectors.push_back(read);
    g.requests.push_back(0);
    g.allocation_bytes.push_back(slots[s].bytes);
    Slot& slot = slots[s];
    if (slot.kind == Slot::workspace) {
      if (slot.start < 0) slot.start = node;
      slot.end = node + 1;
    }
  };
  auto name = [&](const char* text) {
    for (size_t i = 0; i < g.strings.size(); ++i)
      if (g.strings[i] == text) return static_cast<int64_t>(i);
    g.strings.push_back(text);
    return static_cast<int64_t>(g.strings.size()) - 1;
  };
  const bool wide = pricing.residue_bytes > 4;
  for (const fusion::Kernel& k : plan.kernels) {
    int64_t node = static_cast<int64_t>(g.size());
    const int64_t threads = k.grid[0] * k.grid[1] * k.grid[2] * k.warps * 32;
    g.kind.push_back(static_cast<int8_t>(NodeKind::kernel));
    g.kernel.push_back(name(k.native ? "fixed_radix_ntt_stage_range"
                            : k.endpoints.empty() ? "fhelium_fused"
                                                  : "fhelium_endpoint"));
    g.variant.push_back(-1);
    g.blocks.push_back(k.grid[0] * k.grid[1] * k.grid[2]);
    g.threads.push_back(k.warps * 32);
    g.shared_bytes.push_back(0);
    g.registers.push_back(0);
    g.modmul32.push_back(wide ? 0 : k.modmuls);
    g.modmul64.push_back(wide ? k.modmuls : 0);
    // Instructions per thread of a generated kernel, which include its
    // modular multiplications.
    int64_t instructions = 0;
    if (!k.native) {
      const auto& c = k.endpoints.empty()
                          ? fusion::kTriton.pointwise_instructions
                          : fusion::kTriton.endpoint_instructions;
      const auto pointers = static_cast<double>(
          k.reads.size() + k.writes.size() + k.tables.size());
      instructions = std::max<int64_t>(
          k.sites, std::llround(c[0] * k.sites + c[1] * pointers + c[2]));
    }
    g.other_ops.push_back(k.native ? 2 * k.modmuls : 0);
    g.instructions.push_back(instructions * threads);
    g.device.push_back(-1);
    g.stream.push_back(-1);
    std::set<int32_t> read(k.reads.begin(), k.reads.end());
    read.insert(k.tables.begin(), k.tables.end());
    for (int32_t id : read)
      if (c.slot[id] >= 0)
        access(c.slot[id], c.offset[id], c.role[id], c.bytes[id], 0, node);
    for (int64_t a : k.scratch_reads)
      access(scratch[a], 0, Role::ciphertext, slots[scratch[a]].bytes, 0, node);
    for (int64_t a : k.scratch_writes)
      access(scratch[a], 0, Role::ciphertext, 0, slots[scratch[a]].bytes, node);
    if (k.native) {
      // A native stage range transforms its scratch in place.
      int64_t s = scratch[std::get<0>(k.endpoints.front())];
      access(s, 0, Role::ciphertext, slots[s].bytes, slots[s].bytes, node);
    }
    // A stored root writes every output it is, such as the components that
    // selections of it return.
    for (int64_t root : k.writes)
      for (size_t o = 0; o < plan.output_roots.size(); ++o)
        if (plan.output_roots[o] == root) {
          int32_t id = c.region.outputs[o];
          access(outputSlot.at(id), 0, Role::ciphertext, 0, c.bytes[id], node);
        }
    g.access_end.push_back(static_cast<int64_t>(g.role.size()));
  }
  for (Slot& slot : slots)
    if (slot.kind == Slot::workspace && slot.start < 0)
      slot.start = slot.end = 0;
  return out;
}

}  // namespace fhelium::cost

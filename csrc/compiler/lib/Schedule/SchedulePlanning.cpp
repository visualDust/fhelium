// Plan the transfers, CPU tasks, storage and CUDA Graph segments of a Runner
// schedule.
//
// Overlap: transfers between CPU and CUDA buffers of one dtype run on a copy
// stream of their direction, collectives on one CUDA device on a
// communication stream, and runs of CPU instructions as tasks of the CPU
// worker lane; every instruction keeps its order relative to the
// instructions it depends on. Transfers are issued early, and device waits
// for arena sources deferred, as far as the memory a device needs stays
// within the size of the largest transfer above the synchronous schedule.
//
// Storage classes: an allocation becomes an arena buffer when neither it nor
// a view of it is returned, carried through structured control flow, or
// returned by an operation that may alias its arguments. With Graph
// segments, a returned allocation with a static CUDA layout lives in the
// Runner's output region. Graph segments enclose maximal runs of
// capture-safe top-level nodes. Arena buffers are placed largest first at the
// lowest offset that does not overlap a buffer with an intersecting
// lifetime.

#include "fhelium-compiler/Schedule/Schedule.h"

#include "fhelium-compiler/Cost/Placement.h"

#include <algorithm>
#include <deque>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace fhelium::schedule {

std::vector<int64_t> destinationResults(const Schedule& schedule,
                                        const ModuleSchedules& module);
Schedule withDestinations(const Schedule& schedule,
                          const std::vector<int64_t>& positions);

namespace {

constexpr int64_t ARENA_ALIGNMENT = 256;

int64_t aligned(int64_t size) {
  return (size + ARENA_ALIGNMENT - 1) / ARENA_ALIGNMENT * ARENA_ALIGNMENT;
}

int64_t elementSize(const std::string& dtype) {
  static const std::unordered_map<std::string, int64_t> sizes = {
      {"torch.float64", 8},
      {"torch.float32", 4},
      {"torch.float16", 2},
      {"torch.bfloat16", 2},
      {"torch.int64", 8},
      {"torch.int32", 4},
      {"torch.int16", 2},
      {"torch.int8", 1},
      {"torch.uint8", 1},
      {"torch.uint16", 2},
      {"torch.uint32", 4},
      {"torch.uint64", 8},
      {"torch.bool", 1},
      {"torch.complex128", 16},
      {"torch.complex64", 8},
      {"torch.complex32", 4},
      {"torch.float8_e4m3fn", 1},
      {"torch.float8_e5m2", 1}};
  return sizes.at(dtype);
}

int64_t extent(const BufferSpec& spec) {
  int64_t elements = 1;
  for (size_t i = 0; i < spec.sizes.size(); ++i) {
    if (spec.sizes[i] == 0) return 0;
    elements += (spec.sizes[i] - 1) * spec.strides[i];
  }
  return elements * elementSize(spec.dtype);
}

bool staticLayout(const BufferSpec& spec) {
  return spec.hasSizes && spec.hasStrides && !spec.dtype.empty() &&
         !spec.device.empty();
}

std::string deviceType(const std::string& device) {
  return device.substr(0, device.find(':'));
}

bool isMarker(Op op) {
  return op == Op::BeginFor || op == Op::EndFor || op == Op::BeginIf ||
         op == Op::BeginElse || op == Op::EndIf;
}

// Stream, event and CPU worker lane instructions; Graph segments end at them.
bool isOrdering(Op op) {
  return op == Op::Stream || op == Op::Event || op == Op::UseStream ||
         op == Op::Record || op == Op::Wait || op == Op::HostWait ||
         op == Op::Task || op == Op::BeginTask || op == Op::EndTask ||
         op == Op::Join;
}

bool isDeviceWork(Op op) {
  return op == Op::CallOp || op == Op::Launch || op == Op::Call ||
         op == Op::Copy || op == Op::Zero || op == Op::Collective;
}

// Buffers and host registers an instruction uses. Registers are keyed 2r for
// integer register r and 2r + 1 for float register r; an instruction whose
// register kind the table does not record uses both keys.
struct Access {
  std::vector<int64_t> defines, reads, writes;
  std::vector<std::pair<int64_t, int64_t>> aliases;
  std::vector<int64_t> registerReads, registerWrites;
};

void intRegister(std::vector<int64_t>& keys, int64_t r) {
  keys.push_back(2 * r);
}

void floatRegister(std::vector<int64_t>& keys, int64_t r) {
  keys.push_back(2 * r + 1);
}

void anyRegister(std::vector<int64_t>& keys, int64_t r) {
  intRegister(keys, r);
  floatRegister(keys, r);
}

// Add the registers of register arguments to `keys`.
void registerArguments(const Item& kinds,
                       const Item& values,
                       std::vector<int64_t>& keys) {
  for (size_t position = 0; position < kinds.ints.size(); ++position) {
    if (kinds.ints[position] == IntRegister)
      intRegister(keys, values.items[position].i);
    else if (kinds.ints[position] == FloatRegister)
      floatRegister(keys, values.items[position].i);
  }
}

// Yield the buffers of buffer and buffer-list arguments with their argument
// positions.
template <typename F>
void bufferArguments(const Item& kinds, const Item& values, F&& f) {
  for (size_t position = 0; position < kinds.ints.size(); ++position) {
    if (kinds.ints[position] == Buffer) {
      f(position, values.items[position].i);
    } else if (kinds.ints[position] == BufferList) {
      for (int64_t buffer : values.items[position].ints)
        if (buffer >= 0) f(position, buffer);
    }
  }
}

struct Node {
  size_t start, end;
};

// Parse one block from `start`; return its nodes and the closing index.
size_t nodes(const std::vector<const Instruction*>& instructions,
             size_t start,
             std::vector<Node>* out) {
  size_t index = start;
  while (index < instructions.size()) {
    Op op = instructions[index]->op;
    if (op == Op::EndFor || op == Op::EndIf || op == Op::BeginElse)
      return index;
    if (op == Op::BeginFor || op == Op::BeginIf) {
      size_t begin = index;
      index = nodes(instructions, index + 1, nullptr);
      while (instructions[index]->op == Op::BeginElse)
        index = nodes(instructions, index + 1, nullptr);
      if (out) out->push_back({begin, index});
    } else if (out) {
      out->push_back({index, index});
    }
    ++index;
  }
  return index;
}

class Planner {
 public:
  Planner(const Schedule& schedule, const ModuleSchedules& module)
      : schedule(schedule), module(module), buffers(schedule.buffers) {
    for (const Instruction& instruction : schedule.instructions)
      instructions.push_back(&instruction);
  }

  const Schedule& schedule;
  const ModuleSchedules& module;
  std::vector<BufferSpec> buffers;
  std::vector<const Instruction*> instructions;
  std::unordered_map<int64_t, bool> safeCallees, passthroughs;
  std::vector<int64_t> parent;

  // Callees ----------------------------------------------------------------

  std::shared_ptr<Schedule> callee(int64_t object) const {
    const ObjectEntry& entry = schedule.objects[object];
    return const_cast<ModuleSchedules&>(module).form(entry.callee,
                                                     entry.destinations);
  }

  int64_t destinations(int64_t object) const {
    return schedule.objects[object].destinations.size();
  }

  bool passthrough(int64_t object) {
    auto found = passthroughs.find(object);
    if (found != passthroughs.end()) return found->second;
    auto called = callee(object);
    Planner planner(*called, module);
    planner.group();
    std::unordered_set<int64_t> inputs;
    for (auto [kind, buffer] : called->inputs)
      if (kind == Port::Buffer) inputs.insert(planner.find(buffer));
    bool result = std::any_of(
        called->outputBuffers.begin(),
        called->outputBuffers.end(),
        [&](int64_t buffer) { return inputs.count(planner.find(buffer)); });
    return passthroughs[object] = result;
  }

  bool calleeSafe(int64_t object) {
    auto found = safeCallees.find(object);
    if (found != safeCallees.end()) return found->second;
    auto called = callee(object);
    if (called->opaque) return safeCallees[object] = called->opaqueSafe;
    Planner planner(*called, module);
    bool result = std::all_of(planner.instructions.begin(),
                              planner.instructions.end(),
                              [&](const Instruction* instruction) {
                                return planner.safe(*instruction);
                              });
    return safeCallees[object] = result;
  }

  // Accesses ---------------------------------------------------------------

  Access access(const Instruction& instruction) {
    Access result;
    const auto& a = instruction.args;
    // An ordering instruction keeps the buffers of the transfers or task it
    // completes live in arena planning.
    if (isOrdering(instruction.op)) {
      result.reads = instruction.keeps;
      return result;
    }
    switch (instruction.op) {
      case Op::CallOp: {
        const SchemaInfo& info = module.schema(a[0].s);
        std::map<std::string, std::vector<int64_t>> byAlias;
        bufferArguments(a[1], a[2], [&](size_t position, int64_t buffer) {
          const AliasInfo& alias = info.arguments[position];
          (alias.present && alias.write ? result.writes : result.reads)
              .push_back(buffer);
          if (alias.present)
            for (const std::string& name : alias.sets)
              byAlias[name].push_back(buffer);
        });
        // Results list the returns that do not alias a written argument; a
        // returned Tensor list provides all remaining results.
        std::vector<const AliasInfo*> listed;
        for (const AliasInfo& alias : info.returns)
          if (!(alias.present && alias.write)) listed.push_back(&alias);
        const auto& results = a[3].ints;
        for (size_t index = 0; index < results.size(); ++index) {
          if (listed.empty()) break;
          const AliasInfo* returned =
              listed[std::min(index, listed.size() - 1)];
          if (!returned->present) continue;
          for (const std::string& name : returned->sets) {
            auto found = byAlias.find(name);
            if (found == byAlias.end()) continue;
            for (int64_t buffer : found->second)
              result.aliases.push_back({results[index], buffer});
          }
        }
        result.defines = results;
        registerArguments(a[1], a[2], result.registerReads);
        break;
      }
      case Op::Launch:
        bufferArguments(a[3], a[4], [&](size_t, int64_t buffer) {
          result.reads.push_back(buffer);
        });
        result.writes = result.reads;
        registerArguments(a[3], a[4], result.registerReads);
        break;
      case Op::View:
      case Op::Assign:
        result.defines = {a[0].i};
        result.reads = {a[1].i};
        result.aliases = {{a[0].i, a[1].i}};
        break;
      case Op::Alloc:
        result.defines = {a[0].i};
        break;
      case Op::Copy:
        result.reads = {a[1].i};
        result.writes = {a[0].i};
        break;
      case Op::Zero:
        result.writes = {a[0].i};
        break;
      case Op::Collective:
        result.reads = a[2].ints;
        result.writes = a[3].ints;
        break;
      case Op::Call:
      case Op::PythonCall: {
        const auto& arguments = a[1].ints;
        const auto& results = a[4].ints;
        // A Python function may return its arguments; a callee may return its
        // inputs or views of them.
        bool shared = instruction.op == Op::PythonCall || passthrough(a[0].i);
        if (shared)
          for (int64_t r : results)
            for (int64_t b : arguments) result.aliases.push_back({r, b});
        // A called schedule writes its results into the trailing destination
        // arguments.
        int64_t written = instruction.op == Op::Call ? destinations(a[0].i) : 0;
        result.defines = results;
        result.reads = arguments;
        result.writes.assign(arguments.end() - written, arguments.end());
        for (int64_t r : a[2].ints) intRegister(result.registerReads, r);
        for (int64_t r : a[3].ints) floatRegister(result.registerReads, r);
        break;
      }
      case Op::GroupQuery:
        intRegister(result.registerWrites, a[1].i);
        break;
      case Op::IntConstant:
        intRegister(result.registerWrites, a[0].i);
        break;
      case Op::FloatConstant:
        floatRegister(result.registerWrites, a[0].i);
        break;
      case Op::AssignRegister:
        anyRegister(result.registerWrites, a[0].i);
        anyRegister(result.registerReads, a[1].i);
        break;
      case Op::IntBinary:
        intRegister(result.registerWrites, a[1].i);
        intRegister(result.registerReads, a[2].i);
        intRegister(result.registerReads, a[3].i);
        break;
      case Op::Select:
        anyRegister(result.registerWrites, a[0].i);
        intRegister(result.registerReads, a[1].i);
        anyRegister(result.registerReads, a[2].i);
        anyRegister(result.registerReads, a[3].i);
        break;
      case Op::BeginFor:
        intRegister(result.registerWrites, a[0].i);
        for (size_t i = 1; i < 4; ++i)
          intRegister(result.registerReads, a[i].i);
        break;
      case Op::BeginIf:
        intRegister(result.registerReads, a[0].i);
        break;
      default:
        break;
    }
    return result;
  }

  // Accesses of instructions other than ordering instructions, which planning
  // creates anew for each candidate schedule.
  std::unordered_map<const Instruction*, Access> accesses;
  Access ordering;

  const Access& cachedAccess(const Instruction* instruction) {
    if (isOrdering(instruction->op)) {
      ordering = access(*instruction);
      return ordering;
    }
    auto found = accesses.find(instruction);
    if (found == accesses.end())
      found = accesses.emplace(instruction, access(*instruction)).first;
    return found->second;
  }

  // Alias groups ------------------------------------------------------------

  int64_t find(int64_t buffer) {
    while (parent[buffer] != buffer) {
      parent[buffer] = parent[parent[buffer]];
      buffer = parent[buffer];
    }
    return buffer;
  }

  void group() {
    parent.resize(buffers.size());
    std::iota(parent.begin(), parent.end(), 0);
    for (const Instruction* instruction : instructions)
      for (auto [target, source] : access(*instruction).aliases)
        parent[find(target)] = find(source);
  }

  // Allocated buffers whose group has one allocation, a static layout and no
  // other storage definition; `outputs` selects groups reaching the schedule
  // results instead of excluding them.
  std::set<int64_t> allocationRoots(bool outputs) {
    std::map<int64_t, std::vector<int64_t>> allocated;
    std::unordered_set<int64_t> excluded;
    for (const Instruction* instruction : instructions) {
      Op op = instruction->op;
      if (op == Op::Alloc) {
        int64_t buffer = instruction->args[0].i;
        allocated[find(buffer)].push_back(buffer);
      } else if (op == Op::Assign) {
        excluded.insert(find(instruction->args[0].i));
      } else if (op != Op::View && op != Op::Release) {
        for (int64_t buffer : access(*instruction).defines)
          excluded.insert(find(buffer));
      }
    }
    std::unordered_set<int64_t> results;
    for (int64_t buffer : schedule.outputBuffers) results.insert(find(buffer));
    if (!outputs) excluded.insert(results.begin(), results.end());
    for (auto [kind, buffer] : schedule.inputs)
      if (kind == Port::Buffer) excluded.insert(find(buffer));
    std::set<int64_t> roots;
    for (auto& [group, members] : allocated)
      if (members.size() == 1 && !excluded.count(group) &&
          (results.count(group) || !outputs) &&
          staticLayout(buffers[members[0]]) &&
          buffers[members[0]].storage != "pinned")
        roots.insert(members[0]);
    return roots;
  }

  std::set<int64_t> arenaRoots() { return allocationRoots(false); }

  std::set<int64_t> outputRoots() {
    std::set<int64_t> roots;
    for (int64_t buffer : allocationRoots(true))
      if (cuda(buffer)) roots.insert(buffer);
    return roots;
  }

  // Capture safety ----------------------------------------------------------

  // The CUDA device of a buffer, or null for host and unknown devices.
  const std::string* cuda(int64_t buffer) const {
    const std::string& device = buffers[buffer].device;
    return deviceType(device) == "cuda" ? &device : nullptr;
  }

  bool safe(const Instruction& instruction) {
    Op op = instruction.op;
    if (op == Op::PythonCall || isOrdering(op) || instruction.side)
      return false;
    if (op == Op::Call && !calleeSafe(instruction.args[0].i)) return false;
    if (op == Op::CallOp && module.schema(instruction.args[0].s).unsafe)
      return false;
    Access a = access(instruction);
    std::set<std::string> devices;
    for (const auto* list : {&a.defines, &a.reads, &a.writes})
      for (int64_t buffer : *list) {
        const std::string* device = cuda(buffer);
        if (!device) return false;
        devices.insert(*device);
      }
    if (op == Op::Launch)
      devices.insert("cuda:" + std::to_string(instruction.args[1].i));
    return devices.size() <= 1;
  }

  // Segments ---------------------------------------------------------------

  int64_t segmentDevice(const std::vector<const Instruction*>& run) {
    for (const Instruction* instruction : run) {
      if (isMarker(instruction->op)) continue;
      if (instruction->op == Op::Launch) return instruction->args[1].i;
      Access a = access(*instruction);
      for (const auto* list : {&a.defines, &a.reads, &a.writes})
        for (int64_t buffer : *list) {
          const std::string* device = cuda(buffer);
          if (device && device->find(':') != std::string::npos)
            return std::stoll(device->substr(device->find(':') + 1));
        }
    }
    return -1;
  }

  std::vector<Instruction> markers;  // segment markers, owned here

  std::vector<const Instruction*> segment() {
    std::vector<Node> top;
    nodes(instructions, 0, &top);
    // Markers are appended while pointers to earlier ones are held.
    markers.reserve(2 * top.size() + 2);
    std::vector<const Instruction*> output, current;
    int64_t work = 0;
    auto close = [&] {
      if (work) {
        markers.push_back(
            {Op::BeginSegment, {Item::integer(segmentDevice(current))}});
        output.push_back(&markers.back());
        output.insert(output.end(), current.begin(), current.end());
        markers.push_back({Op::EndSegment, {}});
        output.push_back(&markers.back());
      } else {
        // A run without device work is not worth capturing.
        output.insert(output.end(), current.begin(), current.end());
      }
      current.clear();
      work = 0;
    };
    for (const Node& node : top) {
      bool allSafe = true;
      for (size_t i = node.start; i <= node.end && allSafe; ++i)
        if (!isMarker(instructions[i]->op)) allSafe = safe(*instructions[i]);
      if (!allSafe) {
        close();
        for (size_t i = node.start; i <= node.end; ++i)
          output.push_back(instructions[i]);
        continue;
      }
      for (size_t i = node.start; i <= node.end; ++i) {
        current.push_back(instructions[i]);
        if (isDeviceWork(instructions[i]->op)) ++work;
      }
    }
    close();
    return output;
  }

  // Offsets ---------------------------------------------------------------

  // Instruction range [first, last] in which each placed arena buffer holds
  // its storage, as positions in the stream after place().
  std::map<int64_t, std::pair<int64_t, int64_t>> spans;

  // Drop arena alloc/release instructions and assign arena offsets.
  std::map<int64_t, int64_t> place(std::vector<const Instruction*>& stream,
                                   const std::set<int64_t>& arena) {
    std::vector<const Instruction*> kept;
    for (const Instruction* instruction : stream)
      if (!((instruction->op == Op::Alloc || instruction->op == Op::Release) &&
            arena.count(instruction->args[0].i)))
        kept.push_back(instruction);
    stream = kept;
    std::unordered_map<int64_t, int64_t> byGroup;
    for (int64_t buffer : arena) byGroup[find(buffer)] = buffer;
    std::vector<int64_t> members(buffers.size(), -1);
    for (size_t buffer = 0; buffer < buffers.size(); ++buffer) {
      auto found = byGroup.find(find(buffer));
      if (found != byGroup.end()) members[buffer] = found->second;
    }
    std::map<int64_t, int64_t> first, last;
    for (size_t index = 0; index < kept.size(); ++index) {
      const Access& a = cachedAccess(kept[index]);
      for (const auto* list : {&a.defines, &a.reads, &a.writes})
        for (int64_t buffer : *list) {
          int64_t root = members[buffer];
          if (root < 0) continue;
          first.try_emplace(root, index);
          last[root] = index;
        }
    }
    std::vector<std::pair<int64_t, int64_t>> loops, stack;
    std::vector<int64_t> open;
    for (size_t index = 0; index < kept.size(); ++index) {
      if (kept[index]->op == Op::BeginFor)
        open.push_back(index);
      else if (kept[index]->op == Op::EndFor) {
        loops.push_back({open.back(), index});
        open.pop_back();
      }
    }
    for (auto& [root, start] : first) {
      bool changed = true;
      while (changed) {
        changed = false;
        for (auto [begin, end] : loops)
          if (start < begin && begin <= last[root] && last[root] < end) {
            last[root] = end;
            changed = true;
          }
      }
    }
    std::map<std::string, std::vector<int64_t>> byDevice;
    for (auto& [buffer, start] : first)
      byDevice[buffers[buffer].device].push_back(buffer);
    std::map<int64_t, int64_t> offsets;
    for (auto& [device, members] : byDevice) {
      std::vector<int64_t> sizes, starts, stops;
      for (int64_t buffer : members) {
        sizes.push_back(extent(buffers[buffer]));
        starts.push_back(first[buffer]);
        stops.push_back(last[buffer]);
      }
      std::vector<int64_t> placed = fhelium::cost::place(
          sizes, starts, stops, kept.size(), ARENA_ALIGNMENT);
      for (size_t i = 0; i < members.size(); ++i) {
        offsets[members[i]] = placed[i];
        spans[members[i]] = {first[members[i]], last[members[i]]};
      }
    }
    // Arena buffers never touched by an instruction need no storage.
    for (int64_t buffer : arena) offsets.try_emplace(buffer, 0);
    return offsets;
  }

  // Overlap planning ---------------------------------------------------------
  //
  // Port of the overlap planner: transfers between CPU and CUDA buffers run
  // on copy streams, collectives on one CUDA device on a communication
  // stream, and runs of CPU instructions on the CPU worker lane. Only the
  // top-level block is rewritten.

  std::deque<Instruction> owned;  // instructions emitted by planning

  const Instruction* make(Op op,
                          std::vector<Item> args,
                          std::vector<int64_t> keeps = {}) {
    owned.push_back({op, std::move(args), std::move(keeps)});
    return &owned.back();
  }

  struct Transfer {
    std::string direction;  // h2d, d2h or comm
    int64_t target = -1, source = -1;
  };

  struct OverlapItem {
    std::vector<const Instruction*> instructions;
    std::set<int64_t> reads, writes, touched;
    std::vector<int64_t> defines;
    bool cpu = false;
    std::optional<Transfer> transfer;
    bool collective = false;
  };

  std::string deviceKind(int64_t buffer) const {
    const std::string& device = buffers[buffer].device;
    return device.empty() ? "none" : deviceType(device);
  }

  static int64_t deviceIndex(const std::string& device) {
    size_t colon = device.find(':');
    return colon == std::string::npos ? -1
                                      : std::stoll(device.substr(colon + 1));
  }

  std::optional<Transfer> transferOf(const Instruction& instruction) {
    int64_t target, source;
    if (instruction.op == Op::Copy && instruction.args.size() == 2) {
      target = instruction.args[0].i;
      source = instruction.args[1].i;
    } else if (instruction.op == Op::CallOp &&
               instruction.args[0].s == "aten::_to_copy.default" &&
               instruction.args[1].ints[0] == Buffer &&
               instruction.args[3].ints.size() == 1) {
      source = instruction.args[2].items[0].i;
      target = instruction.args[3].ints[0];
    } else {
      return std::nullopt;
    }
    const BufferSpec &t = buffers[target], &s = buffers[source];
    if (t.device.empty() || s.device.empty() || t.dtype != s.dtype)
      return std::nullopt;
    std::set<std::string> kinds = {deviceType(t.device), deviceType(s.device)};
    if (kinds != std::set<std::string>{"cpu", "cuda"} || !staticLayout(t))
      return std::nullopt;
    return Transfer{
        deviceType(s.device) == "cpu" ? "h2d" : "d2h", target, source};
  }

  std::vector<OverlapItem> overlapItems(
      const std::vector<const Instruction*>& body) {
    std::vector<Node> top;
    nodes(body, 0, &top);
    std::vector<OverlapItem> items;
    for (const Node& node : top) {
      OverlapItem item;
      item.instructions.assign(body.begin() + node.start,
                               body.begin() + node.end + 1);
      std::set<std::string> devices;
      for (const Instruction* instruction : item.instructions) {
        Access a = access(*instruction);
        for (int64_t b : a.reads) item.reads.insert(find(b));
        for (const auto* list : {&a.writes, &a.defines})
          for (int64_t b : *list) item.writes.insert(find(b));
        item.defines.insert(
            item.defines.end(), a.defines.begin(), a.defines.end());
        // Registers enter the dependency sets with negative keys, apart from
        // buffer groups.
        for (int64_t key : a.registerReads) item.reads.insert(-1 - key);
        for (int64_t key : a.registerWrites) item.writes.insert(-1 - key);
        std::vector<int64_t> used;
        for (const auto* list : {&a.reads, &a.writes, &a.defines})
          used.insert(used.end(), list->begin(), list->end());
        if (instruction->op == Op::Release) {
          used = {instruction->args[0].i};
          item.writes.insert(find(used[0]));
        }
        for (int64_t b : used) devices.insert(deviceKind(b));
        Op op = instruction->op;
        if (op == Op::Collective || op == Op::Call || op == Op::PythonCall)
          item.collective = true;
      }
      if (item.instructions.size() == 1) {
        const Instruction& only = *item.instructions[0];
        Op op = only.op;
        bool lane = op == Op::CallOp || op == Op::Copy || op == Op::Zero ||
                    op == Op::Alloc || op == Op::Release || op == Op::View;
        item.cpu = lane && devices == std::set<std::string>{"cpu"};
        item.transfer = transferOf(only);
        if (op == Op::Collective) {
          std::set<std::string> exact;
          for (const auto* list : {&only.args[2].ints, &only.args[3].ints})
            for (int64_t b : *list) exact.insert(buffers[b].device);
          if (exact.size() == 1 && devices == std::set<std::string>{"cuda"})
            item.transfer = Transfer{"comm", -1, -1};
        }
      }
      item.touched = item.reads;
      item.touched.insert(item.writes.begin(), item.writes.end());
      items.push_back(std::move(item));
    }
    return items;
  }

  static int64_t floorHalf(int64_t x) {
    return x >= 0 ? x / 2 : -((1 - x) / 2);
  }

  static bool intersects(const std::set<int64_t>& a,
                         const std::set<int64_t>& b) {
    const auto& small = a.size() < b.size() ? a : b;
    const auto& large = a.size() < b.size() ? b : a;
    for (int64_t x : small)
      if (large.count(x)) return true;
    return false;
  }

  // For each transfer, the last item it must follow (-1 for none).
  static std::map<int64_t, int64_t> dependencies(
      const std::vector<OverlapItem>& items,
      const std::map<int64_t, int64_t>& allocations) {
    std::map<int64_t, int64_t> found;
    for (int64_t k = 0; k < int64_t(items.size()); ++k) {
      const OverlapItem& item = items[k];
      if (!item.transfer) continue;
      int64_t position = -1;
      for (int64_t j = k - 1; j >= 0; --j) {
        const OverlapItem& other = items[j];
        // The arena allocation of the destination moves with the transfer.
        auto allocation = allocations.find(j);
        if (allocation != allocations.end() &&
            item.writes.count(allocation->second))
          continue;
        // Collectives keep their order, which every rank of a group must
        // share.
        if (intersects(other.writes, item.touched) ||
            intersects(other.reads, item.writes) ||
            (other.collective && item.collective)) {
          position = j;
          break;
        }
      }
      found[k] = position;
    }
    return found;
  }

  // The item after which each movable transfer is issued (-1 for the start);
  // `limits` maps each movable transfer to the earliest item it may follow.
  static std::map<int64_t, int64_t> issuePositions(
      const std::vector<OverlapItem>& items,
      const std::map<int64_t, int64_t>& limits,
      const std::map<int64_t, int64_t>& dependencies) {
    std::map<int64_t, int64_t> issued;
    // Copies of one direction share a stream, which runs them in issue
    // order; a copy issued ahead of an earlier one delays it.
    std::map<std::string, int64_t> queued;
    for (auto [k, position] : dependencies) {
      const std::string& stream = items[k].transfer->direction;
      auto limit = limits.find(k);
      if (limit == limits.end()) {
        queued[stream] = k;
        continue;
      }
      auto q = queued.find(stream);
      position = std::max(
          {position, limit->second, q == queued.end() ? -1 : q->second});
      if (position < k - 1) issued[k] = position;
      queued[stream] = position < k - 1 ? position : k;
    }
    return issued;
  }

  struct DeviceWait {
    std::set<int64_t> accessed, written;
    const Instruction* wait;
    std::optional<std::string> device;  // device whose arena definitions wait
    int64_t item;
  };

  struct Emitter {
    Planner& planner;
    const std::vector<OverlapItem>& items;
    std::map<int64_t, int64_t> issued;
    const std::map<int64_t, int64_t>& allocations;
    const std::set<int64_t>& arena;
    std::map<int64_t, int64_t> deadlines;
    int64_t position = -1;
    std::set<int64_t> arenaWaits;
    std::map<int64_t, std::vector<int64_t>> after;
    std::set<int64_t> carried;
    std::map<std::pair<int64_t, std::string>, int64_t> streams;
    std::vector<const Instruction*> declarations, out;
    int64_t events = 0, tasks = 0;
    std::vector<DeviceWait> deviceWaits;
    // Releases of non-arena device buffers that follow the waits of the
    // transfers and collectives using them (by item).
    std::vector<std::pair<const Instruction*, std::set<int64_t>>> releases;
    std::vector<std::pair<std::set<int64_t>, int64_t>> hostWaits, joins;
    std::map<int64_t, int64_t> recordedIn;
    std::vector<std::pair<int64_t, int64_t>> moved;
    std::map<std::string, int64_t> transfers;
    std::map<int64_t, std::vector<int64_t>> taskBuffers;

    Emitter(Planner& planner,
            const std::vector<OverlapItem>& items,
            std::map<int64_t, int64_t> issued,
            const std::map<int64_t, int64_t>& allocations,
            const std::set<int64_t>& arena,
            std::map<int64_t, int64_t> deadlines)
        : planner(planner),
          items(items),
          issued(std::move(issued)),
          allocations(allocations),
          arena(arena),
          deadlines(std::move(deadlines)) {
      for (auto [k, j] : this->issued) after[j].push_back(k);
      for (auto [k, j] : this->issued)
        for (auto [a, group] : allocations)
          if (items[k].writes.count(group) && a < k) carried.insert(a);
    }

    const Instruction* make(Op op,
                            std::vector<Item> args,
                            std::vector<int64_t> keeps = {}) {
      return planner.make(op, std::move(args), std::move(keeps));
    }

    int64_t stream(int64_t device, const std::string& role) {
      auto key = std::make_pair(device, role);
      auto found = streams.find(key);
      if (found != streams.end()) return found->second;
      int64_t index = streams.size();
      streams[key] = index;
      declarations.push_back(
          make(Op::Stream, {Item::integer(device), Item::string(role)}));
      return index;
    }

    int64_t event() {
      declarations.push_back(make(Op::Event, {}));
      return events++;
    }

    void join(int64_t task) {
      for (size_t i = 0; i < joins.size();) {
        if (joins[i].second != task) {
          ++i;
          continue;
        }
        joins.erase(joins.begin() + i);
        // The join keeps the task's arena buffers live in arena planning.
        auto found = taskBuffers.find(task);
        out.push_back(make(Op::Join,
                           {Item::integer(task)},
                           found == taskBuffers.end() ? std::vector<int64_t>{}
                                                      : found->second));
      }
    }

    void joinTouching(const std::set<int64_t>& touched) {
      auto copy = joins;
      for (auto& [groups, task] : copy)
        if (intersects(groups, touched)) join(task);
    }

    void hostWait(size_t index) {
      int64_t event = hostWaits[index].second;
      hostWaits.erase(hostWaits.begin() + index);
      auto task = recordedIn.find(event);
      if (task != recordedIn.end()) join(task->second);
      out.push_back(make(Op::HostWait, {Item::integer(event)}));
    }

    void emitWait(const DeviceWait& entry) {
      auto task = recordedIn.find(entry.wait->args[0].i);
      if (task != recordedIn.end()) join(task->second);
      out.push_back(entry.wait);
      for (size_t i = 0; i < releases.size();) {
        releases[i].second.erase(entry.item);
        if (releases[i].second.empty()) {
          out.push_back(releases[i].first);
          releases.erase(releases.begin() + i);
        } else {
          ++i;
        }
      }
    }

    // Emit the joins and waits that order `item` after pending work it
    // depends on; return false when `item` is a release left to follow
    // waits with deadlines.
    bool settle(const OverlapItem& item, bool host = true) {
      const std::set<int64_t>& touched = item.touched;
      joinTouching(touched);
      const Instruction& first = *item.instructions[0];
      // The caching host allocator keeps released page-locked memory until
      // the copies that use it complete.
      bool released = first.op == Op::Release &&
                      planner.buffers[first.args[0].i].storage == "pinned";
      if (host && !released) {
        for (size_t i = 0; i < hostWaits.size();) {
          if (intersects(hostWaits[i].first, touched))
            hostWait(i);
          else
            ++i;
        }
      }
      std::set<std::string> definesArena;
      for (int64_t b : item.defines)
        if (arena.count(b)) definesArena.insert(planner.buffers[b].device);
      bool arenaRelease =
          first.op == Op::Release && arena.count(first.args[0].i);
      // A release of a device buffer that transfers or collectives with wait
      // deadlines use follows their waits.
      if (first.op == Op::Release && !arenaRelease &&
          deviceType(planner.buffers[first.args[0].i].device) == "cuda") {
        std::set<int64_t> users;
        bool deferred = true;
        for (const DeviceWait& entry : deviceWaits) {
          if (!intersects(entry.accessed, touched) &&
              !intersects(entry.written, item.writes))
            continue;
          if (!deadlines.count(entry.item)) deferred = false;
          users.insert(entry.item);
        }
        if (deferred && !users.empty()) {
          releases.push_back({&first, users});
          return false;
        }
      }
      // A view reads no data.
      bool views = std::all_of(item.instructions.begin(),
                               item.instructions.end(),
                               [](const Instruction* instruction) {
                                 return instruction->op == Op::View;
                               });
      for (size_t i = 0; i < deviceWaits.size();) {
        DeviceWait& entry = deviceWaits[i];
        // Device work may read the source of a device-to-host copy and the
        // inputs of a collective. An arena source stays live until its wait,
        // so arena storage defined before the wait never overlaps it;
        // without a deadline, the next arena definition on the device waits.
        std::optional<int64_t> deadline;
        if (entry.device) {
          auto found = deadlines.find(entry.item);
          if (found != deadlines.end()) deadline = found->second;
        }
        bool due = deadline
                       ? position >= *deadline
                       : (entry.device && definesArena.count(*entry.device));
        // Arena storage stays reserved until the wait, which keeps it.
        bool conflict = !views && !(deadline && arenaRelease) &&
                        (intersects(entry.accessed, touched) ||
                         intersects(entry.written, item.writes));
        if (conflict || due) {
          DeviceWait done = std::move(entry);
          deviceWaits.erase(deviceWaits.begin() + i);
          emitWait(done);
        } else {
          ++i;
        }
      }
      return true;
    }

    void deviceWait(DeviceWait entry) {
      if (entry.device) arenaWaits.insert(entry.item);
      deviceWaits.push_back(std::move(entry));
    }

    void transfer(int64_t k, std::optional<int64_t> task = std::nullopt) {
      const OverlapItem& item = items[k];
      const Transfer& t = *item.transfer;
      settle(item, !task);
      if (t.direction == "comm") {
        collective(item, k);
        return;
      }
      bool h2d = t.direction == "h2d";
      int64_t deviceBuffer = h2d ? t.target : t.source;
      int64_t hostBuffer = h2d ? t.source : t.target;
      const std::string& device = planner.buffers[deviceBuffer].device;
      int64_t index = deviceIndex(device);
      int64_t compute = stream(index, "compute");
      int64_t side = stream(index, t.direction);
      int64_t ready = event(), done = event();
      if (item.instructions[0]->op == Op::CallOp)
        out.push_back(make(Op::Alloc, {Item::integer(t.target)}));
      Item yes;
      yes.kind = Item::Bool;
      yes.i = 1;
      out.push_back(
          make(Op::Record, {Item::integer(ready), Item::integer(compute)}));
      out.push_back(make(Op::UseStream, {Item::integer(side)}));
      out.push_back(
          make(Op::Wait, {Item::integer(ready), Item::integer(side)}));
      out.push_back(make(
          Op::Copy, {Item::integer(t.target), Item::integer(t.source), yes}));
      out.push_back(
          make(Op::Record, {Item::integer(done), Item::integer(side)}));
      out.push_back(make(Op::UseStream, {Item::integer(compute)}));
      ++transfers[t.direction];
      const Instruction* wait =
          make(Op::Wait,
               {Item::integer(done), Item::integer(compute)},
               {deviceBuffer});
      std::set<int64_t> group = {planner.find(deviceBuffer)};
      std::optional<std::string> held;
      if (!h2d && arena.count(deviceBuffer)) held = device;
      deviceWait({h2d ? group : std::set<int64_t>{},
                  h2d ? std::set<int64_t>{} : group,
                  wait,
                  held,
                  k});
      hostWaits.push_back({{planner.find(hostBuffer)}, done});
      if (task) recordedIn[done] = *task;
    }

    void collective(const OverlapItem& item, int64_t k) {
      const Instruction& instruction = *item.instructions[0];
      const std::vector<int64_t>& inputs = instruction.args[2].ints;
      const std::vector<int64_t>& outputs = instruction.args[3].ints;
      const std::string& device = planner.buffers[outputs[0]].device;
      int64_t index = deviceIndex(device);
      int64_t compute = stream(index, "compute");
      int64_t side = stream(index, "comm");
      int64_t ready = event(), done = event();
      out.push_back(
          make(Op::Record, {Item::integer(ready), Item::integer(compute)}));
      out.push_back(make(Op::UseStream, {Item::integer(side)}));
      out.push_back(
          make(Op::Wait, {Item::integer(ready), Item::integer(side)}));
      planner.owned.push_back(instruction);
      planner.owned.back().side = true;
      out.push_back(&planner.owned.back());
      out.push_back(
          make(Op::Record, {Item::integer(done), Item::integer(side)}));
      out.push_back(make(Op::UseStream, {Item::integer(compute)}));
      ++transfers["comm"];
      std::vector<int64_t> keeps(inputs);
      keeps.insert(keeps.end(), outputs.begin(), outputs.end());
      const Instruction* wait =
          make(Op::Wait, {Item::integer(done), Item::integer(compute)}, keeps);
      std::set<int64_t> accessed, written;
      for (int64_t b : outputs) accessed.insert(planner.find(b));
      for (int64_t b : inputs) written.insert(planner.find(b));
      deviceWait({accessed, written, wait, device, k});
    }

    void issueAfter(int64_t j, std::optional<int64_t> task = std::nullopt) {
      auto found = after.find(j);
      if (found == after.end()) return;
      std::vector<int64_t> ks = found->second;
      std::sort(ks.begin(), ks.end());
      for (int64_t k : ks) {
        moved.push_back({k, j});
        for (auto [a, group] : allocations)
          if (carried.count(a) && items[k].writes.count(group))
            out.insert(out.end(),
                       items[a].instructions.begin(),
                       items[a].instructions.end());
        transfer(k, task);
      }
    }

    // Emit the CPU run starting at `index` as a task; return the next item.
    int64_t lane(int64_t index) {
      std::vector<int64_t> run;
      auto eligible = [&](int64_t j) {
        return j < int64_t(items.size()) && items[j].cpu &&
               !items[j].transfer && !issued.count(j) && !carried.count(j);
      };
      while (eligible(index + run.size())) run.push_back(index + run.size());
      bool work = false;
      for (int64_t j : run) {
        Op op = items[j].instructions[0]->op;
        if (op == Op::CallOp || op == Op::Copy || op == Op::Zero) work = true;
      }
      if (!work) return index;
      std::set<int64_t> touched;
      for (int64_t j : run)
        touched.insert(items[j].touched.begin(), items[j].touched.end());
      joinTouching(touched);
      // The worker waits for the transfers that produce its inputs.
      std::vector<int64_t> waits;
      for (size_t i = 0; i < hostWaits.size();) {
        if (!intersects(hostWaits[i].first, touched)) {
          ++i;
          continue;
        }
        int64_t event = hostWaits[i].second;
        hostWaits.erase(hostWaits.begin() + i);
        auto task = recordedIn.find(event);
        if (task != recordedIn.end()) join(task->second);
        waits.push_back(event);
      }
      int64_t task = tasks++;
      declarations.push_back(make(Op::Task, {}));
      out.push_back(
          make(Op::BeginTask, {Item::integer(task), Item::integers(waits)}));
      std::set<int64_t> used;
      for (int64_t j : run) {
        for (const Instruction* instruction : items[j].instructions) {
          out.push_back(instruction);
          Access a = planner.access(*instruction);
          for (const auto* list : {&a.reads, &a.writes, &a.defines})
            used.insert(list->begin(), list->end());
        }
        issueAfter(j, task);
      }
      int64_t follow = index + run.size();
      // Host-to-device transfers of the task's results run in the task.
      while (follow < int64_t(items.size()) && items[follow].transfer &&
             items[follow].transfer->direction == "h2d" &&
             intersects(items[follow].reads, touched) &&
             !issued.count(follow) &&
             items[follow].instructions[0]->op == Op::Copy) {
        transfer(follow, task);
        issueAfter(follow, task);
        touched.insert(items[follow].touched.begin(),
                       items[follow].touched.end());
        used.insert(items[follow].instructions[0]->args[0].i);
        used.insert(items[follow].instructions[0]->args[1].i);
        ++follow;
      }
      out.push_back(make(Op::EndTask, {}));
      joins.push_back({touched, task});
      taskBuffers[task] = std::vector<int64_t>(used.begin(), used.end());
      return follow;
    }

    std::vector<const Instruction*> run(PlanReport* report = nullptr) {
      issueAfter(-1);
      int64_t index = 0;
      while (index < int64_t(items.size())) {
        if (issued.count(index) || carried.count(index)) {
          issueAfter(index);
          ++index;
          continue;
        }
        int64_t following = lane(index);
        if (following != index) {
          index = following;
          continue;
        }
        const OverlapItem& item = items[index];
        position = index;
        if (item.transfer) {
          transfer(index);
        } else if (settle(item)) {
          out.insert(
              out.end(), item.instructions.begin(), item.instructions.end());
        }
        issueAfter(index);
        ++index;
      }
      auto pending = joins;
      for (auto& [groups, task] : pending) join(task);
      auto remaining = std::move(deviceWaits);
      deviceWaits.clear();
      for (const DeviceWait& entry : remaining) emitWait(entry);
      // The caller may access its host buffers once the schedule returns.
      std::set<int64_t> visible;
      for (size_t b = 0; b < planner.buffers.size(); ++b) {
        const std::string& storage = planner.buffers[b].storage;
        if (storage != "pinned" && storage != "internal" && storage != "arena")
          visible.insert(planner.find(b));
      }
      for (size_t i = 0; i < hostWaits.size();) {
        if (intersects(hostWaits[i].first, visible))
          hostWait(i);
        else
          ++i;
      }
      if (report) {
        std::sort(moved.begin(), moved.end());
        report->moved = moved;
        report->transfers.assign(transfers.begin(), transfers.end());
        report->tasks = tasks;
      }
      std::vector<const Instruction*> result(declarations);
      result.insert(result.end(), out.begin(), out.end());
      return result;
    }
  };

  // Bytes each device needs: its arena plus the peak of the other device
  // buffers the schedule allocates or defines, each live from its definition
  // to its release.
  // Device buffers each instruction defines with storage of its own.
  std::unordered_map<const Instruction*, std::vector<int64_t>> storage;

  std::map<std::string, int64_t> devicePeaks(
      std::vector<const Instruction*> stream, const std::set<int64_t>& arena) {
    std::vector<const Instruction*> all = stream;
    std::map<int64_t, int64_t> offsets = place(stream, arena);
    std::map<std::string, int64_t> arenas;
    for (auto [buffer, offset] : offsets) {
      int64_t& end = arenas[buffers[buffer].device];
      end = std::max(end, offset + extent(buffers[buffer]));
    }
    std::map<std::string, int64_t> live, peaks = arenas;
    // Only device memory bounds the moves; host buffers may have sizes known
    // only when the schedule runs.
    auto counted = [&](int64_t buffer) {
      const BufferSpec& layout = buffers[buffer];
      return !arena.count(buffer) &&
             (layout.storage == "internal" || layout.storage == "output") &&
             deviceType(layout.device) == "cuda";
    };
    std::unordered_set<int64_t> held;
    auto change = [&](int64_t buffer, int64_t bytes) {
      const std::string& device = buffers[buffer].device;
      int64_t& current = live[device];
      current += bytes;
      int64_t& peak = peaks[device];
      peak = std::max(peak, arenas[device] + current);
    };
    for (const Instruction* instruction : all) {
      if (instruction->op == Op::Release) {
        int64_t buffer = instruction->args[0].i;
        if (held.erase(buffer)) change(buffer, -extent(buffers[buffer]));
        continue;
      }
      if (isOrdering(instruction->op)) continue;
      auto found = storage.find(instruction);
      if (found == storage.end()) {
        Access a = access(*instruction);
        std::unordered_set<int64_t> aliased;
        for (auto [result, source] : a.aliases) aliased.insert(result);
        std::vector<int64_t> own;
        for (int64_t buffer : a.defines)
          if (!aliased.count(buffer) && counted(buffer)) own.push_back(buffer);
        found = storage.emplace(instruction, std::move(own)).first;
      }
      for (int64_t buffer : found->second)
        if (held.insert(buffer).second) change(buffer, extent(buffers[buffer]));
    }
    return peaks;
  }

  // Rewrite `instructions` with asynchronous transfers and CPU tasks. Host
  // buffers that become page-locked leave `arena`.
  void overlap(std::set<int64_t>& arena, PlanReport& report) {
    // Group declarations stay ahead of the instructions that use them.
    size_t count = 0;
    while (count < instructions.size() && instructions[count]->op == Op::Group)
      ++count;
    std::vector<const Instruction*> declarations(instructions.begin(),
                                                 instructions.begin() + count);
    std::vector<const Instruction*> body(instructions.begin() + count,
                                         instructions.end());
    std::vector<OverlapItem> items = overlapItems(body);
    if (!std::any_of(items.begin(), items.end(), [](const OverlapItem& item) {
          return item.transfer || item.cpu;
        }))
      return;
    std::map<int64_t, int64_t> members;
    for (size_t b = 0; b < buffers.size(); ++b) ++members[find(b)];
    for (const OverlapItem& item : items) {
      if (!item.transfer || item.transfer->direction == "comm") continue;
      int64_t host = item.transfer->direction == "h2d" ? item.transfer->source
                                                       : item.transfer->target;
      const std::string& storage = buffers[host].storage;
      if ((storage == "internal" || storage == "arena" || arena.count(host)) &&
          members[find(host)] == 1) {
        buffers[host].storage = "pinned";
        arena.erase(host);
      }
    }
    std::set<int64_t> arenaGroups;
    for (int64_t b : arena) arenaGroups.insert(find(b));
    std::map<int64_t, int64_t> allocations;
    std::set<int64_t> transfers;
    for (int64_t j = 0; j < int64_t(items.size()); ++j) {
      const Instruction& first = *items[j].instructions[0];
      if (first.op == Op::Alloc && arenaGroups.count(find(first.args[0].i)))
        allocations[j] = find(first.args[0].i);
      if (items[j].transfer) transfers.insert(j);
    }
    std::map<int64_t, int64_t> depends = dependencies(items, allocations);
    // Moves may not raise the memory a device needs in program order by more
    // than the largest host transfer.
    std::map<std::string, int64_t> peak = devicePeaks(body, arena);
    auto emit = [&](const std::map<int64_t, int64_t>& limits,
                    const std::map<int64_t, int64_t>& deadlines,
                    PlanReport* out = nullptr) {
      Emitter emitter(*this,
                      items,
                      issuePositions(items, limits, depends),
                      allocations,
                      arena,
                      deadlines);
      return emitter.run(out);
    };
    int64_t budget = 0;
    for (const OverlapItem& item : items)
      if (item.transfer && item.transfer->direction != "comm") {
        int64_t device = item.transfer->direction == "h2d"
                             ? item.transfer->target
                             : item.transfer->source;
        budget = std::max(budget, extent(buffers[device]));
      }
    auto neutral = [&](const std::vector<const Instruction*>& stream) {
      for (auto [device, size] : devicePeaks(stream, arena)) {
        if (deviceType(device) != "cuda") continue;
        auto found = peak.find(device);
        if (size > (found == peak.end() ? 0 : found->second) + budget)
          return false;
      }
      return true;
    };
    // A device-to-host copy from the arena, or a collective, keeps its
    // sources live until compute waits for it; without a deadline, the wait
    // precedes the next arena definition on the device.
    std::set<int64_t> held;
    {
      Emitter probe(*this,
                    items,
                    issuePositions(items, {}, depends),
                    allocations,
                    arena,
                    {});
      probe.run();
      held = probe.arenaWaits;
    }
    // The stream starts the next copy of a direction once the previous one
    // completes, so waiting after that copy holds the source without gain.
    std::map<int64_t, int64_t> latest;
    {
      std::map<std::string, int64_t> next;
      for (int64_t j = items.size() - 1; j >= 0; --j) {
        if (!items[j].transfer) continue;
        const std::string& direction = items[j].transfer->direction;
        auto found = next.find(direction);
        latest[j] = found == next.end() ? int64_t(items.size()) : found->second;
        next[direction] = j;
      }
    }
    std::map<int64_t, int64_t> limits, deadlines;
    for (int64_t k : transfers) limits[k] = -1;
    for (int64_t k : held) deadlines[k] = latest[k];
    std::vector<const Instruction*> emitted = emit(limits, deadlines);
    if (!neutral(emitted)) {
      // In program order, issue each transfer as early as it can be issued,
      // and move each such wait as late as it can be moved, without raising
      // the memory a device needs above the budget. Issuing later and
      // waiting earlier never need more memory, so each position is found by
      // bisection.
      limits.clear();
      deadlines.clear();
      for (int64_t k : transfers) {
        auto trial = limits;
        trial[k] = -1;
        auto positions = issuePositions(items, trial, depends);
        auto found = positions.find(k);
        int64_t low = found == positions.end() ? k - 1 : found->second;
        int64_t high = k - 1;
        if (low < high) {
          auto attempt = limits;
          attempt[k] = low;
          if (neutral(emit(attempt, deadlines))) high = low;
        }
        while (low < high) {
          int64_t middle = floorHalf(low + high);
          auto attempt = limits;
          attempt[k] = middle;
          if (neutral(emit(attempt, deadlines)))
            high = middle;
          else
            low = middle + 1;
        }
        if (high < k - 1) limits[k] = high;
        if (held.count(k)) {
          low = k - 1;
          high = latest[k];
          if (low < high) {
            auto attempt = deadlines;
            attempt[k] = high;
            if (neutral(emit(limits, attempt))) low = high;
          }
          while (low < high) {
            int64_t middle = floorHalf(low + high + 1);
            auto attempt = deadlines;
            attempt[k] = middle;
            if (neutral(emit(limits, attempt)))
              low = middle;
            else
              high = middle - 1;
          }
          if (low >= k) deadlines[k] = low;
        }
      }
    }
    emitted = emit(limits, deadlines, &report);
    instructions = declarations;
    instructions.insert(instructions.end(), emitted.begin(), emitted.end());
  }
};

}  // namespace

bool captureSafe(const Schedule& schedule, const ModuleSchedules& module) {
  Planner planner(schedule, module);
  return std::all_of(planner.instructions.begin(),
                     planner.instructions.end(),
                     [&](const Instruction* instruction) {
                       return planner.safe(*instruction);
                     });
}

std::vector<int64_t> destinationResults(const Schedule& schedule,
                                        const ModuleSchedules& module) {
  Planner planner(schedule, module);
  planner.group();
  std::set<int64_t> roots = planner.outputRoots();
  std::vector<int64_t> groups;
  for (int64_t buffer : schedule.outputBuffers)
    groups.push_back(planner.find(buffer));
  std::vector<int64_t> positions;
  for (size_t index = 0; index < schedule.outputs.size(); ++index) {
    auto [kind, item] = schedule.outputs[index];
    if (kind != Result::Buffer || !roots.count(schedule.outputBuffers[item]))
      continue;
    if (std::count(groups.begin(), groups.end(), groups[item]) != 1) continue;
    if (std::count(schedule.outputs.begin(),
                   schedule.outputs.end(),
                   schedule.outputs[index]) != 1)
      continue;
    positions.push_back(index);
  }
  return positions;
}

Schedule withDestinations(const Schedule& schedule,
                          const std::vector<int64_t>& positions) {
  Schedule result = schedule;
  std::set<int64_t> written;
  std::vector<int64_t> writtenOrder;
  for (int64_t position : positions) {
    int64_t buffer = schedule.outputBuffers[schedule.outputs[position].second];
    written.insert(buffer);
    writtenOrder.push_back(buffer);
  }
  result.instructions.clear();
  for (const Instruction& instruction : schedule.instructions)
    if (!((instruction.op == Op::Alloc || instruction.op == Op::Release) &&
          written.count(instruction.args[0].i)))
      result.instructions.push_back(instruction);
  for (int64_t buffer : writtenOrder)
    result.inputs.push_back({Port::Buffer, buffer});
  std::vector<int64_t> kept;
  std::map<int64_t, int64_t> renumbered;
  result.outputBuffers.clear();
  for (size_t position = 0; position < schedule.outputBuffers.size();
       ++position)
    if (!written.count(schedule.outputBuffers[position])) {
      renumbered[position] = result.outputBuffers.size();
      result.outputBuffers.push_back(schedule.outputBuffers[position]);
    }
  std::set<int64_t> dropped(positions.begin(), positions.end());
  result.outputs.clear();
  for (size_t index = 0; index < schedule.outputs.size(); ++index) {
    if (dropped.count(index)) continue;
    auto [kind, item] = schedule.outputs[index];
    result.outputs.push_back(
        {kind, kind == Result::Buffer ? renumbered.at(item) : item});
  }
  return result;
}

std::shared_ptr<Schedule> planSchedule(const Schedule& schedule,
                                       bool graphs,
                                       const ModuleSchedules& module,
                                       PlanReport& report) {
  Planner planner(schedule, module);
  planner.group();
  std::set<int64_t> arena = planner.arenaRoots();
  planner.overlap(arena, report);
  std::vector<const Instruction*> stream =
      graphs ? planner.segment() : planner.instructions;
  std::map<int64_t, int64_t> offsets = planner.place(stream, arena);
  // With Graph segments, results live at fixed addresses in the Runner's
  // output region; otherwise each execution allocates its results.
  std::set<int64_t> fixed;
  if (graphs) fixed = planner.outputRoots();
  std::vector<const Instruction*> kept;
  // Position in `kept` of each instruction of `stream`.
  std::vector<int64_t> position;
  for (const Instruction* instruction : stream) {
    position.push_back(kept.size());
    if (!((instruction->op == Op::Alloc || instruction->op == Op::Release) &&
          fixed.count(instruction->args[0].i)))
      kept.push_back(instruction);
  }
  std::map<int64_t, int64_t> outputOffsets;
  int64_t outputBytes = 0;
  for (int64_t buffer : fixed) {
    outputOffsets[buffer] = outputBytes;
    outputBytes += aligned(extent(planner.buffers[buffer]));
  }
  auto result = std::make_shared<Schedule>(schedule);
  result->graphs = graphs;
  std::vector<BufferSpec>& buffers = result->buffers;
  buffers = planner.buffers;
  std::unordered_set<int64_t> outputGroups;
  for (int64_t buffer : schedule.outputBuffers)
    outputGroups.insert(planner.find(buffer));
  for (const Instruction* instruction : kept)
    if (instruction->op == Op::Alloc) {
      int64_t buffer = instruction->args[0].i;
      if (buffer < int64_t(schedule.buffers.size()) &&
          outputGroups.count(planner.find(buffer)) &&
          buffers[buffer].storage != "pinned")
        buffers[buffer].storage = "output";
    }
  for (auto& [buffer, offset] : offsets) buffers[buffer].storage = "arena";
  for (int64_t buffer : fixed) buffers[buffer].storage = "output";
  std::map<std::string, int64_t> bytes;
  for (auto& [buffer, offset] : offsets) {
    int64_t& end = bytes[buffers[buffer].device];
    end = std::max(end, offset + extent(buffers[buffer]));
  }
  result->instructions.clear();
  result->instructions.reserve(offsets.size() + outputOffsets.size() +
                               kept.size());
  // A placed buffer's Place instruction also gives the range of instructions
  // in which it holds its storage, as positions in the planned schedule.
  const int64_t prefix = offsets.size() + outputOffsets.size();
  for (auto& [buffer, offset] : offsets) {
    auto span = planner.spans.find(buffer);
    if (span == planner.spans.end())
      result->instructions.push_back(
          {Op::Place, {Item::integer(buffer), Item::integer(offset)}});
    else
      result->instructions.push_back(
          {Op::Place,
           {Item::integer(buffer),
            Item::integer(offset),
            Item::integer(prefix + position[span->second.first]),
            Item::integer(prefix + position[span->second.second])}});
  }
  for (auto& [buffer, offset] : outputOffsets)
    result->instructions.push_back(
        {Op::PlaceOutput, {Item::integer(buffer), Item::integer(offset)}});
  for (const Instruction* instruction : kept) {
    result->instructions.push_back(*instruction);
    if (instruction->op == Op::BeginSegment) ++report.segments;
  }
  report.arenaBytes.assign(bytes.begin(), bytes.end());
  report.arenaBuffers = offsets.size();
  report.outputBytes = outputBytes;
  return result;
}

}  // namespace fhelium::schedule

// Translate exec functions into Runner schedules, following
// `fhelium.backend.runner.translate_block`, and instantiate exec fragments.

#include "fhelium-compiler/Schedule/Schedule.h"

#include "fhelium-compiler/Dialect/Exec/IR/ExecDialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"

#include <set>

using namespace mlir;
namespace ex = fhelium::exec;

namespace fhelium::schedule {

// Implemented in SchedulePlanning.cpp.
std::vector<int64_t> destinationResults(const Schedule& schedule,
                                        const ModuleSchedules& module);
Schedule withDestinations(const Schedule& schedule,
                          const std::vector<int64_t>& positions);

const char* opName(Op op) {
  static const char* names[] = {
      "call_op",      "launch",         "alloc",           "view",
      "copy",         "zero",           "collective",      "call",
      "python_call",  "assign",         "assign_register", "release",
      "int_constant", "float_constant", "int_binary",      "select",
      "begin_for",    "end_for",        "begin_if",        "begin_else",
      "end_if",       "group",          "group_query",     "begin_segment",
      "end_segment",  "place",          "place_output",    "stream",
      "event",        "use_stream",     "record",          "wait",
      "host_wait",    "task",           "begin_task",      "end_task",
      "join"};
  return names[size_t(op)];
}

namespace {

// Translation-time value of an SSA value.
struct Ref {
  enum Kind : uint8_t { None, Buffer, Int, Float, Input, Entry, Group };
  Kind kind = None;
  int64_t item = 0;
};

class Translator {
 public:
  Translator(Schedule& schedule, ModuleSchedules& module)
      : s(schedule), module(module) {}

  Schedule& s;
  ModuleSchedules& module;
  DenseMap<Value, Ref> values;
  DenseMap<int64_t, int64_t> kernels;  // table entry -> object index
  std::map<std::pair<std::string, std::vector<int64_t>>, int64_t> calls;
  DenseMap<int64_t, int64_t> groups;  // table entry -> group identifier
  std::string error;

  void fail(const Twine& message) {
    if (error.empty()) error = message.str();
  }

  // Allocation ---------------------------------------------------------------

  int64_t buffer(Type type, StringRef storage = {}) {
    BufferSpec spec;
    if (auto buffer = dyn_cast_if_present<ex::BufferType>(type)) {
      spec.storage =
          storage.empty() ? buffer.getStorage().str() : storage.str();
      if (auto sizes = buffer.getSizes()) {
        spec.hasSizes = true;
        spec.sizes.assign(sizes.asArrayRef().begin(), sizes.asArrayRef().end());
      }
      if (auto strides = buffer.getStrides()) {
        spec.hasStrides = true;
        spec.strides.assign(strides.asArrayRef().begin(),
                            strides.asArrayRef().end());
      }
      spec.dtype = buffer.getDtype().str();
      spec.device = buffer.getDevice().str();
    } else {
      spec.storage = storage.empty() ? "internal" : storage.str();
    }
    s.buffers.push_back(std::move(spec));
    return int64_t(s.buffers.size()) - 1;
  }

  int64_t registerOf(Ref::Kind kind) {
    return kind == Ref::Int ? s.intRegisters++ : s.floatRegisters++;
  }

  int64_t object(ObjectEntry entry) {
    s.objects.push_back(std::move(entry));
    return int64_t(s.objects.size()) - 1;
  }

  // The program step of the operation being translated.
  int64_t step = -1;

  void emit(Op op, std::vector<schedule::Item> args = {}) {
    s.instructions.push_back({op, std::move(args)});
    s.instructions.back().step = step;
  }

  static schedule::Item V(int64_t v) { return schedule::Item::integer(v); }
  static schedule::Item Vs(std::vector<int64_t> v) {
    return schedule::Item::integers(std::move(v));
  }

  // Values -------------------------------------------------------------------

  Ref get(Value value) {
    auto found = values.find(value);
    if (found == values.end()) {
      fail("exec value has no Runner buffer");
      return {};
    }
    return found->second;
  }

  int64_t bufferOf(Value value) {
    Ref ref = get(value);
    if (ref.kind != Ref::Buffer) fail("exec operand is not a buffer");
    return ref.item;
  }

  std::pair<int64_t, int64_t> scalar(Value value) {
    Ref ref = get(value);
    if (ref.kind == Ref::Int) return {IntRegister, ref.item};
    if (ref.kind == Ref::Float) return {FloatRegister, ref.item};
    fail("exec operand is not a host scalar");
    return {IntRegister, 0};
  }

  std::pair<int64_t, int64_t> operand(Value value) {
    Ref ref = get(value);
    if (ref.kind == Ref::Buffer) return {Buffer, ref.item};
    return scalar(value);
  }

  Ref like(Ref source) {
    if (source.kind == Ref::Buffer) return {Ref::Buffer, buffer(Type())};
    if (source.kind == Ref::Int || source.kind == Ref::Float)
      return {source.kind, registerOf(source.kind)};
    fail("Structured control flow carries Tensors and host scalars only");
    return {};
  }

  void assign(Ref target, Value source) {
    if (target.kind == Ref::Buffer) {
      emit(Op::Assign, {V(target.item), V(bufferOf(source))});
      return;
    }
    auto [kind, reg] = scalar(source);
    if ((kind == IntRegister) != (target.kind == Ref::Int))
      fail("Host register kinds differ across control flow");
    emit(Op::AssignRegister, {V(target.item), V(reg)});
  }

  void assignAll(ArrayRef<Ref> targets, ValueRange sources) {
    // Stage through temporaries so permuted carried values do not overwrite
    // each other.
    std::vector<Ref> staged;
    for (auto [target, source] : llvm::zip(targets, sources)) {
      Ref temporary = like(target);
      assign(temporary, source);
      staged.push_back(temporary);
    }
    for (auto [target, temporary] : llvm::zip(targets, staged))
      emit(target.kind == Ref::Buffer ? Op::Assign : Op::AssignRegister,
           {V(target.item), V(temporary.item)});
  }

  // Blocks ---------------------------------------------------------------

  static bool isTerminator(Operation* op) {
    return isa<func::ReturnOp, scf::YieldOp, ex::YieldOp>(op);
  }

  // Translate the operations of `block` and return its terminator. A buffer
  // created by an operation of this block is released after the last
  // operation of the block that reads it or a value derived from it by a
  // later operation, counting reads in nested regions at their enclosing
  // operation.
  Operation* block(Block& block) {
    std::vector<Operation*> ops;
    for (Operation& op : block) ops.push_back(&op);
    DenseMap<Value, int64_t> lastUse;
    for (size_t index = 0; index < ops.size(); ++index)
      ops[index]->walk([&](Operation* nested) {
        for (Value value : nested->getOperands()) lastUse[value] = index;
      });
    // Owned buffers in first-ownership order, with the latest last use of
    // their values; a buffer is released at the first operation index not
    // before that last use. Buckets hold candidates by release index.
    DenseMap<int64_t, size_t> order;
    std::vector<int64_t> owned, latest;
    std::vector<bool> released;
    std::vector<std::vector<size_t>> buckets(ops.size());
    auto own = [&](int64_t buffer, Value value, size_t index) {
      auto [it, inserted] = order.try_emplace(buffer, latest.size());
      if (inserted) {
        owned.push_back(buffer);
        latest.push_back(-1);
        released.push_back(false);
      }
      size_t owner = it->second;
      auto use = lastUse.find(value);
      if (use != lastUse.end() && use->second > latest[owner])
        latest[owner] = use->second;
      size_t at = std::max<int64_t>(latest[owner], index);
      buckets[at].push_back(owner);
    };
    for (size_t index = 0; index < ops.size(); ++index) {
      Operation* op = ops[index];
      if (isTerminator(op)) return op;
      int64_t first = s.buffers.size();
      auto location = dyn_cast<FileLineColLoc>(op->getLoc());
      step = location && location.getFilename() == "step"
                 ? int64_t(location.getLine())
                 : -1;
      operation(op);
      if (!error.empty()) return nullptr;
      for (Value result : op->getResults()) {
        auto found = values.find(result);
        if (found != values.end() && found->second.kind == Ref::Buffer &&
            found->second.item >= first && !persistent(found->second.item))
          own(found->second.item, result, index);
      }
      for (Value value : op->getOperands()) {
        auto found = values.find(value);
        if (found == values.end() || found->second.kind != Ref::Buffer)
          continue;
        auto owner = order.find(found->second.item);
        if (owner == order.end()) continue;
        // A value derived from an owned buffer keeps it live.
        for (Value result : op->getResults())
          own(found->second.item, result, index);
      }
      std::vector<size_t> due;
      for (size_t owner : buckets[index])
        if (!released[owner] && latest[owner] <= int64_t(index)) {
          released[owner] = true;
          due.push_back(owner);
        }
      buckets[index].clear();
      if (due.empty()) continue;
      llvm::sort(due);
      for (size_t owner : due) emit(Op::Release, {V(owned[owner])});
    }
    return nullptr;
  }

  bool persistent(int64_t buffer) {
    const std::string& storage = s.buffers[buffer].storage;
    return storage == "material" || storage == "state";
  }

  // Operations -----------------------------------------------------------

  void operation(Operation* op) {
    if (auto call = dyn_cast<ex::CallOperatorOp>(op)) return callOp(call);
    if (auto launch = dyn_cast<ex::LaunchOp>(op)) return this->launch(launch);
    if (auto alloc = dyn_cast<ex::AllocOp>(op)) {
      int64_t b = buffer(alloc.getType());
      values[alloc.getResult()] = {Ref::Buffer, b};
      return emit(Op::Alloc, {V(b)});
    }
    if (auto view = dyn_cast<ex::ViewOp>(op)) {
      int64_t b = buffer(view.getType());
      values[view.getResult()] = {Ref::Buffer, b};
      return emit(Op::View,
                  {V(b),
                   V(bufferOf(view.getSource())),
                   Vs(integers(view.getSizes())),
                   Vs(integers(view.getStrides())),
                   V(view.getOffset())});
    }
    if (auto copy = dyn_cast<ex::CopyOp>(op))
      return emit(
          Op::Copy,
          {V(bufferOf(copy.getTarget())), V(bufferOf(copy.getSource()))});
    if (auto zero = dyn_cast<ex::ZeroOp>(op))
      return emit(Op::Zero, {V(bufferOf(zero.getTarget()))});
    if (auto material = dyn_cast<ex::MaterialOp>(op)) {
      int64_t b = buffer(material.getType(), "material");
      values[material.getResult()] = {Ref::Buffer, b};
      s.bindings.push_back(
          {b, Binding::Material, material.getSymbol().str(), -1, {}});
      return;
    }
    if (auto constant = dyn_cast<ex::ConstantOp>(op)) {
      int64_t b = buffer(constant.getType(), "material");
      values[constant.getResult()] = {Ref::Buffer, b};
      s.bindings.push_back(
          {b, Binding::Constant, {}, int64_t(constant.getObject()), {}});
      return;
    }
    if (auto state = dyn_cast<ex::StateOp>(op)) {
      int64_t b = buffer(state.getType(), "state");
      values[state.getResult()] = {Ref::Buffer, b};
      s.bindings.push_back({b,
                            Binding::State,
                            {},
                            int64_t(state.getResource()),
                            state.getField().str()});
      return;
    }
    if (auto resource = dyn_cast<ex::ResourceOp>(op)) {
      int64_t entry = resource.getObject();
      if (resource.getType().getKind() == "process-group") {
        auto [it, inserted] = groups.try_emplace(entry, s.groups.size());
        if (inserted) s.groups.push_back(entry);
        values[resource.getResult()] = {Ref::Group, it->second};
      } else {
        values[resource.getResult()] = {Ref::Entry, entry};
      }
      return;
    }
    if (auto query = dyn_cast<ex::GroupQueryOp>(op)) {
      int64_t reg = registerOf(Ref::Int);
      emit(Op::GroupQuery,
           {schedule::Item::string(query.getKind().str()),
            V(reg),
            V(groupOf(query.getGroup()))});
      values[query.getResult()] = {Ref::Int, reg};
      return;
    }
    if (auto collective = dyn_cast<ex::CollectiveOp>(op)) {
      std::vector<int64_t> buffers;
      for (Value value : collective.getBuffers())
        buffers.push_back(bufferOf(value));
      size_t count = collective.getInputCount();
      return emit(Op::Collective,
                  {schedule::Item::string(collective.getKind().str()),
                   V(groupOf(collective.getGroup())),
                   Vs({buffers.begin(), buffers.begin() + count}),
                   Vs({buffers.begin() + count, buffers.end()}),
                   Vs(integers(collective.getOptions()))});
    }
    if (auto call = dyn_cast<ex::CallScheduleOp>(op)) return callSchedule(call);
    if (auto call = dyn_cast<ex::PythonCallOp>(op)) return pythonCall(call);
    if (auto cast = dyn_cast<UnrealizedConversionCastOp>(op)) {
      for (auto [source, result] :
           llvm::zip(cast.getInputs(), cast.getOutputs())) {
        auto found = values.find(source);
        values[result] = found == values.end() ? Ref() : found->second;
      }
      return;
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      Attribute value = constant.getValue();
      if (auto integer = dyn_cast<IntegerAttr>(value)) {
        int64_t reg = registerOf(Ref::Int);
        const APInt& bits = integer.getValue();
        emit(Op::IntConstant,
             {V(reg),
              V(bits.getBitWidth() == 1 ? int64_t(bits.getZExtValue())
                                        : bits.getSExtValue())});
        values[constant.getResult()] = {Ref::Int, reg};
      } else {
        int64_t reg = registerOf(Ref::Float);
        schedule::Item literal;
        literal.kind = schedule::Item::Float;
        literal.f = cast<FloatAttr>(value).getValueAsDouble();
        emit(Op::FloatConstant, {V(reg), literal});
        values[constant.getResult()] = {Ref::Float, reg};
      }
      return;
    }
    if (const char* name = binaryName(op)) return binary(name, op);
    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      static const char* predicates[] = {
          "eq", "ne", "lt", "le", "gt", "ge", "lt", "le", "gt", "ge"};
      return binary(predicates[size_t(cmp.getPredicate())], op);
    }
    if (auto indexCast = dyn_cast<arith::IndexCastOp>(op)) {
      auto [kind, reg] = scalar(indexCast.getIn());
      int64_t target = registerOf(Ref::Int);
      emit(Op::AssignRegister, {V(target), V(reg)});
      values[indexCast.getResult()] = {Ref::Int, target};
      return;
    }
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      auto [ck, condition] = scalar(select.getCondition());
      if (get(select.getTrueValue()).kind == Ref::Buffer)
        return fail("Runner selects host registers only");
      auto [kind, lhs] = scalar(select.getTrueValue());
      auto [rk, rhs] = scalar(select.getFalseValue());
      Ref::Kind target = kind == IntRegister ? Ref::Int : Ref::Float;
      int64_t reg = registerOf(target);
      emit(Op::Select, {V(reg), V(condition), V(lhs), V(rhs)});
      values[select.getResult()] = {target, reg};
      return;
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) return forOp(loop);
    if (auto branch = dyn_cast<scf::IfOp>(op)) return ifOp(branch);
    fail("Runner cannot execute " + op->getName().getStringRef());
  }

  static std::vector<int64_t> integers(ArrayAttr array) {
    std::vector<int64_t> result;
    for (Attribute item : array)
      result.push_back(cast<IntegerAttr>(item).getValue().getSExtValue());
    return result;
  }

  int64_t groupOf(Value value) {
    Ref ref = get(value);
    if (ref.kind != Ref::Group) fail("exec operand is not a process group");
    return ref.item;
  }

  static const char* binaryName(Operation* op) {
    if (isa<arith::AddIOp>(op)) return "add";
    if (isa<arith::SubIOp>(op)) return "sub";
    if (isa<arith::MulIOp>(op)) return "mul";
    if (isa<arith::DivUIOp, arith::DivSIOp, arith::FloorDivSIOp>(op))
      return "div";
    if (isa<arith::RemUIOp, arith::RemSIOp>(op)) return "rem";
    if (isa<arith::MinUIOp, arith::MinSIOp>(op)) return "min";
    if (isa<arith::MaxUIOp, arith::MaxSIOp>(op)) return "max";
    return nullptr;
  }

  void binary(const char* name, Operation* op) {
    auto [lk, lhs] = scalar(op->getOperand(0));
    auto [rk, rhs] = scalar(op->getOperand(1));
    if (lk != IntRegister || rk != IntRegister)
      return fail(op->getName().getStringRef() + " requires integer registers");
    int64_t target = registerOf(Ref::Int);
    emit(Op::IntBinary,
         {schedule::Item::string(name), V(target), V(lhs), V(rhs)});
    values[op->getResult(0)] = {Ref::Int, target};
  }

  void forOp(scf::ForOp loop) {
    std::vector<int64_t> bounds;
    for (Value value :
         {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()})
      bounds.push_back(scalar(value).second);
    Block& body = *loop.getBody();
    int64_t induction = registerOf(Ref::Int);
    values[body.getArgument(0)] = {Ref::Int, induction};
    std::vector<Ref> carried;
    for (Value value : loop.getInitArgs()) carried.push_back(like(get(value)));
    assignAll(carried, loop.getInitArgs());
    for (auto [argument, target] :
         llvm::zip(body.getArguments().drop_front(), carried))
      values[argument] = target;
    emit(Op::BeginFor,
         {V(induction), V(bounds[0]), V(bounds[1]), V(bounds[2])});
    Operation* terminator = block(body);
    if (!error.empty()) return;
    assignAll(carried, terminator->getOperands());
    emit(Op::EndFor);
    for (auto [result, target] : llvm::zip(loop.getResults(), carried))
      values[result] = target;
  }

  void ifOp(scf::IfOp branch) {
    int64_t condition = scalar(branch.getCondition()).second;
    std::vector<Ref> results;
    bool known = false;
    emit(Op::BeginIf, {V(condition)});
    for (int index = 0; index < 2; ++index) {
      Region& region = index ? branch.getElseRegion() : branch.getThenRegion();
      if (index) emit(Op::BeginElse);
      if (region.empty()) continue;
      Operation* terminator = block(region.front());
      if (!error.empty()) return;
      ValueRange operands =
          terminator ? terminator->getOperands() : ValueRange();
      if (!known) {
        for (Value value : operands) results.push_back(like(get(value)));
        known = true;
      }
      assignAll(results, operands);
    }
    emit(Op::EndIf);
    for (auto [result, target] : llvm::zip(branch.getResults(), results))
      values[result] = target;
  }

  // exec operations ------------------------------------------------------

  static schedule::Item constant(Attribute attribute) {
    schedule::Item value;
    if (isa<UnitAttr>(attribute)) return value;
    if (auto integer = dyn_cast<IntegerAttr>(attribute)) {
      if (integer.getType().isInteger(1)) {
        value.kind = schedule::Item::Bool;
        value.i = integer.getValue().getBoolValue();
      } else {
        value.kind = schedule::Item::Int;
        value.i = integer.getValue().getSExtValue();
      }
      return value;
    }
    if (auto real = dyn_cast<FloatAttr>(attribute)) {
      value.kind = schedule::Item::Float;
      value.f = real.getValueAsDouble();
      return value;
    }
    if (auto string = dyn_cast<StringAttr>(attribute))
      return schedule::Item::string(string.str());
    if (auto torch = dyn_cast<ex::TorchConstantAttr>(attribute)) {
      value.kind = schedule::Item::Torch;
      value.s = torch.getKind().str();
      value.s2 = torch.getValue().str();
      return value;
    }
    auto array = cast<ArrayAttr>(attribute);
    value.kind = schedule::Item::List;
    for (Attribute item : array) value.items.push_back(constant(item));
    return value;
  }

  void arguments(ArrayAttr attributes,
                 OperandRange operands,
                 std::vector<int64_t>& kinds,
                 std::vector<schedule::Item>& items,
                 std::vector<schedule::Item>* signature = nullptr) {
    for (Attribute attribute : attributes) {
      if (auto ref = dyn_cast<ex::OperandRefAttr>(attribute)) {
        auto [kind, item] = operand(operands[ref.getIndex()]);
        kinds.push_back(kind);
        items.push_back(V(item));
        continue;
      }
      auto array = dyn_cast<ArrayAttr>(attribute);
      if (array && llvm::any_of(array, [](Attribute item) {
            return isa<ex::OperandRefAttr>(item);
          })) {
        std::vector<int64_t> buffers;
        for (Attribute item : array) {
          if (auto ref = dyn_cast<ex::OperandRefAttr>(item))
            buffers.push_back(bufferOf(operands[ref.getIndex()]));
          else if (isa<UnitAttr>(item))
            buffers.push_back(-1);
          else
            fail("Runner operator lists mix buffers with constants");
        }
        kinds.push_back(BufferList);
        items.push_back(Vs(std::move(buffers)));
        continue;
      }
      schedule::Item value = constant(attribute);
      if (value.kind == schedule::Item::List && value.items.empty()) {
        kinds.push_back(EmptyList);
        items.push_back(V(0));
      } else {
        kinds.push_back(Constant);
        items.push_back(std::move(value));
      }
    }
  }

  std::vector<int64_t> resultBuffers(ResultRange results) {
    std::vector<int64_t> buffers;
    for (Value result : results) {
      int64_t b = buffer(result.getType());
      values[result] = {Ref::Buffer, b};
      buffers.push_back(b);
    }
    return buffers;
  }

  void callOp(ex::CallOperatorOp op) {
    std::vector<int64_t> kinds;
    std::vector<schedule::Item> items;
    arguments(op.getArguments(), op.getInputs(), kinds, items);
    std::vector<int64_t> results = resultBuffers(op.getOutputs());
    schedule::Item list;
    list.kind = schedule::Item::List;
    list.items = std::move(items);
    emit(Op::CallOp,
         {schedule::Item::string(op.getSchema().str()),
          Vs(std::move(kinds)),
          std::move(list),
          Vs(std::move(results))});
  }

  void launch(ex::LaunchOp op) {
    int64_t entry = op.getKernel();
    auto [it, inserted] = kernels.try_emplace(entry, 0);
    if (inserted) {
      ObjectEntry kernel;
      kernel.kind = ObjectEntry::Kernel;
      kernel.entry = entry;
      it->second = object(std::move(kernel));
    }
    std::vector<int64_t> kinds;
    std::vector<schedule::Item> items;
    arguments(op.getArguments(), op.getInputs(), kinds, items);
    schedule::Item reference, list, signature;
    reference.kind = schedule::Item::Object;
    reference.i = it->second;
    list.kind = schedule::Item::List;
    list.items = std::move(items);
    signature.kind = schedule::Item::Entry;
    signature.i = op.getSignature();
    emit(Op::Launch,
         {reference,
          V(op.getDevice()),
          Vs(integers(op.getGrid())),
          Vs(std::move(kinds)),
          std::move(list),
          signature});
  }

  void callSchedule(ex::CallScheduleOp op) {
    std::vector<int64_t> destinations;
    if (auto attribute = op.getDestinationsAttr())
      destinations.assign(attribute.asArrayRef().begin(),
                          attribute.asArrayRef().end());
    auto key = std::make_pair(op.getCallee().str(), destinations);
    auto [it, inserted] = calls.try_emplace(key, 0);
    if (inserted) {
      ObjectEntry callee;
      callee.kind = ObjectEntry::Call;
      callee.callee = key.first;
      callee.destinations = destinations;
      it->second = object(std::move(callee));
    }
    std::vector<int64_t> groups[5];
    for (Value value : op.getInputs()) {
      auto [kind, item] = operand(value);
      groups[kind].push_back(item);
    }
    std::vector<int64_t> results = resultBuffers(op.getOutputs());
    schedule::Item reference;
    reference.kind = schedule::Item::Object;
    reference.i = it->second;
    emit(Op::Call,
         {reference,
          Vs(groups[Buffer]),
          Vs(groups[IntRegister]),
          Vs(groups[FloatRegister]),
          Vs(std::move(results))});
  }

  void pythonCall(ex::PythonCallOp op) {
    std::vector<int64_t> groups[5];
    auto pass = [&](Value value) {
      auto [kind, item] = operand(value);
      groups[kind].push_back(item);
      return kind;
    };
    ObjectEntry callee;
    callee.kind = ObjectEntry::Python;
    callee.entry = op.getCallee();
    for (Value value : op.getInputs()) callee.kinds.push_back(pass(value));
    for (Region& region : op.getBodies()) {
      Block& body = region.front();
      DenseSet<Value> defined(body.getArguments().begin(),
                              body.getArguments().end());
      body.walk([&](Operation* nested) {
        for (Value result : nested->getResults()) defined.insert(result);
        for (Region& inner : nested->getRegions())
          for (Block& block : inner)
            for (Value argument : block.getArguments())
              defined.insert(argument);
      });
      // Values read from the enclosing schedule: Runner buffers and registers
      // become body inputs, other bound values stay fixed.
      llvm::SetVector<Value> free;
      body.walk([&](Operation* nested) {
        for (Value value : nested->getOperands())
          if (!defined.contains(value)) free.insert(value);
      });
      std::vector<Value> passed;
      DenseMap<Value, Ref> fixed;
      for (Value value : free) {
        Ref ref = get(value);
        if (ref.kind == Ref::Buffer || ref.kind == Ref::Int ||
            ref.kind == Ref::Float)
          passed.push_back(value);
        else
          fixed[value] = ref;
      }
      auto nested = std::make_shared<Schedule>();
      Translator inner(*nested, module);
      inner.values = fixed;
      // Region arguments take their layout; captured buffers have none.
      std::vector<Argument> arguments;
      for (Value argument : body.getArguments())
        arguments.push_back({argument, Ref::Buffer, argument.getType()});
      for (Value value : passed)
        arguments.push_back({value, get(value).kind, Type()});
      inner.function(arguments, body, {});
      if (!inner.error.empty()) return fail(inner.error);
      std::vector<int64_t> captured;
      for (Value value : passed) captured.push_back(pass(value));
      callee.bodies.push_back(std::move(nested));
      callee.captured.push_back(std::move(captured));
    }
    int64_t reference = object(std::move(callee));
    std::vector<int64_t> results = resultBuffers(op.getOutputs());
    schedule::Item ref;
    ref.kind = schedule::Item::Object;
    ref.i = reference;
    emit(Op::PythonCall,
         {ref,
          Vs(groups[Buffer]),
          Vs(groups[IntRegister]),
          Vs(groups[FloatRegister]),
          Vs(std::move(results))});
  }

  // Function ---------------------------------------------------------------

  // A schedule input: `Ref::Buffer` inputs take the layout of `type`,
  // `Ref::Input` inputs are passed-through objects.
  struct Argument {
    Value value;
    Ref::Kind kind;
    Type type;
  };

  void function(ArrayRef<Argument> arguments,
                Block& body,
                ArrayRef<bool> readInPlace) {
    for (auto [index, entry] : llvm::enumerate(arguments)) {
      auto [value, kind, type] = entry;
      if (kind == Ref::Buffer) {
        int64_t b = buffer(type, "input");
        values[value] = {Ref::Buffer, b};
        s.inputs.push_back({Port::Buffer, b});
        if (index < readInPlace.size() && readInPlace[index])
          s.readInPlace.push_back(b);
      } else if (kind == Ref::Int || kind == Ref::Float) {
        int64_t reg = registerOf(kind);
        values[value] = {kind, reg};
        s.inputs.push_back({kind == Ref::Int ? Port::Int : Port::Float, reg});
      } else {
        values[value] = {Ref::Input, int64_t(index)};
        s.inputs.push_back({Port::Value, int64_t(index)});
      }
    }
    Operation* terminator = block(body);
    if (!error.empty()) return;
    for (Value value : terminator ? terminator->getOperands() : ValueRange()) {
      Ref ref = get(value);
      if (ref.kind == Ref::Buffer) {
        s.outputs.push_back({Result::Buffer, int64_t(s.outputBuffers.size())});
        s.outputBuffers.push_back(ref.item);
      } else if (ref.kind == Ref::Input) {
        s.outputs.push_back({Result::Input, ref.item});
      } else if (ref.kind == Ref::Entry) {
        s.outputs.push_back({Result::Entry, ref.item});
      } else {
        return fail("Runner schedules return Tensor buffers only");
      }
    }
    // Groups are declared before the instructions that use them.
    std::vector<Instruction> declarations(s.groups.size(), {Op::Group, {}});
    s.instructions.insert(
        s.instructions.begin(), declarations.begin(), declarations.end());
  }
};

Ref::Kind argumentKind(Type type) {
  if (isa<ex::BufferType>(type)) return Ref::Buffer;
  if (isa<IndexType, IntegerType>(type)) return Ref::Int;
  if (isa<FloatType>(type)) return Ref::Float;
  return Ref::Input;
}

// The interface of a separately compiled function that the declaration
// `function` names: input buffers for its arguments and output buffers for its
// results, with the layouts of their types. `exec.capture_safe` marks a
// function whose instructions may run in a captured segment.
Schedule opaqueSchedule(func::FuncOp function) {
  Schedule s;
  s.opaque = true;
  s.opaqueSafe = bool(function->getAttr("exec.capture_safe"));
  auto spec = [](Type type, const char* storage) {
    auto buffer = cast<ex::BufferType>(type);
    BufferSpec result;
    result.storage = storage;
    if (auto sizes = buffer.getSizes()) {
      result.hasSizes = true;
      result.sizes.assign(sizes.asArrayRef().begin(), sizes.asArrayRef().end());
    }
    if (auto strides = buffer.getStrides()) {
      result.hasStrides = true;
      result.strides.assign(strides.asArrayRef().begin(),
                            strides.asArrayRef().end());
    }
    result.dtype = buffer.getDtype().str();
    result.device = buffer.getDevice().str();
    return result;
  };
  for (Type type : function.getArgumentTypes()) {
    s.inputs.push_back({Port::Buffer, int64_t(s.buffers.size())});
    s.buffers.push_back(spec(type, "input"));
  }
  for (Type type : function.getResultTypes()) {
    s.outputs.push_back({Result::Buffer, int64_t(s.outputBuffers.size())});
    s.outputBuffers.push_back(int64_t(s.buffers.size()));
    s.buffers.push_back(spec(type, "output"));
  }
  return s;
}

// Rewrite the plain calls of `function` to destination form.
void placeDestinations(func::FuncOp function, ModuleSchedules& module) {
  SmallVector<ex::CallScheduleOp> calls;
  function.walk([&](ex::CallScheduleOp call) {
    if (!call.getDestinationsAttr()) calls.push_back(call);
  });
  for (ex::CallScheduleOp call : calls) {
    const Schedule& callee = *module.functions.at(call.getCallee().str());
    std::vector<int64_t> positions = destinationResults(callee, module);
    OpBuilder builder(call);
    SmallVector<Value> operands(call.getInputs());
    DenseMap<int64_t, Value> written;
    for (int64_t position : positions) {
      const BufferSpec& spec =
          callee.buffers[callee.outputBuffers[callee.outputs[position].second]];
      auto type =
          ex::BufferType::get(builder.getContext(),
                              "arena",
                              builder.getDenseI64ArrayAttr(spec.sizes),
                              builder.getDenseI64ArrayAttr(spec.strides),
                              spec.dtype,
                              spec.device);
      Value storage = builder.create<ex::AllocOp>(call.getLoc(), type);
      written[position] = storage;
      operands.push_back(storage);
    }
    SmallVector<Type> types;
    for (auto [position, result] : llvm::enumerate(call.getOutputs()))
      if (!written.count(position)) types.push_back(result.getType());
    auto replacement = builder.create<ex::CallScheduleOp>(
        call.getLoc(),
        types,
        call.getCalleeAttr(),
        builder.getDenseI64ArrayAttr(positions),
        operands);
    auto returned = replacement.getOutputs().begin();
    for (auto [position, result] : llvm::enumerate(call.getOutputs()))
      result.replaceAllUsesWith(written.count(position) ? written[position]
                                                        : *returned++);
    call.erase();
  }
}

}  // namespace

std::shared_ptr<Schedule> ModuleSchedules::form(
    const std::string& name, const std::vector<int64_t>& destinations) {
  if (destinations.empty()) return functions.at(name);
  auto key = std::make_pair(name, destinations);
  auto found = forms.find(key);
  if (found != forms.end()) return found->second;
  auto result = std::make_shared<Schedule>(
      withDestinations(*functions.at(name), destinations));
  forms[key] = result;
  return result;
}

std::shared_ptr<ModuleSchedules> translateModule(
    MlirOperation moduleOp,
    const std::vector<std::string>& names,
    SchemaLookup schema) {
  auto result = std::make_shared<ModuleSchedules>();
  result->schema = std::move(schema);
  auto module = cast<ModuleOp>(unwrap(moduleOp));
  SymbolTable symbols(module);
  // Callees before callers.
  std::vector<func::FuncOp> order;
  std::set<std::string> visited;
  std::function<void(func::FuncOp)> visit = [&](func::FuncOp function) {
    if (!visited.insert(function.getSymName().str()).second) return;
    if (function.isExternal()) {
      order.push_back(function);
      return;
    }
    function.walk([&](ex::CallScheduleOp call) {
      if (auto callee = symbols.lookup<func::FuncOp>(call.getCallee()))
        visit(callee);
      else if (result->error.empty())
        result->error = "exec function @" + call.getCallee().str() +
                        " is not in the module";
    });
    order.push_back(function);
  };
  for (const std::string& name : names) {
    auto function = symbols.lookup<func::FuncOp>(name);
    if (!function) {
      result->error = "exec function @" + name + " is not in the module";
      return result;
    }
    visit(function);
  }
  if (!result->error.empty()) return result;
  for (func::FuncOp function : order) {
    if (function.isExternal()) {
      result->functions[function.getSymName().str()] =
          std::make_shared<Schedule>(opaqueSchedule(function));
      continue;
    }
    placeDestinations(function, *result);
    auto schedule = std::make_shared<Schedule>();
    Translator translator(*schedule, *result);
    Block& body = function.getBody().front();
    std::vector<Translator::Argument> arguments;
    std::vector<bool> inPlace;
    for (auto [index, argument] : llvm::enumerate(body.getArguments())) {
      arguments.push_back(
          {argument, argumentKind(argument.getType()), argument.getType()});
      inPlace.push_back(bool(function.getArgAttr(index, "exec.read_in_place")));
    }
    SmallVector<bool> readInPlace(inPlace.begin(), inPlace.end());
    translator.function(arguments, body, readInPlace);
    if (!translator.error.empty()) {
      result->error =
          "@" + function.getSymName().str() + ": " + translator.error;
      return result;
    }
    // Expanded for the process rank, directly or through a callee.
    schedule->fixedRank = bool(function->getAttr("exec.fixed_rank"));
    for (const ObjectEntry& object : schedule->objects)
      if (object.kind == ObjectEntry::Call)
        schedule->fixedRank |= result->functions.at(object.callee)->fixedRank;
    result->functions[function.getSymName().str()] = std::move(schedule);
  }
  return result;
}

std::string instantiate(MlirOperation moduleOp,
                        const std::string& name,
                        const std::vector<std::string>& argumentTypes,
                        const std::vector<std::string>& fragments,
                        const std::vector<std::string>& callees,
                        const int64_t* calls,
                        size_t count,
                        const std::vector<int64_t>& outputs,
                        const std::vector<bool>& readInPlace,
                        const std::vector<std::string>& materials) {
  auto module = cast<ModuleOp>(unwrap(moduleOp));
  MLIRContext* context = module.getContext();
  SymbolTable symbols(module);
  // Ids with a material symbol are `exec.material` reads; the others are
  // function arguments in id order.
  SmallVector<Type> idTypes, types;
  for (auto [index, text] : llvm::enumerate(argumentTypes)) {
    Type type = parseType(text, context);
    if (!type) return "cannot parse argument type " + text;
    idTypes.push_back(type);
    if (index >= materials.size() || materials[index].empty())
      types.push_back(type);
  }
  std::vector<func::FuncOp> bodies, called;
  for (auto [names, functions] :
       {std::pair{&fragments, &bodies}, std::pair{&callees, &called}})
    for (const std::string& symbol : *names) {
      functions->push_back(symbols.lookup<func::FuncOp>(symbol));
      if (!functions->back())
        return "exec function @" + symbol.substr(0, 80) +
               " is not in the module";
    }

  OpBuilder builder(context);
  builder.setInsertionPointToEnd(module.getBody());
  Location location = builder.getUnknownLoc();
  auto function = builder.create<func::FuncOp>(
      location, name, builder.getFunctionType(types, {}));
  Block* entry = function.addEntryBlock();
  builder.setInsertionPointToEnd(entry);
  DenseMap<int64_t, Value> values;
  SmallVector<unsigned> argumentIds;
  for (auto [index, type] : llvm::enumerate(idTypes)) {
    if (index < materials.size() && !materials[index].empty()) {
      values[index] = builder.create<ex::MaterialOp>(
          location, type, builder.getStringAttr(materials[index]));
    } else {
      values[index] = entry->getArgument(argumentIds.size());
      argumentIds.push_back(index);
    }
  }
  // Operations of program step k, the k-th call, carry the location
  // `step:k:0`; translation attributes their instructions to the step.
  size_t position = 0;
  for (unsigned step = 0; position < count; ++step) {
    Location here = FileLineColLoc::get(context, "step", step, 0);
    int64_t fragment = calls[position++];
    int64_t operandCount = calls[position++];
    SmallVector<Value> operands;
    for (int64_t i = 0; i < operandCount; ++i)
      operands.push_back(values.lookup(calls[position++]));
    int64_t resultCount = calls[position++];
    ValueRange results;
    SmallVector<Value> yielded;
    if (fragment >= 0) {
      func::FuncOp body = bodies[fragment];
      IRMapping mapping;
      Block& block = body.getBody().front();
      mapping.map(block.getArguments(), operands);
      for (Operation& op : block.without_terminator())
        builder.clone(op, mapping)->walk([&](Operation* cloned) {
          cloned->setLoc(here);
        });
      for (Value value : block.getTerminator()->getOperands())
        yielded.push_back(mapping.lookupOrDefault(value));
      results = yielded;
    } else if (func::FuncOp callee = called[-fragment - 1];
               callee.isExternal()) {
      // A separately compiled function: its Runner returns results in its own
      // storage, which its next call overwrites, so they are copied to arena
      // buffers. No destination form is derived for it. An operand whose
      // layout differs from the argument layout it was compiled for, such as
      // a batch item view, is copied to an arena buffer of that layout.
      for (auto [operand, type] :
           llvm::zip(operands, callee.getArgumentTypes())) {
        auto expected = cast<ex::BufferType>(type);
        auto actual = dyn_cast<ex::BufferType>(operand.getType());
        if (actual && actual.getSizes() == expected.getSizes() &&
            actual.getStrides() == expected.getStrides() && actual.getSizes() &&
            actual.getStrides())
          continue;
        Value storage = builder.create<ex::AllocOp>(
            here,
            ex::BufferType::get(context,
                                "arena",
                                expected.getSizes(),
                                expected.getStrides(),
                                expected.getDtype(),
                                expected.getDevice()));
        builder.create<ex::CopyOp>(here, storage, operand);
        operand = storage;
      }
      SmallVector<Type> types;
      for (Type type : callee.getResultTypes()) {
        auto buffer = cast<ex::BufferType>(type);
        types.push_back(ex::BufferType::get(context,
                                            "internal",
                                            buffer.getSizes(),
                                            buffer.getStrides(),
                                            buffer.getDtype(),
                                            buffer.getDevice()));
      }
      auto call = builder.create<ex::CallScheduleOp>(
          here,
          types,
          FlatSymbolRefAttr::get(callee.getSymNameAttr()),
          builder.getDenseI64ArrayAttr({}),
          operands);
      for (auto [type, returned] :
           llvm::zip(callee.getResultTypes(), call.getOutputs())) {
        auto buffer = cast<ex::BufferType>(type);
        Value storage = builder.create<ex::AllocOp>(
            here,
            ex::BufferType::get(context,
                                "arena",
                                buffer.getSizes(),
                                buffer.getStrides(),
                                buffer.getDtype(),
                                buffer.getDevice()));
        builder.create<ex::CopyOp>(here, storage, returned);
        yielded.push_back(storage);
      }
      results = yielded;
    } else {
      // Call results are storage that the callee returns.
      SmallVector<Type> types;
      for (Type type : callee.getResultTypes()) {
        auto buffer = dyn_cast<ex::BufferType>(type);
        types.push_back(buffer ? ex::BufferType::get(context,
                                                     "internal",
                                                     buffer.getSizes(),
                                                     buffer.getStrides(),
                                                     buffer.getDtype(),
                                                     buffer.getDevice())
                               : type);
      }
      results = builder
                    .create<ex::CallScheduleOp>(
                        here,
                        types,
                        FlatSymbolRefAttr::get(callee.getSymNameAttr()),
                        DenseI64ArrayAttr(),
                        operands)
                    .getOutputs();
    }
    if (int64_t(results.size()) != resultCount)
      return "call result count differs from its fragment's results";
    for (Value result : results) values[calls[position++]] = result;
  }
  SmallVector<Value> returned;
  for (int64_t output : outputs) returned.push_back(values.lookup(output));
  builder.create<func::ReturnOp>(location, returned);
  function.setFunctionType(
      builder.getFunctionType(types, ValueRange(returned).getTypes()));
  // One attribute array for all arguments: setting them one at a time
  // rebuilds and uniques the whole array per argument.
  DictionaryAttr empty = builder.getDictionaryAttr({});
  DictionaryAttr inPlace = builder.getDictionaryAttr(
      builder.getNamedAttr("exec.read_in_place", builder.getUnitAttr()));
  SmallVector<DictionaryAttr> attributes;
  bool any = false;
  for (unsigned id : argumentIds) {
    bool flagged = id < readInPlace.size() && readInPlace[id];
    attributes.push_back(flagged ? inPlace : empty);
    any |= flagged;
  }
  if (any) function.setAllArgAttrs(attributes);
  return {};
}

void registerExecDialects(MlirContext context) {
  MLIRContext* ctx = unwrap(context);
  DialectRegistry registry;
  registry.insert<ex::ExecDialect,
                  scf::SCFDialect,
                  arith::ArithDialect,
                  func::FuncDialect>();
  ctx->appendDialectRegistry(registry);
  ctx->loadDialect<ex::ExecDialect,
                   scf::SCFDialect,
                   arith::ArithDialect,
                   func::FuncDialect>();
}

}  // namespace fhelium::schedule

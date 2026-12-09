// Runner schedules of exec functions: translation, storage and Graph-segment
// planning, and instantiation of exec fragments.
//
// The tables mirror `fhelium.backend.runner.Schedule`: buffers with storage
// classes and layouts, host registers, Runner builder instructions, inputs,
// outputs, bindings and object references. They hold plain data only, so the
// Python extension converts them without touching MLIR.
#pragma once

#include "mlir-c/IR.h"
#include "mlir-c/Support.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace fhelium::schedule {

// Runner builder methods.
enum class Op : uint8_t {
  CallOp,
  Launch,
  Alloc,
  View,
  Copy,
  Zero,
  Collective,
  Call,
  PythonCall,
  Assign,
  AssignRegister,
  Release,
  IntConstant,
  FloatConstant,
  IntBinary,
  Select,
  BeginFor,
  EndFor,
  BeginIf,
  BeginElse,
  EndIf,
  Group,
  GroupQuery,
  BeginSegment,
  EndSegment,
  Place,
  PlaceOutput,
  Stream,
  Event,
  UseStream,
  Record,
  Wait,
  HostWait,
  Task,
  BeginTask,
  EndTask,
  Join,
  Count
};
MLIR_CAPI_EXPORTED const char* opName(Op op);

// Argument kinds of `Runner.call_op` and `Runner.launch`.
enum ArgumentKind : int64_t {
  Constant = 0,
  Buffer = 1,
  BufferList = 2,
  IntRegister = 3,
  FloatRegister = 4,
  EmptyList = 5
};

// One builder-call argument. `Object` indexes the schedule's objects and
// `Entry` the caller's object table.
struct Item {
  enum Kind : uint8_t {
    None,
    Bool,
    Int,
    Float,
    Str,
    Ints,
    List,
    Torch,
    Object,
    Entry
  };
  Kind kind = None;
  int64_t i = 0;
  double f = 0;
  std::string s, s2;
  std::vector<int64_t> ints;
  std::vector<Item> items;

  static Item integer(int64_t v) {
    Item r;
    r.kind = Int;
    r.i = v;
    return r;
  }
  static Item integers(std::vector<int64_t> v) {
    Item r;
    r.kind = Ints;
    r.ints = std::move(v);
    return r;
  }
  static Item string(std::string v) {
    Item r;
    r.kind = Str;
    r.s = std::move(v);
    return r;
  }
};

struct Instruction {
  Op op;
  std::vector<Item> args;
  // Planning only: an ordering instruction that keeps the buffers `keeps`
  // live, and a collective issued on a communication stream.
  std::vector<int64_t> keeps;
  bool side = false;
  // The program step whose operation the instruction translates (the line of
  // a `step` file location, see `instantiate`), -1 for none.
  int64_t step = -1;
};

struct BufferSpec {
  std::string storage;
  bool hasSizes = false, hasStrides = false;
  std::vector<int64_t> sizes, strides;
  std::string dtype, device;  // empty when unknown
};

struct Schedule;

struct ObjectEntry {
  enum Kind : uint8_t { Kernel, Python, Call };
  Kind kind;
  int64_t entry = -1;  // object-table index of a kernel or Python callable
  std::string callee;  // exec function of a call
  std::vector<int64_t> destinations;
  std::vector<int64_t> kinds;  // Python call operand kinds
  std::vector<std::shared_ptr<Schedule>> bodies;
  std::vector<std::vector<int64_t>> captured;
};

struct Binding {
  enum Kind : uint8_t { Material, Constant, State };
  int64_t buffer;
  Kind kind;
  std::string symbol;  // Material
  int64_t entry = -1;  // Constant Tensor or State resource
  std::string field;   // State
};

// `inputs` entries: (kind, buffer or register or argument index).
enum class Port : uint8_t { Buffer, Int, Float, Value };
// `outputs` entries: a Runner output position, an input index or an
// object-table entry.
enum class Result : uint8_t { Buffer, Input, Entry };

struct Schedule {
  std::vector<BufferSpec> buffers;
  int64_t intRegisters = 0, floatRegisters = 0;
  std::vector<Instruction> instructions;
  std::vector<std::pair<Port, int64_t>> inputs;
  std::vector<int64_t> outputBuffers;
  std::vector<std::pair<Result, int64_t>> outputs;
  std::vector<Binding> bindings;
  std::vector<ObjectEntry> objects;
  std::vector<int64_t> groups;  // object-table entries of process groups
  std::vector<int64_t> readInPlace;
  bool fixedRank = false;
  bool graphs = false;
  // The interface of a separately compiled function, which another Runner
  // executes: inputs and outputs without instructions, capture-safe when
  // `opaqueSafe`.
  bool opaque = false;
  bool opaqueSafe = false;
};

// Alias information of one schema argument or return.
struct AliasInfo {
  bool present = false, write = false;
  std::vector<std::string> sets;
};
struct SchemaInfo {
  std::vector<AliasInfo> arguments, returns;
  // Reads device values on the host or carries `cudagraph_unsafe`.
  bool unsafe = false;
};
using SchemaLookup = std::function<const SchemaInfo&(const std::string&)>;

struct ModuleSchedules;

// Arena bytes per device, arena buffer count, Graph segment count and output
// region bytes of a planned schedule.
// Overlap planning: early-issued transfers as (original, issued-after)
// top-level positions, asynchronous transfers by direction (`h2d`, `d2h`,
// `comm`) and CPU worker tasks.
struct PlanReport {
  std::vector<std::pair<std::string, int64_t>> arenaBytes;
  int64_t arenaBuffers = 0, segments = 0, outputBytes = 0;
  std::vector<std::pair<int64_t, int64_t>> moved;
  std::vector<std::pair<std::string, int64_t>> transfers;
  int64_t tasks = 0;
};

// Exec functions of one module translated to schedules.
struct ModuleSchedules {
  std::map<std::string, std::shared_ptr<Schedule>> functions;
  std::map<std::pair<std::string, std::vector<int64_t>>,
           std::shared_ptr<Schedule>>
      forms;
  SchemaLookup schema;
  std::string error;

  // The schedule of `name` taking the storage of the results at
  // `destinations` as trailing Tensor inputs.
  MLIR_CAPI_EXPORTED std::shared_ptr<Schedule> form(
      const std::string& name, const std::vector<int64_t>& destinations);
};

// Translate the exec functions `names` of `module` and every function they
// call. Each `exec.call` without `destinations` is first rewritten to pass
// caller-allocated storage for the callee results that can take it.
MLIR_CAPI_EXPORTED std::shared_ptr<ModuleSchedules> translateModule(
    MlirOperation module,
    const std::vector<std::string>& names,
    SchemaLookup schema);

// Plan asynchronous transfers and CPU worker tasks, arena storage, output
// regions and, with `graphs`, Graph segments.
MLIR_CAPI_EXPORTED std::shared_ptr<Schedule> planSchedule(
    const Schedule& schedule,
    bool graphs,
    const ModuleSchedules& module,
    PlanReport& report);

// Add the exec function `name` to `module`: clone a fragment function or
// emit an `exec.call` per entry of `calls` (see `_schedule.instantiate`).
// Ids with a nonempty `materials` symbol read that material instead of
// being function arguments. Returns an error message, empty on success.
// Whether every instruction of `schedule` may run in a captured segment.
MLIR_CAPI_EXPORTED bool captureSafe(const Schedule& schedule,
                                    const ModuleSchedules& module);

MLIR_CAPI_EXPORTED std::string instantiate(
    MlirOperation module,
    const std::string& name,
    const std::vector<std::string>& argumentTypes,
    const std::vector<std::string>& fragments,
    const std::vector<std::string>& callees,
    const int64_t* calls,
    size_t count,
    const std::vector<int64_t>& outputs,
    const std::vector<bool>& readInPlace,
    const std::vector<std::string>& materials);

MLIR_CAPI_EXPORTED void registerExecDialects(MlirContext context);

}  // namespace fhelium::schedule

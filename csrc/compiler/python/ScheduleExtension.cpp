// Python extension for exec schedules: dialect registration, fragment
// instantiation, translation of exec functions into Runner schedule tables
// and their storage and Graph-segment planning.

#include "fhelium-compiler/Schedule/Schedule.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace nb = nanobind;
using namespace fhelium::schedule;

namespace {

struct Schedules;

// Converts schedule tables to the Python form of
// `fhelium.backend.runner.Schedule`.
struct Converter {
  nb::list table;         // object table
  nb::object torchValue;  // (kind, value) -> torch dtype/device/...
  nb::object dtypeOf;     // name -> torch.dtype
  nb::object deviceOf;    // name -> torch.device
  std::unordered_map<std::string, nb::object> names, dtypes, devices, torches;
  nb::object none = nb::none();

  nb::object str(const std::string& value) {
    auto found = names.find(value);
    if (found != names.end()) return found->second;
    return names[value] = nb::str(value.c_str(), value.size());
  }

  nb::object cached(std::unordered_map<std::string, nb::object>& cache,
                    nb::object& factory,
                    const std::string& name) {
    if (name.empty()) return none;
    auto found = cache.find(name);
    if (found != cache.end()) return found->second;
    return cache[name] = factory(name);
  }

  // Integer sequences and nested argument lists are tuples: CPython stops
  // tracking tuples of atomic values, so tables that a linked function keeps
  // add no work to garbage collection.
  nb::object ints(const std::vector<int64_t>& values) {
    PyObject* tuple = PyTuple_New(Py_ssize_t(values.size()));
    if (!tuple) throw nb::python_error();
    for (size_t i = 0; i < values.size(); ++i) {
      PyObject* item = PyLong_FromLongLong(values[i]);
      if (!item) {
        Py_DECREF(tuple);
        throw nb::python_error();
      }
      PyTuple_SET_ITEM(tuple, Py_ssize_t(i), item);
    }
    return nb::steal(tuple);
  }

  nb::object value(const Item& v) {
    switch (v.kind) {
      case Item::None:
        return none;
      case Item::Bool:
        return nb::bool_(v.i != 0);
      case Item::Int:
        return nb::int_(v.i);
      case Item::Float:
        return nb::float_(v.f);
      case Item::Str:
        return str(v.s);
      case Item::Ints:
        return ints(v.ints);
      case Item::List: {
        nb::list list;
        for (const Item& item : v.items) list.append(value(item));
        return nb::tuple(list);
      }
      case Item::Torch: {
        std::string key = v.s + '\0' + v.s2;
        auto found = torches.find(key);
        if (found != torches.end()) return found->second;
        return torches[key] = torchValue(v.s, v.s2);
      }
      case Item::Object:
        throw std::runtime_error("Object references have no Python value");
      case Item::Entry:
        return table[v.i];
    }
    return none;
  }

  // (code, int_registers, float_registers, inputs, output_buffers, outputs,
  //  bindings, objects, groups, read_in_place, fixed_rank, graphs) with a
  // `Code` handle of `s`. Objects are ("kernel", entry), ("call", name,
  // destinations) or ("python", entry, kinds); bindings are (buffer,
  // "material", symbol), (buffer, "constant", entry) or (buffer, "state",
  // entry, field).
  nb::tuple schedule(std::shared_ptr<const Schedule> s,
                     std::shared_ptr<Schedules> owner);
};

// Construction of one schedule: the kernels, callees and Python callables it
// references, and its encoding as an artifact entry (see fhelium/artifact.h),
// which `torch.classes.fhelium.ScheduleCode` and loaded artifacts build
// Runners from.
struct Code {
  std::shared_ptr<Schedules> owner;
  std::shared_ptr<const Schedule> schedule;
  // Launch event of each launch instruction, in order.
  std::vector<int64_t> launchEvents;
  size_t launchCount = 0, callCount = 0;
  bool pythonCalls = false;

  Code(std::shared_ptr<Schedules> owner, std::shared_ptr<const Schedule> s)
      : owner(std::move(owner)), schedule(std::move(s)) {
    std::map<std::pair<int64_t, int64_t>, int64_t> launches;
    for (const Instruction& instruction : schedule->instructions) {
      if (instruction.op == Op::Launch) {
        auto key = std::make_pair(instruction.args[0].i, instruction.args[5].i);
        auto [it, inserted] = launches.try_emplace(key, launches.size());
        launchEvents.push_back(it->second);
      } else if (instruction.op == Op::Call) {
        ++callCount;
      } else if (instruction.op == Op::PythonCall) {
        pythonCalls = true;
      }
    }
    launchCount = launches.size();
  }

  nb::tuple references() const;
  nb::object singleCall() const;
  nb::tuple encode(nb::handle kernels,
                   const std::vector<std::string>& callees) const;
};

// Artifact entry encoding of one schedule.
struct Encoder {
  std::unordered_map<std::string, int64_t> ids;
  std::vector<std::string> strings;
  std::vector<int64_t> out;
  // CUDA devices ("cuda:<index>") of buffers, device arguments, launches,
  // segments and streams.
  std::set<std::string> devices;

  void device(const std::string& name) {
    if (name.rfind("cuda:", 0) == 0) devices.insert(name);
  }

  void device(int64_t index) {
    if (index >= 0) devices.insert("cuda:" + std::to_string(index));
  }

  int64_t string(const std::string& text) {
    auto [it, inserted] = ids.try_emplace(text, int64_t(strings.size()));
    if (inserted) strings.push_back(text);
    return it->second;
  }

  static std::string withoutTorch(const std::string& name) {
    return name.rfind("torch.", 0) == 0 ? name.substr(6) : name;
  }

  void integer(int64_t value) {
    out.push_back(1);
    out.push_back(value);
  }

  void integers(const std::vector<int64_t>& values) {
    out.push_back(5);
    out.push_back(int64_t(values.size()));
    for (int64_t value : values) integer(value);
  }

  void value(const Item& v) {
    switch (v.kind) {
      case Item::None:
        out.push_back(0);
        return;
      case Item::Bool:
        out.push_back(3);
        out.push_back(v.i != 0);
        return;
      case Item::Int:
        integer(v.i);
        return;
      case Item::Float: {
        int64_t bits;
        std::memcpy(&bits, &v.f, sizeof bits);
        out.push_back(2);
        out.push_back(bits);
        return;
      }
      case Item::Str:
        out.push_back(4);
        out.push_back(string(v.s));
        return;
      case Item::Ints:
        integers(v.ints);
        return;
      case Item::List:
        out.push_back(5);
        out.push_back(int64_t(v.items.size()));
        for (const Item& item : v.items) value(item);
        return;
      case Item::Torch:
        if (v.s == "dtype") {
          out.push_back(6);
          out.push_back(string("torch." + withoutTorch(v.s2)));
        } else if (v.s == "device") {
          device(v.s2);
          out.push_back(7);
          out.push_back(string(v.s2));
        } else if (v.s == "memory_format") {
          out.push_back(10);
          out.push_back(string(withoutTorch(v.s2)));
        } else if (v.s == "layout") {
          out.push_back(11);
          out.push_back(string(withoutTorch(v.s2)));
        } else {
          throw std::runtime_error("Unsupported Torch builder argument " + v.s);
        }
        return;
      case Item::Object:
      case Item::Entry:
        throw std::runtime_error(
            "Schedule builder arguments name objects only as kernels, "
            "callees and Python callables");
    }
  }

  void optional(bool present, const std::vector<int64_t>& values) {
    if (!present) {
      out.push_back(-1);
      return;
    }
    out.push_back(int64_t(values.size()));
    out.insert(out.end(), values.begin(), values.end());
  }

  nb::bytes take() {
    nb::bytes bytes(reinterpret_cast<const char*>(out.data()),
                    out.size() * sizeof(int64_t));
    out.clear();
    return bytes;
  }
};

// Translated exec functions of one module with their Python conversion.
struct Schedules : std::enable_shared_from_this<Schedules> {
  std::shared_ptr<ModuleSchedules> module;
  std::unordered_map<std::string, SchemaInfo> schemas;
  nb::object schemaInfo;  // schema name -> (arguments, returns, unsafe)
  std::string schemaError;
  Converter converter;

  const SchemaInfo& schema(const std::string& name) {
    auto found = schemas.find(name);
    if (found != schemas.end()) return found->second;
    SchemaInfo& info = schemas[name];
    try {
      nb::tuple described = nb::cast<nb::tuple>(schemaInfo(name));
      auto alias = [](nb::handle item) {
        AliasInfo result;
        if (item.is_none()) return result;
        nb::tuple pair = nb::cast<nb::tuple>(item);
        result.present = true;
        result.write = nb::cast<bool>(pair[0]);
        for (nb::handle set : pair[1])
          result.sets.push_back(nb::cast<std::string>(set));
        return result;
      };
      for (nb::handle item : described[0])
        info.arguments.push_back(alias(item));
      for (nb::handle item : described[1]) info.returns.push_back(alias(item));
      info.unsafe = nb::cast<bool>(described[2]);
    } catch (nb::python_error& error) {
      if (schemaError.empty()) schemaError = error.what();
    }
    return info;
  }

  void check() {
    if (!schemaError.empty()) {
      std::string message;
      message.swap(schemaError);
      throw std::runtime_error(message);
    }
  }
};

nb::tuple Converter::schedule(std::shared_ptr<const Schedule> s,
                              std::shared_ptr<Schedules> owner) {
  static const char* ports[] = {"buffer", "int", "float", "value"};
  nb::list inputs;
  for (auto [kind, item] : s->inputs)
    inputs.append(nb::make_tuple(str(ports[size_t(kind)]), item));
  static const char* results[] = {"buffer", "input", "value"};
  nb::list outputs;
  for (auto [kind, item] : s->outputs)
    outputs.append(nb::make_tuple(str(results[size_t(kind)]),
                                  kind == Result::Entry
                                      ? nb::object(table[item])
                                      : nb::object(nb::int_(item))));
  nb::list bindings;
  for (const Binding& binding : s->bindings) {
    if (binding.kind == Binding::Material)
      bindings.append(
          nb::make_tuple(binding.buffer, "material", binding.symbol));
    else if (binding.kind == Binding::Constant)
      bindings.append(
          nb::make_tuple(binding.buffer, "constant", binding.entry));
    else
      bindings.append(nb::make_tuple(
          binding.buffer, "state", binding.entry, binding.field));
  }
  nb::list objects;
  for (const ObjectEntry& entry : s->objects) {
    if (entry.kind == ObjectEntry::Kernel)
      objects.append(nb::make_tuple("kernel", entry.entry));
    else if (entry.kind == ObjectEntry::Call)
      objects.append(
          nb::make_tuple("call", entry.callee, ints(entry.destinations)));
    else
      objects.append(nb::make_tuple("python", entry.entry, ints(entry.kinds)));
  }
  int64_t intRegisters = s->intRegisters, floatRegisters = s->floatRegisters;
  nb::object outputBuffers = ints(s->outputBuffers), groups = ints(s->groups),
             readInPlace = ints(s->readInPlace);
  bool fixedRank = s->fixedRank, graphs = s->graphs;
  return nb::make_tuple(nb::cast(Code(std::move(owner), std::move(s))),
                        intRegisters,
                        floatRegisters,
                        nb::tuple(inputs),
                        outputBuffers,
                        nb::tuple(outputs),
                        nb::tuple(bindings),
                        nb::tuple(objects),
                        groups,
                        readInPlace,
                        fixedRank,
                        graphs);
}

nb::tuple Code::references() const {
  Converter& converter = owner->converter;
  nb::list events;
  size_t launch = 0;
  int64_t next = 0;
  for (const Instruction& instruction : schedule->instructions) {
    if (instruction.op == Op::Launch) {
      if (launchEvents[launch++] == next) {
        ++next;
        events.append(nb::make_tuple(converter.str("launch"),
                                     instruction.args[0].i,
                                     converter.value(instruction.args[5])));
      }
    } else if (instruction.op == Op::Call) {
      events.append(
          nb::make_tuple(converter.str("call"), instruction.args[0].i));
    } else if (instruction.op == Op::PythonCall) {
      events.append(
          nb::make_tuple(converter.str("python"), instruction.args[0].i));
    }
  }
  return nb::tuple(events);
}

nb::object Code::singleCall() const {
  const auto& instructions = schedule->instructions;
  if (instructions.size() != 1 || instructions[0].op != Op::CallOp)
    return nb::none();
  Converter& converter = owner->converter;
  nb::list items;
  for (const Item& argument : instructions[0].args)
    items.append(converter.value(argument));
  return nb::tuple(items);
}

nb::tuple Code::encode(nb::handle kernels,
                       const std::vector<std::string>& callees) const {
  std::vector<std::pair<int64_t, std::vector<int64_t>>> slots;
  for (nb::handle item : kernels) {
    nb::tuple pair = nb::cast<nb::tuple>(item);
    slots.emplace_back(nb::cast<int64_t>(pair[0]),
                       nb::cast<std::vector<int64_t>>(pair[1]));
  }
  if (slots.size() != launchCount || callees.size() != callCount)
    throw std::invalid_argument(
        "encode takes one kernel per launch reference and one callee per "
        "call");
  Encoder encoder;
  encoder.out.push_back(int64_t(schedule->buffers.size()));
  for (const BufferSpec& spec : schedule->buffers) {
    encoder.out.push_back(encoder.string(spec.storage));
    encoder.optional(spec.hasSizes, spec.sizes);
    encoder.optional(spec.hasStrides, spec.strides);
    encoder.out.push_back(
        spec.dtype.empty()
            ? -1
            : encoder.string("torch." + Encoder::withoutTorch(spec.dtype)));
    encoder.out.push_back(spec.device.empty() ? -1
                                              : encoder.string(spec.device));
    encoder.device(spec.device);
  }
  nb::bytes buffers = encoder.take();
  // A `step` call precedes each run of instructions of one program step.
  int64_t calls = 0, step = -1;
  for (const Instruction& instruction : schedule->instructions) {
    calls += 1 + (instruction.step != step);
    step = instruction.step;
  }
  encoder.out.push_back(calls);
  size_t launch = 0, call = 0;
  nb::list streams;
  step = -1;
  for (const Instruction& instruction : schedule->instructions) {
    const auto& a = instruction.args;
    if (instruction.step != step) {
      step = instruction.step;
      encoder.out.insert(encoder.out.end(), {encoder.string("step"), 1});
      encoder.value(Item::integer(step));
    }
    int64_t method = encoder.string(opName(instruction.op));
    if (instruction.op == Op::Launch) {
      encoder.device(a[1].i);
      const auto& [index, positions] = slots[launchEvents[launch++]];
      encoder.out.insert(encoder.out.end(), {method, 5, 8, index});
      encoder.value(a[1]);
      encoder.value(a[2]);
      std::vector<int64_t> kinds;
      for (int64_t position : positions)
        kinds.push_back(a[3].ints.at(position));
      encoder.integers(kinds);
      encoder.out.push_back(5);
      encoder.out.push_back(int64_t(positions.size()));
      for (int64_t position : positions) encoder.value(a[4].items.at(position));
      continue;
    }
    if (instruction.op == Op::Call) {
      encoder.out.insert(
          encoder.out.end(),
          {method, int64_t(a.size()), 9, encoder.string(callees[call++])});
      for (size_t i = 1; i < a.size(); ++i) encoder.value(a[i]);
      continue;
    }
    if (instruction.op == Op::PythonCall) {
      encoder.out.insert(encoder.out.end(),
                         {method, int64_t(a.size()), 1, a[0].i});
      for (size_t i = 1; i < a.size(); ++i) encoder.value(a[i]);
      continue;
    }
    if (instruction.op == Op::Stream) {
      streams.append(nb::str(a[1].s.c_str()));
      encoder.device(a[0].i);
    }
    if (instruction.op == Op::BeginSegment) encoder.device(a[0].i);
    encoder.out.push_back(method);
    encoder.out.push_back(int64_t(a.size()));
    for (const Item& item : a) encoder.value(item);
  }
  nb::bytes code = encoder.take();
  nb::list strings;
  for (const std::string& text : encoder.strings)
    strings.append(nb::str(text.c_str(), text.size()));
  nb::list devices;
  for (const std::string& name : encoder.devices)
    devices.append(nb::str(name.c_str()));
  return nb::make_tuple(buffers,
                        code,
                        strings,
                        streams.size() ? nb::object(streams) : nb::none(),
                        devices);
}

// Read a contiguous int64 buffer (bytes, array('q'), numpy, ...).
std::vector<int64_t> int64s(nb::handle object) {
  if (PyList_Check(object.ptr()) || PyTuple_Check(object.ptr()))
    return nb::cast<std::vector<int64_t>>(object);
  Py_buffer view;
  if (PyObject_GetBuffer(object.ptr(), &view, PyBUF_C_CONTIGUOUS) != 0)
    throw nb::python_error();
  std::vector<int64_t> values(view.len / sizeof(int64_t));
  std::memcpy(values.data(), view.buf, values.size() * sizeof(int64_t));
  PyBuffer_Release(&view);
  return values;
}

}  // namespace

NB_MODULE(_fhelium_schedule, m) {
  m.def(
      "register_dialects",
      [](MlirContext context) { registerExecDialects(context); },
      nb::arg("context"),
      "Load the exec, scf, arith and func dialects into `context`.");

  m.def(
      "instantiate",
      [](MlirOperation module,
         const std::string& name,
         const std::vector<std::string>& argumentTypes,
         const std::vector<std::string>& fragments,
         nb::handle calls,
         const std::vector<int64_t>& outputs,
         const std::vector<std::string>& callees,
         const std::vector<bool>& readInPlace,
         const std::vector<std::string>& materials) {
        std::vector<int64_t> values = int64s(calls);
        std::string error = instantiate(module,
                                        name,
                                        argumentTypes,
                                        fragments,
                                        callees,
                                        values.data(),
                                        values.size(),
                                        outputs,
                                        readInPlace,
                                        materials);
        if (!error.empty()) throw std::runtime_error(error);
      },
      nb::arg("module"),
      nb::arg("name"),
      nb::arg("argument_types"),
      nb::arg("fragments"),
      nb::arg("calls"),
      nb::arg("outputs"),
      nb::arg("callees"),
      nb::arg("read_in_place"),
      nb::arg("materials"));

  nb::class_<Code>(m, "Code")
      .def("references",
           &Code::references,
           "Launch references (\"launch\", object, signature) at the first "
           "launch of each kernel and signature, and (\"call\", object) and "
           "(\"python\", object) per call, in instruction order.")
      .def("single_call",
           &Code::singleCall,
           "(schema, kinds, values, results) of a schedule that is one "
           "operator call, otherwise None.")
      .def_prop_ro("python_calls",
                   [](const Code& self) { return self.pythonCalls; })
      .def("encode",
           &Code::encode,
           nb::arg("kernels"),
           nb::arg("callees"),
           "(buffers, code, strings, streams, devices) of the artifact entry "
           "encoding: int64 streams as bytes, the string table, the stream "
           "roles or None and the CUDA devices (\"cuda:<index>\") the entry "
           "uses. `kernels` gives (kernel index, runtime positions) "
           "per launch reference and `callees` the callee entry name per "
           "call.");

  nb::class_<Schedules>(m, "Schedules")
      .def(
          "schedule",
          [](Schedules& self,
             const std::string& name,
             const std::vector<int64_t>& destinations) {
            auto schedule = self.module->form(name, destinations);
            self.check();
            return self.converter.schedule(schedule, self.shared_from_this());
          },
          nb::arg("name"),
          nb::arg("destinations") = std::vector<int64_t>(),
          "Schedule table of the exec function `name`, in the destination "
          "form for result positions `destinations`.")
      .def(
          "capture_safe",
          [](Schedules& self, const std::string& name) {
            bool safe = captureSafe(*self.module->form(name, {}), *self.module);
            self.check();
            return safe;
          },
          nb::arg("name"),
          "Whether every instruction of the exec function `name` may run in "
          "a captured Graph segment.")
      .def(
          "plan",
          [](Schedules& self,
             const std::string& name,
             const std::vector<int64_t>& destinations,
             bool graphs) -> nb::object {
            auto schedule = self.module->form(name, destinations);
            PlanReport report;
            auto planned =
                planSchedule(*schedule, graphs, *self.module, report);
            self.check();
            nb::list bytes, moved, transfers;
            for (auto& [device, size] : report.arenaBytes)
              bytes.append(nb::make_tuple(device, size));
            for (auto [k, j] : report.moved) moved.append(nb::make_tuple(k, j));
            for (auto& [direction, count] : report.transfers)
              transfers.append(nb::make_tuple(direction, count));
            return nb::make_tuple(
                self.converter.schedule(planned, self.shared_from_this()),
                nb::make_tuple(nb::tuple(bytes),
                               report.arenaBuffers,
                               report.segments,
                               report.outputBytes),
                nb::make_tuple(
                    nb::tuple(moved), nb::tuple(transfers), report.tasks));
          },
          nb::arg("name"),
          nb::arg("destinations"),
          nb::arg("graphs"),
          "(planned table, (arena_bytes, arena_buffers, segments, "
          "output_bytes), (moved, transfers, tasks)).");

  m.def(
      "translate",
      [](MlirOperation module,
         const std::vector<std::string>& names,
         nb::object schemaInfo,
         nb::list table,
         nb::object torchValue,
         nb::object dtypeOf,
         nb::object deviceOf) {
        auto result = std::make_shared<Schedules>();
        result->schemaInfo = schemaInfo;
        result->converter.table = table;
        result->converter.torchValue = torchValue;
        result->converter.dtypeOf = dtypeOf;
        result->converter.deviceOf = deviceOf;
        Schedules* raw = result.get();
        result->module = translateModule(
            module, names, [raw](const std::string& name) -> const SchemaInfo& {
              return raw->schema(name);
            });
        if (!result->module->error.empty())
          throw std::runtime_error(result->module->error);
        return result;
      },
      nb::arg("module"),
      nb::arg("names"),
      nb::arg("schema_info"),
      nb::arg("table"),
      nb::arg("torch_value"),
      nb::arg("dtype"),
      nb::arg("device"),
      "Translate the exec functions `names` and their callees.");
}

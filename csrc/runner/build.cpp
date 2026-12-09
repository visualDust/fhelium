#include "build.h"

#include <c10/util/Exception.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <map>

namespace fhelium::exec {

c10::ScalarType dtype_named(const std::string& name) {
  static const std::map<std::string, c10::ScalarType> types = {
      {"torch.bool", c10::ScalarType::Bool},
      {"torch.uint8", c10::ScalarType::Byte},
      {"torch.int8", c10::ScalarType::Char},
      {"torch.int16", c10::ScalarType::Short},
      {"torch.uint16", c10::ScalarType::UInt16},
      {"torch.int32", c10::ScalarType::Int},
      {"torch.uint32", c10::ScalarType::UInt32},
      {"torch.int64", c10::ScalarType::Long},
      {"torch.uint64", c10::ScalarType::UInt64},
      {"torch.float16", c10::ScalarType::Half},
      {"torch.bfloat16", c10::ScalarType::BFloat16},
      {"torch.float32", c10::ScalarType::Float},
      {"torch.float64", c10::ScalarType::Double},
      {"torch.complex64", c10::ScalarType::ComplexFloat},
      {"torch.complex128", c10::ScalarType::ComplexDouble},
  };
  const auto found = types.find(name);
  TORCH_CHECK_VALUE(found != types.end(), "Unsupported schedule dtype ", name);
  return found->second;
}

namespace {

c10::MemoryFormat memory_format(const std::string& name) {
  if (name == "contiguous_format") return c10::MemoryFormat::Contiguous;
  if (name == "preserve_format") return c10::MemoryFormat::Preserve;
  if (name == "channels_last") return c10::MemoryFormat::ChannelsLast;
  TORCH_CHECK_VALUE(
      name == "channels_last_3d", "Unsupported schedule memory format ", name);
  return c10::MemoryFormat::ChannelsLast3d;
}

c10::Layout layout(const std::string& name) {
  if (name == "strided") return c10::kStrided;
  if (name == "sparse_coo") return c10::kSparse;
  TORCH_CHECK_VALUE(name == "_mkldnn", "Unsupported schedule layout ", name);
  return c10::kMkldnn;
}

// The device of a buffer or argument, placed by `devices`.
c10::Device placed(
    const std::string& name,
    const std::map<c10::DeviceIndex, c10::DeviceIndex>& devices) {
  c10::Device parsed(name);
  if (!parsed.is_cuda() || !parsed.has_index()) return parsed;
  const auto found = devices.find(parsed.index());
  return found == devices.end()
             ? parsed
             : c10::Device(c10::DeviceType::CUDA, found->second);
}

class Reader {
 public:
  Reader(const at::Tensor& stream,
         const std::vector<std::string>& strings,
         const ScheduleCode& code)
      : data_(stream.const_data_ptr<int64_t>()),
        end_(data_ + stream.numel()),
        strings_(strings),
        code_(code) {}

  int64_t next() {
    TORCH_CHECK_VALUE(data_ < end_, "Schedule ", code_.name, " is truncated");
    return *data_++;
  }

  const std::string& string() { return string(next()); }

  const std::string& string(int64_t index) {
    TORCH_CHECK_VALUE(
        index >= 0 && index < static_cast<int64_t>(strings_.size()),
        "Schedule ",
        code_.name,
        " refers to string ",
        index);
    return strings_[index];
  }

  std::optional<std::vector<int64_t>> optional_integers() {
    const auto count = next();
    if (count < 0) return std::nullopt;
    std::vector<int64_t> values(count);
    for (auto& value : values) value = next();
    return values;
  }

  c10::IValue value() {
    switch (next()) {
      case 0:
        return c10::IValue();
      case 1:
        return next();
      case 2: {
        const auto bits = next();
        double value;
        std::memcpy(&value, &bits, sizeof value);
        return value;
      }
      case 3:
        return next() != 0;
      case 4:
        return string();
      case 5:
        return list();
      case 6:
        return dtype_named(string());
      case 7:
        return placed(string(), code_.devices);
      case 8:
        return c10::IValue(next());
      case 9:
        return string();
      case 10:
        return memory_format(string());
      case 11:
        return layout(string());
      default:
        TORCH_CHECK_VALUE(false, "Schedule ", code_.name, " has a bad tag");
    }
  }

  bool done() const { return data_ == end_; }

 private:
  // A list of ints, floats, bools or strings becomes a typed list; any other
  // list, such as operator or launch arguments of mixed kinds, a generic one.
  c10::IValue list() {
    const auto count = next();
    std::vector<c10::IValue> items;
    items.reserve(count);
    for (int64_t i = 0; i < count; ++i) items.push_back(value());
    const auto all = [&](auto predicate) {
      return std::all_of(items.begin(), items.end(), predicate);
    };
    if (all([](const c10::IValue& item) { return item.isInt(); })) {
      c10::List<int64_t> result;
      result.reserve(items.size());
      for (const auto& item : items) result.push_back(item.toInt());
      return result;
    }
    if (all([](const c10::IValue& item) { return item.isDouble(); })) {
      c10::List<double> result;
      for (const auto& item : items) result.push_back(item.toDouble());
      return result;
    }
    if (all([](const c10::IValue& item) { return item.isBool(); })) {
      c10::List<bool> result;
      for (const auto& item : items) result.push_back(item.toBool());
      return result;
    }
    if (all([](const c10::IValue& item) { return item.isString(); })) {
      c10::List<std::string> result;
      for (const auto& item : items) result.push_back(item.toStringRef());
      return result;
    }
    c10::impl::GenericList result(c10::AnyType::get());
    for (auto& item : items) result.push_back(std::move(item));
    return result;
  }

  const int64_t* data_;
  const int64_t* end_;
  const std::vector<std::string>& strings_;
  const ScheduleCode& code_;
};

std::vector<int64_t> integers(const c10::IValue& value) {
  return value.toIntVector();
}

}  // namespace

void decode_schedule(ScheduleCode& code,
                     const at::Tensor& buffers,
                     const at::Tensor& stream,
                     const std::vector<std::string>& strings) {
  Reader specs(buffers, strings, code);
  const auto count = specs.next();
  code.buffers.reserve(count);
  for (int64_t i = 0; i < count; ++i) {
    BufferSpec spec;
    spec.storage = specs.string();
    spec.sizes = specs.optional_integers();
    spec.strides = specs.optional_integers();
    if (const auto dtype = specs.next(); dtype >= 0)
      spec.dtype = dtype_named(specs.string(dtype));
    if (const auto index = specs.next(); index >= 0)
      spec.device = placed(specs.string(index), code.devices);
    code.buffers.push_back(std::move(spec));
  }
  Reader reader(stream, strings, code);
  const auto calls = reader.next();
  code.calls.reserve(calls);
  for (int64_t i = 0; i < calls; ++i) {
    BuilderCall call;
    call.method = reader.string();
    const auto arguments = reader.next();
    call.arguments.reserve(arguments);
    for (int64_t a = 0; a < arguments; ++a)
      call.arguments.push_back(reader.value());
    code.calls.push_back(std::move(call));
  }
  TORCH_CHECK_VALUE(reader.done() && specs.done(),
                    "Schedule ",
                    code.name,
                    " has trailing code");
}

c10::intrusive_ptr<Runner> build_runner(const ScheduleCode& code,
                                        const BuildOptions& options) {
  auto runner = c10::make_intrusive<Runner>();
  if (options.graphs != "off") {
    runner->graphs(options.graphs);
    if (options.profile) runner->profile_segments(true);
  }
  if (options.arena.has_value()) runner->share_arena(*options.arena);
  for (const auto& spec : code.buffers)
    runner->buffer(
        spec.storage, spec.sizes, spec.strides, spec.dtype, spec.device);
  for (int64_t i = 0; i < code.int_registers; ++i) runner->int_register();
  for (int64_t i = 0; i < code.float_registers; ++i) runner->float_register();
  // Launch, segment and stream devices of the placed schedule.
  const auto device = [&](int64_t index) {
    const auto found = code.devices.find(static_cast<c10::DeviceIndex>(index));
    return index < 0 || found == code.devices.end()
               ? index
               : static_cast<int64_t>(found->second);
  };
  std::map<int64_t, int64_t> kernel_ids;
  size_t group_count = 0;
  // First instruction of each schedule instruction, and the planned
  // instruction ranges of placed buffers in schedule positions.
  std::vector<int64_t> starts;
  std::vector<std::array<int64_t, 3>> planned;
  for (const auto& call : code.calls) {
    const auto& a = call.arguments;
    const auto& m = call.method;
    if (m != "step") starts.push_back(runner->instructions());
    if (m == "call_op") {
      runner->call_op(a.at(0).toStringRef(),
                      integers(a.at(1)),
                      a.at(2).toListRef().vec(),
                      integers(a.at(3)));
    } else if (m == "launch") {
      const auto kernel = a.at(0).toInt();
      auto id = kernel_ids.find(kernel);
      if (id == kernel_ids.end())
        id = kernel_ids.emplace(kernel, runner->kernel(options.kernel(kernel)))
                 .first;
      runner->launch(id->second,
                     device(a.at(1).toInt()),
                     integers(a.at(2)),
                     integers(a.at(3)),
                     a.at(4).toListRef().vec());
    } else if (m == "call") {
      runner->call(options.callee(a.at(0).toStringRef()),
                   integers(a.at(1)),
                   integers(a.at(2)),
                   integers(a.at(3)),
                   integers(a.at(4)));
    } else if (m == "python_call") {
      runner->python_call(a.at(0).toInt(),
                          integers(a.at(1)),
                          integers(a.at(2)),
                          integers(a.at(3)),
                          integers(a.at(4)));
    } else if (m == "view") {
      runner->view(a.at(0).toInt(),
                   a.at(1).toInt(),
                   integers(a.at(2)),
                   integers(a.at(3)),
                   a.at(4).toInt());
    } else if (m == "place") {
      runner->place(a.at(0).toInt(), a.at(1).toInt());
      if (a.size() == 4)
        planned.push_back({a.at(0).toInt(), a.at(2).toInt(), a.at(3).toInt()});
    } else if (m == "place_output") {
      runner->place_output(a.at(0).toInt(), a.at(1).toInt());
    } else if (m == "alloc") {
      runner->alloc(a.at(0).toInt());
    } else if (m == "step") {
      runner->step(a.at(0).toInt());
    } else if (m == "copy") {
      runner->copy(
          a.at(0).toInt(), a.at(1).toInt(), a.size() > 2 && a.at(2).toBool());
    } else if (m == "group") {
      TORCH_CHECK_VALUE(group_count < options.groups.size(),
                        "Schedule ",
                        code.name,
                        " declares more process groups than are bound");
      const auto& group = options.groups[group_count++];
      const auto id = runner->group(group.size);
      if (group.value)
        runner->bind_group(id, group.value);
      else
        runner->bind_group(id, group.name);
    } else if (m == "group_query") {
      runner->group_query(
          a.at(0).toStringRef(), a.at(1).toInt(), a.at(2).toInt());
    } else if (m == "collective") {
      runner->collective(a.at(0).toStringRef(),
                         a.at(1).toInt(),
                         integers(a.at(2)),
                         integers(a.at(3)),
                         integers(a.at(4)));
    } else if (m == "stream") {
      runner->stream(device(a.at(0).toInt()), a.at(1).toStringRef());
    } else if (m == "event") {
      runner->event();
    } else if (m == "use_stream") {
      runner->use_stream(a.at(0).toInt());
    } else if (m == "record") {
      runner->record(a.at(0).toInt(), a.at(1).toInt());
    } else if (m == "wait") {
      runner->wait(a.at(0).toInt(), a.at(1).toInt());
    } else if (m == "host_wait") {
      runner->host_wait(a.at(0).toInt());
    } else if (m == "record_stream") {
      runner->record_stream(a.at(0).toInt(), a.at(1).toInt());
    } else if (m == "task") {
      runner->task();
    } else if (m == "begin_task") {
      runner->begin_task(a.at(0).toInt(), integers(a.at(1)));
    } else if (m == "end_task") {
      runner->end_task();
    } else if (m == "join") {
      runner->join(a.at(0).toInt());
    } else if (m == "zero") {
      runner->zero(a.at(0).toInt());
    } else if (m == "assign") {
      runner->assign(a.at(0).toInt(), a.at(1).toInt());
    } else if (m == "release") {
      runner->release(a.at(0).toInt());
    } else if (m == "int_constant") {
      runner->int_constant(a.at(0).toInt(), a.at(1).toInt());
    } else if (m == "float_constant") {
      runner->float_constant(a.at(0).toInt(), a.at(1).toDouble());
    } else if (m == "int_binary") {
      runner->int_binary(a.at(0).toStringRef(),
                         a.at(1).toInt(),
                         a.at(2).toInt(),
                         a.at(3).toInt());
    } else if (m == "select") {
      runner->select(
          a.at(0).toInt(), a.at(1).toInt(), a.at(2).toInt(), a.at(3).toInt());
    } else if (m == "assign_register") {
      runner->assign_register(a.at(0).toInt(), a.at(1).toInt());
    } else if (m == "begin_for") {
      runner->begin_for(
          a.at(0).toInt(), a.at(1).toInt(), a.at(2).toInt(), a.at(3).toInt());
    } else if (m == "end_for") {
      runner->end_for();
    } else if (m == "begin_if") {
      runner->begin_if(a.at(0).toInt());
    } else if (m == "begin_else") {
      runner->begin_else();
    } else if (m == "end_if") {
      runner->end_if();
    } else if (m == "begin_segment") {
      runner->begin_segment(device(a.at(0).toInt()));
    } else if (m == "end_segment") {
      runner->end_segment();
    } else {
      TORCH_CHECK_VALUE(
          false, "Schedule ", code.name, " calls unknown builder method ", m);
    }
  }
  starts.push_back(runner->instructions());
  for (const auto& [buffer, first, last] : planned)
    runner->plan_lifetime(buffer,
                          starts.at(first),
                          std::max(starts.at(first), starts.at(last + 1) - 1));
  runner->inputs(code.input_buffers, code.input_ints, code.input_floats);
  if (!code.read_in_place.empty()) runner->read_in_place(code.read_in_place);
  runner->outputs(code.output_buffers);
  for (const auto& [buffer, value] : options.bindings)
    runner->bind(buffer, value);
  runner->finalize();
  return runner;
}

}  // namespace fhelium::exec

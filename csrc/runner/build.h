#pragma once

// Runner construction from the schedule encoding of artifact entries (see
// fhelium/artifact.h): `buffers` and `code` int64 streams with a string table.
// In-process schedules and loaded artifacts decode and build Runners with the
// same functions; they differ in where kernels, callees, process groups and
// bound Tensors come from.

#include <ATen/core/Tensor.h>
#include <ATen/core/ivalue.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>

#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fhelium/runner.h"

namespace fhelium::exec {

struct BufferSpec {
  std::string storage;
  std::optional<std::vector<int64_t>> sizes;
  std::optional<std::vector<int64_t>> strides;
  std::optional<c10::ScalarType> dtype;
  std::optional<c10::Device> device;
};

// One Runner builder call with its decoded arguments.
struct BuilderCall {
  std::string method;
  std::vector<c10::IValue> arguments;
};

// The decoded construction of one schedule.
struct ScheduleCode {
  std::string name;  // for error messages
  // CUDA device index each listed CUDA device of the schedule is placed on:
  // buffers, device arguments, launches, segments and streams on a listed
  // device refer to the device it maps to, and other devices keep their index.
  std::map<c10::DeviceIndex, c10::DeviceIndex> devices;
  std::vector<BufferSpec> buffers;
  std::vector<BuilderCall> calls;
  int64_t int_registers = 0;
  int64_t float_registers = 0;
  std::vector<int64_t> input_buffers;
  std::vector<int64_t> input_ints;
  std::vector<int64_t> input_floats;
  std::vector<int64_t> read_in_place;
  std::vector<int64_t> output_buffers;
};

// The dtype of a Torch dtype name such as "torch.int32".
c10::ScalarType dtype_named(const std::string& name);

// Decodes the `buffers` and `code` streams into `code.buffers` and
// `code.calls`.
void decode_schedule(ScheduleCode& code,
                     const at::Tensor& buffers,
                     const at::Tensor& stream,
                     const std::vector<std::string>& strings);

// A process group of a schedule, by group declaration order: the group size
// (-1 accepts any size) and the c10d group, given by its registered name or
// as a value.
struct GroupBinding {
  int64_t size = -1;
  std::string name;
  c10::intrusive_ptr<c10d::ProcessGroup> value;
};

struct BuildOptions {
  // Kernel record of a launch's kernel index.
  std::function<const KernelRecord&(int64_t)> kernel;
  // Finalized Runner of a callee name.
  std::function<c10::intrusive_ptr<Runner>(const std::string&)> callee;
  std::vector<GroupBinding> groups;
  // Material, constant and state Tensors by buffer.
  std::vector<std::pair<int64_t, at::Tensor>> bindings;
  std::optional<c10::intrusive_ptr<Arena>> arena;
  // Graph segment mode: off, on or auto.
  std::string graphs = "off";
  bool profile = false;
};

// Builds and finalizes the Runner of `code`.
c10::intrusive_ptr<Runner> build_runner(const ScheduleCode& code,
                                        const BuildOptions& options);

}  // namespace fhelium::exec

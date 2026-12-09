// Registers the exec schedule Runner as torch.classes.fhelium.Runner, built
// from torch.classes.fhelium.ScheduleCode with torch.classes.fhelium.Kernel
// records, its suspended runs as torch.classes.fhelium.Execution, shared
// arenas as torch.classes.fhelium.Arena and loaded artifacts as
// torch.classes.fhelium.Artifact, and the container codec as the operators
// fhelium_io::save_container, load_container, read_container_header,
// encode_container, decode_container and native_identity.

#include <torch/custom_class.h>
#include <torch/library.h>

#include <cstring>

#include "../runner/build.h"
#include "fhelium/artifact.h"
#include "fhelium/container.h"
#include "fhelium/runner.h"

namespace {

using fhelium::exec::Arena;
using fhelium::exec::build_runner;
using fhelium::exec::BuildOptions;
using fhelium::exec::decode_schedule;
using fhelium::exec::Execution;
using fhelium::exec::KernelRecord;
using fhelium::exec::Runner;
using fhelium::exec::ScheduleCode;

void save_container(const std::string& path,
                    const c10::Dict<std::string, at::Tensor>& tensors,
                    const c10::Dict<std::string, std::string>& metadata,
                    bool overwrite) {
  std::vector<std::pair<std::string, at::Tensor>> items;
  for (const auto& item : tensors) items.emplace_back(item.key(), item.value());
  std::map<std::string, std::string> map;
  for (const auto& item : metadata) map.emplace(item.key(), item.value());
  fhelium::io::save_container(path, items, map, overwrite);
}

std::tuple<c10::Dict<std::string, at::Tensor>,
           c10::Dict<std::string, std::string>>
load_container(const std::string& path, const c10::Device& device) {
  auto container = fhelium::io::load_container(path, device);
  c10::Dict<std::string, at::Tensor> tensors;
  for (auto& [name, tensor] : container.tensors) tensors.insert(name, tensor);
  c10::Dict<std::string, std::string> metadata;
  for (auto& [key, value] : container.metadata) metadata.insert(key, value);
  return {std::move(tensors), std::move(metadata)};
}

at::Tensor encode_container(
    const c10::Dict<std::string, at::Tensor>& tensors,
    const c10::Dict<std::string, std::string>& metadata) {
  std::vector<std::pair<std::string, at::Tensor>> items;
  for (const auto& item : tensors) items.emplace_back(item.key(), item.value());
  std::map<std::string, std::string> map;
  for (const auto& item : metadata) map.emplace(item.key(), item.value());
  return fhelium::io::encode_container(items, map);
}

std::tuple<c10::Dict<std::string, at::Tensor>,
           c10::Dict<std::string, std::string>>
decode_container(const at::Tensor& bytes, const c10::Device& device) {
  auto container = fhelium::io::decode_container(bytes, device);
  c10::Dict<std::string, at::Tensor> tensors;
  for (auto& [name, tensor] : container.tensors) tensors.insert(name, tensor);
  c10::Dict<std::string, std::string> metadata;
  for (auto& [key, value] : container.metadata) metadata.insert(key, value);
  return {std::move(tensors), std::move(metadata)};
}

std::tuple<c10::Dict<std::string, std::string>, std::string>
read_container_header(const std::string& path) {
  auto [map, tensors] = fhelium::io::read_container_header(path);
  c10::Dict<std::string, std::string> metadata;
  for (auto& [key, value] : map) metadata.insert(key, value);
  return {std::move(metadata), std::move(tensors)};
}

// A kernel record from its image bytes in a CPU uint8 Tensor and its launch
// facts, registered as torch.classes.fhelium.Kernel.
struct Kernel : torch::CustomClassHolder {
  KernelRecord record;
};

c10::intrusive_ptr<Kernel> make_kernel(std::string name,
                                       const at::Tensor& image,
                                       std::string image_kind,
                                       int64_t num_warps,
                                       int64_t warp_size,
                                       int64_t num_ctas,
                                       int64_t shared,
                                       std::vector<std::string> parameter_types,
                                       std::vector<int64_t> scratch,
                                       std::string triton_version) {
  TORCH_CHECK_VALUE(image.device().is_cpu() &&
                        image.scalar_type() == at::kByte && image.dim() == 1,
                    "A kernel image is a one-dimensional CPU uint8 Tensor");
  TORCH_CHECK_VALUE(scratch.size() == 4,
                    "scratch lists the global and profile scratch size and "
                    "alignment");
  const auto bytes = image.contiguous();
  auto kernel = c10::make_intrusive<Kernel>();
  auto& record = kernel->record;
  record.name = std::move(name);
  record.image.resize(static_cast<size_t>(bytes.numel()));
  std::memcpy(record.image.data(), bytes.data_ptr(), record.image.size());
  record.image_kind = std::move(image_kind);
  record.num_warps = num_warps;
  record.warp_size = warp_size;
  record.num_ctas = num_ctas;
  record.shared = shared;
  record.parameter_types = std::move(parameter_types);
  record.global_scratch_size = scratch[0];
  record.global_scratch_align = scratch[1];
  record.profile_scratch_size = scratch[2];
  record.profile_scratch_align = scratch[3];
  record.triton_version = std::move(triton_version);
  return kernel;
}

// The construction of one in-process schedule in the artifact entry encoding,
// registered as torch.classes.fhelium.ScheduleCode.
struct Code : torch::CustomClassHolder {
  ScheduleCode code;
};

c10::intrusive_ptr<Code> make_code(const at::Tensor& buffers,
                                   const at::Tensor& stream,
                                   std::vector<std::string> strings,
                                   int64_t int_registers,
                                   int64_t float_registers,
                                   std::vector<int64_t> input_buffers,
                                   std::vector<int64_t> input_ints,
                                   std::vector<int64_t> input_floats,
                                   std::vector<int64_t> read_in_place,
                                   std::vector<int64_t> output_buffers) {
  auto result = c10::make_intrusive<Code>();
  auto& code = result->code;
  code.name = "<schedule>";
  decode_schedule(code, buffers, stream, strings);
  code.int_registers = int_registers;
  code.float_registers = float_registers;
  code.input_buffers = std::move(input_buffers);
  code.input_ints = std::move(input_ints);
  code.input_floats = std::move(input_floats);
  code.read_in_place = std::move(read_in_place);
  code.output_buffers = std::move(output_buffers);
  return result;
}

// Builds the Runner of `self`: launches name `kernels` by position and calls
// name `callees` by the decimal position as callee string; `bound_buffers`
// are bound to `bound_values` and the process groups, in declaration order,
// to the c10d groups registered as `groups`.
c10::intrusive_ptr<Runner> build_code(
    const c10::intrusive_ptr<Code>& self,
    std::vector<c10::intrusive_ptr<Kernel>> kernels,
    std::vector<c10::intrusive_ptr<Runner>> callees,
    std::vector<int64_t> bound_buffers,
    std::vector<at::Tensor> bound_values,
    std::vector<std::string> groups,
    std::optional<c10::intrusive_ptr<Arena>> arena,
    std::string graphs,
    bool profile) {
  TORCH_CHECK_VALUE(bound_buffers.size() == bound_values.size(),
                    "bound_buffers and bound_values differ in length");
  BuildOptions options;
  options.kernel = [&kernels](int64_t index) -> const KernelRecord& {
    return kernels.at(index)->record;
  };
  options.callee = [&callees](const std::string& name) {
    return callees.at(std::stoull(name));
  };
  for (auto& name : groups) options.groups.push_back({-1, std::move(name), {}});
  for (size_t i = 0; i < bound_buffers.size(); ++i)
    options.bindings.emplace_back(bound_buffers[i], bound_values[i]);
  options.arena = std::move(arena);
  options.graphs = std::move(graphs);
  options.profile = profile;
  return build_runner(self->code, options);
}

TORCH_LIBRARY(fhelium, m) {
  // Runner methods take an Arena and return an Execution, so both register
  // first.
  m.class_<Arena>("Arena")
      .def(torch::init<int64_t>())
      .def("reserve", &Arena::reserve)
      .def("bytes", &Arena::bytes)
      .def("device", &Arena::device)
      .def("graph_pool_bytes", &Arena::graph_pool_bytes);
  m.class_<Execution>("Execution")
      .def("pending", &Execution::pending)
      .def("arguments", &Execution::arguments)
      .def("integer_arguments", &Execution::integer_arguments)
      .def("float_arguments", &Execution::float_arguments)
      .def("resume", &Execution::resume)
      .def("outputs", &Execution::outputs);
  m.class_<Runner>("Runner")
      .def("arena_bytes", &Runner::arena_bytes)
      .def("output_bytes", &Runner::output_bytes)
      .def("graph_stats", &Runner::graph_stats)
      .def("segment_stats", &Runner::segment_stats)
      .def("lifetimes", &Runner::lifetimes)
      .def("collectives", &Runner::collectives)
      .def("lane_stats", &Runner::lane_stats)
      .def("release_groups", &Runner::release_groups)
      .def("detach_outputs", &Runner::detach_outputs)
      .def("fix_inputs", &Runner::fix_inputs)
      .def("run", &Runner::run)
      .def("start", &Runner::start)
      .def("has_python_calls", &Runner::has_python_calls)
      .def("describe", &Runner::describe);
  m.class_<Kernel>("Kernel").def(torch::init(&make_kernel));
  m.class_<Code>("ScheduleCode")
      .def(torch::init(&make_code))
      .def("build", &build_code);
  m.class_<fhelium::Artifact>("Artifact")
      // A device places the execution device; otherwise `devices` maps
      // artifact CUDA devices to CUDA devices (see fhelium/artifact.h).
      .def(torch::init([](const std::string& path,
                          std::optional<c10::Device> device,
                          c10::Dict<std::string, std::string> devices) {
        if (device)
          return c10::make_intrusive<fhelium::Artifact>(path, *device);
        fhelium::DeviceMap map;
        for (const auto& item : devices)
          map.emplace_back(c10::Device(item.key()), c10::Device(item.value()));
        return c10::make_intrusive<fhelium::Artifact>(path, map);
      }))
      .def("manifest", &fhelium::Artifact::manifest)
      .def("devices",
           [](const c10::intrusive_ptr<fhelium::Artifact>& self) {
             c10::Dict<std::string, std::string> result;
             for (const auto& [source, target] : self->devices())
               result.insert(source.str(), target.str());
             return result;
           })
      .def("entries", &fhelium::Artifact::entries)
      .def("bind", &fhelium::Artifact::bind)
      .def("bind_key",
           [](const c10::intrusive_ptr<fhelium::Artifact>& self,
              std::string type,
              std::string metadata,
              c10::Dict<std::string, at::Tensor> tensors) {
             fhelium::io::Value key{std::move(type), std::move(metadata), {}};
             for (const auto& item : tensors)
               key.tensors.emplace(item.key(), item.value());
             return self->bind_key(key);
           })
      .def("material", &fhelium::Artifact::material)
      .def("seed_rounding", &fhelium::Artifact::seed_rounding)
      .def("release_groups", &fhelium::Artifact::release_groups)
      .def("bind_group",
           [](const c10::intrusive_ptr<fhelium::Artifact>& self,
              const std::string& symbol,
              const std::string& name) { self->bind_group(symbol, name); })
      .def("bind_callee", &fhelium::Artifact::bind_callee)
      .def("unbound", &fhelium::Artifact::unbound)
      .def("prepare", &fhelium::Artifact::prepare)
      .def("refresh", &fhelium::Artifact::refresh)
      .def("runner", &fhelium::Artifact::runner);
}

TORCH_LIBRARY(fhelium_io, m) {
  m.def(
      "save_container(str path, Dict(str, Tensor) tensors, Dict(str, str) "
      "metadata, bool overwrite=False) -> ()",
      &save_container);
  m.def(
      "load_container(str path, Device device) -> (Dict(str, Tensor), "
      "Dict(str, str))",
      &load_container);
  m.def("read_container_header(str path) -> (Dict(str, str), str)",
        &read_container_header);
  m.def(
      "encode_container(Dict(str, Tensor) tensors, Dict(str, str) metadata) "
      "-> Tensor",
      &encode_container);
  m.def(
      "decode_container(Tensor data, Device device) -> (Dict(str, Tensor), "
      "Dict(str, str))",
      &decode_container);
  m.def("native_identity() -> str", &fhelium::io::native_identity);
}

}  // namespace

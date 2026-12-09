#include "fhelium/artifact.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_map>
#include <utility>

#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>

#include "../runner/build.h"
#include "../runner/kernel_loader.h"
#include "container_detail.h"
#include "fhelium/container.h"

namespace fhelium {
namespace {

using exec::Arena;
using exec::KernelRecord;
using exec::Runner;
using nlohmann::json;

// Built tables of the artifacts in the process, by the key of the builder
// calls that produce them (see `Artifact::State::table_keys`), so artifacts
// that declare the same table bind one copy. Entries hold storage weakly: a
// table is freed once no artifact or other owner holds it.
class TableCache {
 public:
  at::Tensor find(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = tables_.find(key);
    if (found == tables_.end()) return {};
    auto storage = found->second.storage.lock();
    if (!storage) {
      tables_.erase(found);
      return {};
    }
    const auto& table = found->second;
    return at::empty({0}, table.options)
        .set_(c10::Storage(std::move(storage)),
              table.offset,
              table.sizes,
              table.strides);
  }

  void insert(const std::string& key, const at::Tensor& value) {
    if (!value.defined() || !value.has_storage()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (tables_.size() >= 2 * live_) {
      for (auto it = tables_.begin(); it != tables_.end();)
        it = it->second.storage.expired() ? tables_.erase(it) : std::next(it);
      live_ = std::max<size_t>(tables_.size(), 64);
    }
    tables_.insert_or_assign(key,
                             Table{value.storage().getWeakStorageImpl(),
                                   value.storage_offset(),
                                   value.sizes().vec(),
                                   value.strides().vec(),
                                   value.options()});
  }

 private:
  struct Table {
    c10::weak_intrusive_ptr<c10::StorageImpl> storage;
    int64_t offset;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    c10::TensorOptions options;
  };
  std::mutex mutex_;
  std::unordered_map<std::string, Table> tables_;
  size_t live_ = 64;
};

TableCache& table_cache() {
  static TableCache cache;
  return cache;
}

// Text of a constant builder argument for a table key. Doubles are written
// by their bits so distinct values never share a key.
void describe(std::ostringstream& out, const c10::IValue& value) {
  if (value.isNone()) {
    out << "None";
  } else if (value.isBool()) {
    out << (value.toBool() ? "True" : "False");
  } else if (value.isInt()) {
    out << value.toInt();
  } else if (value.isDouble()) {
    const double number = value.toDouble();
    uint64_t bits;
    std::memcpy(&bits, &number, sizeof bits);
    out << "f" << bits;
  } else if (value.isString()) {
    out << '"' << value.toStringRef() << '"';
  } else if (value.isDevice()) {
    out << "device " << value.toDevice();
  } else if (value.isList()) {
    out << "[";
    for (const auto& item : value.toListRef()) {
      describe(out, item);
      out << ",";
    }
    out << "]";
  } else if (value.isTuple()) {
    out << "(";
    for (const auto& item : value.toTupleRef().elements()) {
      describe(out, item);
      out << ",";
    }
    out << ")";
  } else {
    out << value.tagKind() << " " << value;
  }
}

constexpr const char* kFormat = "fhelium-artifact";
constexpr const char* kSchemaVersion = "3";

// A copy of stored tensor `tensor` on `device` with its own storage; stored
// tensors are views of the container's one host buffer.
at::Tensor own(const at::Tensor& tensor, const c10::Device& device) {
  return device.is_cpu() ? tensor.clone() : tensor.to(device);
}

// One entry, decoded once per artifact.
struct Entry {
  exec::ScheduleCode code;
  // (buffer, material symbol) and (buffer, constant index)
  std::vector<std::pair<int64_t, std::string>> materials;
  std::vector<std::pair<int64_t, int64_t>> constants;
  // (symbol, size) by group id
  std::vector<std::pair<std::string, int64_t>> groups;
  // (Tensor input position, material symbol) of the inputs that the material
  // supplies on every run (Runner::fix_inputs).
  std::vector<std::pair<int64_t, std::string>> fixed;
  // A separately compiled function, whose Runner shares its caller's Arena.
  bool function = false;
  bool graphs = false;
};

std::vector<int64_t> integers(const c10::IValue& value) {
  return value.toIntVector();
}

struct Material {
  json record;
  at::Tensor value;
};

}  // namespace

struct Artifact::State {
  // The placed execution device and, by CUDA index, the device each artifact
  // CUDA device is placed on; unlisted devices keep their index.
  c10::Device device = c10::Device(c10::kCPU);
  std::map<c10::DeviceIndex, c10::DeviceIndex> placement;
  DeviceMap devices;
  json manifest;
  // The stored manifest text, which keeps integers wider than 64 bits (such
  // as table scalars of recipes) that `manifest` holds as doubles.
  std::string manifest_text;
  std::map<std::string, at::Tensor> tensors;  // on the host
  std::vector<KernelRecord> kernels;
  std::vector<at::Tensor> constants;
  std::map<std::string, Material> materials;
  std::map<std::string, Entry> entries;
  std::map<std::string, c10::intrusive_ptr<Runner>> callees;
  // Called entries that other artifacts hold, by name.
  std::map<std::string, c10::intrusive_ptr<Runner>> external;
  std::map<std::string, c10::intrusive_ptr<c10d::ProcessGroup>> groups;
  // Runners built with groups, for release_groups.
  std::vector<c10::weak_intrusive_ptr<Runner>> grouped;
  // Runners built with materials and their entries, which `bind` rebinds.
  std::vector<std::pair<c10::weak_intrusive_ptr<Runner>, const Entry*>> bound;
  // Runners of the entries that build materials.
  std::map<std::string, c10::intrusive_ptr<Runner>> preparers;
  bool prepared = false;
  std::map<std::string, std::string> digests;  // stored tensor digests

  c10::Device place(const c10::Device& device) const {
    if (!device.is_cuda() || !device.has_index()) return device;
    const auto found = placement.find(device.index());
    return found == placement.end()
               ? device
               : c10::Device(c10::DeviceType::CUDA, found->second);
  }

  // The placed device of a constant or material record.
  c10::Device place(const json& record) const {
    return place(c10::Device(record.at("device").get<std::string>()));
  }

  const c10::intrusive_ptr<Runner>& preparer(const std::string& name) {
    auto found = preparers.find(name);
    if (found == preparers.end())
      found = preparers.emplace(name, build(name, std::nullopt, "off", false))
                  .first;
    return found->second;
  }

  const at::Tensor& tensor(const std::string& name) const {
    const auto found = tensors.find(name);
    TORCH_CHECK_VALUE(found != tensors.end(), "Artifact lacks tensor ", name);
    return found->second;
  }

  const Entry& entry(const std::string& name) {
    const auto found = entries.find(name);
    if (found != entries.end()) return found->second;
    const auto& item = manifest.at("entries").at(name);
    Entry entry;
    auto& code = entry.code;
    code.name = name;
    code.devices = placement;
    exec::decode_schedule(code,
                          tensor(item.at("buffers").get<std::string>()),
                          tensor(item.at("code").get<std::string>()),
                          item.at("strings").get<std::vector<std::string>>());
    code.int_registers = item.at("int_registers").get<int64_t>();
    code.float_registers = item.at("float_registers").get<int64_t>();
    for (const auto& input : item.at("inputs")) {
      const auto kind = input.at(0).get<std::string>();
      const auto id = input.at(1).get<int64_t>();
      if (kind == "buffer")
        code.input_buffers.push_back(id);
      else if (kind == "int")
        code.input_ints.push_back(id);
      else
        code.input_floats.push_back(id);
    }
    code.read_in_place = item.value("read_in_place", std::vector<int64_t>{});
    code.output_buffers = item.at("output_buffers").get<std::vector<int64_t>>();
    for (const auto& binding : item.at("bindings")) {
      const auto buffer = binding.at(0).get<int64_t>();
      const auto& source = binding.at(1);
      if (source.contains("material"))
        entry.materials.emplace_back(buffer,
                                     source.at("material").get<std::string>());
      else
        entry.constants.emplace_back(buffer,
                                     source.at("constant").get<int64_t>());
    }
    for (const auto& group : item.value("groups", json::array()))
      entry.groups.emplace_back(group.at("symbol").get<std::string>(),
                                group.at("size").get<int64_t>());
    entry.function = item.contains("fixed_inputs");
    for (const auto& input : item.value("fixed_inputs", json::array()))
      entry.fixed.emplace_back(input.at(0).get<int64_t>(),
                               input.at(1).get<std::string>());
    entry.graphs = item.value("graphs", false);
    return entries.emplace(name, std::move(entry)).first->second;
  }

  c10::intrusive_ptr<Runner> build(
      const std::string& name,
      const std::optional<c10::intrusive_ptr<Arena>>& arena,
      const std::string& graphs,
      bool profile) {
    const auto& entry = this->entry(name);
    std::vector<std::string> missing;
    std::vector<std::pair<int64_t, std::string>> read(entry.materials);
    read.insert(read.end(), entry.fixed.begin(), entry.fixed.end());
    for (const auto& [buffer, symbol] : read) {
      const auto found = materials.find(symbol);
      TORCH_CHECK_VALUE(found != materials.end(),
                        "Artifact entry ",
                        name,
                        " binds material ",
                        symbol,
                        ", which the artifact does not declare");
      if (!found->second.value.defined()) missing.push_back(symbol);
    }
    if (!missing.empty()) {
      std::string list;
      for (const auto& symbol : missing)
        list += (list.empty() ? "" : ", ") + symbol;
      TORCH_CHECK_VALUE(
          false, "Artifact entry ", name, " needs unbound materials: ", list);
    }
    std::vector<std::string> unbound;
    for (const auto& [symbol, size] : entry.groups)
      if (groups.find(symbol) == groups.end()) unbound.push_back(symbol);
    if (!unbound.empty()) {
      std::string list;
      for (const auto& symbol : unbound)
        list += (list.empty() ? "" : ", ") + symbol;
      TORCH_CHECK_VALUE(
          false, "Artifact entry ", name, " needs unbound groups: ", list);
    }
    exec::BuildOptions options;
    options.kernel = [this](int64_t index) -> const KernelRecord& {
      return kernels.at(index);
    };
    options.callee = [this, &arena](const std::string& callee) {
      if (const auto bound = external.find(callee); bound != external.end())
        return bound->second;
      // A function entry shares the caller's Arena, above the caller's
      // buffers; other callees keep a private arena.
      const bool shared = arena.has_value() && this->entry(callee).function;
      const auto key =
          shared ? callee + "@" +
                       std::to_string(reinterpret_cast<uintptr_t>(arena->get()))
                 : callee;
      auto found = callees.find(key);
      if (found == callees.end())
        found =
            callees
                .emplace(
                    key,
                    build(callee, shared ? arena : std::nullopt, "off", false))
                .first;
      return found->second;
    };
    for (const auto& [symbol, size] : entry.groups)
      options.groups.push_back({size, {}, groups.at(symbol)});
    for (const auto& [buffer, symbol] : entry.materials)
      options.bindings.emplace_back(buffer, materials.at(symbol).value);
    for (const auto& [buffer, constant] : entry.constants)
      options.bindings.emplace_back(buffer, constants.at(constant));
    options.arena = arena;
    options.graphs = entry.graphs ? graphs : "off";
    options.profile = profile;
    auto runner = exec::build_runner(entry.code, options);
    if (!entry.fixed.empty()) {
      std::vector<int64_t> positions;
      std::vector<at::Tensor> values;
      for (const auto& [position, symbol] : entry.fixed) {
        positions.push_back(position);
        values.push_back(materials.at(symbol).value);
      }
      runner->fix_inputs(std::move(positions), std::move(values));
    }
    if (!entry.materials.empty() || !entry.fixed.empty()) {
      std::erase_if(bound,
                    [](const auto& item) { return item.first.expired(); });
      bound.emplace_back(runner, &entry);
    }
    if (!entry.groups.empty()) {
      std::erase_if(grouped, [](const auto& weak) { return weak.expired(); });
      grouped.emplace_back(runner);
    }
    return runner;
  }

  // Digest of a stored tensor with the view a record takes of it.
  std::string stored_key(const json& record, const json& view) {
    const auto name = record.at("tensor").get<std::string>();
    auto found = digests.find(name);
    if (found == digests.end()) {
      const auto& value = tensor(name);
      std::ostringstream text;
      text << value.scalar_type() << value.sizes() << " "
           << io::detail::sha256_hex(std::string_view(
                  static_cast<const char*>(value.data_ptr()), value.nbytes()));
      found = digests.emplace(name, text.str()).first;
    }
    return found->second + " " + place(record).str() + " " + view.dump();
  }

  // Key of each output of built-material entry `name`: a digest of the
  // builder calls and views that produce it from constants, stored materials
  // and constant arguments, on the load device. Two outputs with one key hold
  // equal Tensors. Entries with inputs, other bound materials, register
  // arguments, mutating operators or other instructions have no keys.
  std::optional<std::vector<std::string>> table_keys(const std::string& name) {
    const auto& entry = this->entry(name);
    if (!entry.code.input_buffers.empty() || !entry.code.input_ints.empty() ||
        !entry.code.input_floats.empty())
      return std::nullopt;
    std::map<int64_t, std::string> keys;
    for (const auto& [buffer, symbol] : entry.materials) {
      const auto& record = materials.at(symbol).record;
      if (record.value("binding", "") != "embedded") return std::nullopt;
      keys[buffer] =
          "material " + stored_key(record, record.value("view", json()));
    }
    const auto& constant_records = manifest.at("constants");
    for (const auto& [buffer, index] : entry.constants) {
      const auto& record = constant_records.at(index);
      keys[buffer] =
          "constant " + stored_key(record,
                                   json::array({record.at("sizes"),
                                                record.at("strides"),
                                                record.at("offset")}));
    }
    const auto key_of = [&](int64_t buffer) -> const std::string* {
      const auto found = keys.find(buffer);
      return found == keys.end() ? nullptr : &found->second;
    };
    for (const auto& call : entry.code.calls) {
      const auto& a = call.arguments;
      if (call.method == "release") continue;
      std::ostringstream text;
      if (call.method == "view") {
        const auto* source = key_of(a.at(1).toInt());
        if (source == nullptr) return std::nullopt;
        text << *source << " view ";
        describe(text, a.at(2));
        describe(text, a.at(3));
        describe(text, a.at(4));
        keys[a.at(0).toInt()] = io::detail::sha256_hex(text.str());
        continue;
      }
      if (call.method != "call_op") return std::nullopt;
      const auto& schema = a.at(0).toStringRef();
      const auto dot = schema.rfind('.');
      auto overload = schema.substr(dot + 1);
      if (overload == "default") overload.clear();
      const auto handle = c10::Dispatcher::singleton().findSchema(
          {schema.substr(0, dot), overload});
      if (!handle.has_value() || handle->schema().is_mutable())
        return std::nullopt;
      text << device << " " << schema << "(";
      const auto kinds = integers(a.at(1));
      const auto values = a.at(2).toListRef();
      for (size_t i = 0; i < kinds.size(); ++i) {
        switch (static_cast<exec::ArgumentKind>(kinds[i])) {
          case exec::ArgumentKind::constant:
            describe(text, values[i]);
            break;
          case exec::ArgumentKind::empty_list:
            text << "[]";
            break;
          case exec::ArgumentKind::buffer: {
            const auto* key = key_of(values[i].toInt());
            if (key == nullptr) return std::nullopt;
            text << "{" << *key << "}";
            break;
          }
          case exec::ArgumentKind::buffer_list:
            text << "[";
            for (const auto id : integers(values[i])) {
              const auto* key = id < 0 ? nullptr : key_of(id);
              if (id >= 0 && key == nullptr) return std::nullopt;
              text << (key == nullptr ? "None" : "{" + *key + "}") << ",";
            }
            text << "]";
            break;
          default:
            return std::nullopt;
        }
        text << ",";
      }
      text << ")";
      const auto digest = io::detail::sha256_hex(text.str());
      const auto results = integers(a.at(3));
      for (size_t i = 0; i < results.size(); ++i)
        keys[results[i]] = digest + "#" + std::to_string(i);
    }
    std::vector<std::string> result;
    for (const auto buffer : entry.code.output_buffers) {
      const auto* key = key_of(buffer);
      if (key == nullptr) return std::nullopt;
      result.push_back(*key);
    }
    return result;
  }

  void set(const std::string& symbol, at::Tensor value) {
    auto found = materials.find(symbol);
    TORCH_CHECK_VALUE(
        found != materials.end(), "Artifact declares no material ", symbol);
    found->second.value = std::move(value);
  }

  // Writes the `table` material `symbol`, the addresses of the plaintext
  // items of its members, once they are bound. A written table is rewritten
  // at its address. Returns whether the table was written for the first time.
  bool write_table(const std::string& symbol) {
    auto& material = materials.at(symbol);
    const auto& record = material.record;
    const auto bound = [&](const char* field, std::vector<at::Tensor>& out) {
      for (const auto& name : record.at(field)) {
        const auto& value = materials.at(name.get<std::string>()).value;
        if (!value.defined()) return false;
        out.push_back(value);
      }
      return true;
    };
    std::vector<at::Tensor> members;
    std::vector<at::Tensor> implicit;
    if (!bound("members", members) || !bound("implicit", implicit))
      return false;
    static const auto build =
        c10::Dispatcher::singleton()
            .findSchemaOrThrow("fhelium_rns_ops::weighted_sum_plaintext_table",
                               "")
            .typed<at::Tensor(at::TensorList,
                              c10::IntArrayRef,
                              const std::string&,
                              at::TensorList,
                              int64_t)>();
    const auto host = build.call(members,
                                 record.at("items").get<std::vector<int64_t>>(),
                                 record.at("layout").get<std::string>(),
                                 implicit,
                                 record.at("groups").get<int64_t>());
    if (material.value.defined()) {
      material.value.copy_(host);
      return false;
    }
    material.value = host.to(place(record));
    return true;
  }

  // The `table` materials that list `symbol` as a member.
  std::vector<std::string> tables_of(const std::string& symbol) const {
    std::vector<std::string> found;
    for (const auto& [name, material] : materials) {
      const auto& record = material.record;
      if (record.value("binding", "") != "table") continue;
      for (const char* field : {"members", "implicit"})
        for (const auto& member : record.at(field))
          if (member.get<std::string>() == symbol &&
              (found.empty() || found.back() != name))
            found.push_back(name);
    }
    return found;
  }
};

Artifact::Artifact(const std::string& path, c10::Device device)
    : Artifact(path, std::optional<c10::Device>(device), {}) {}

Artifact::Artifact(const std::string& path, const DeviceMap& devices)
    : Artifact(path, std::nullopt, devices) {}

Artifact::Artifact(const std::string& path,
                   std::optional<c10::Device> device,
                   const DeviceMap& devices)
    : state_(std::make_unique<State>()) {
  auto& s = *state_;
  auto container = io::load_container(path, c10::Device(c10::kCPU));
  const auto& metadata = container.metadata;
  const auto format = metadata.find("fhelium.format");
  TORCH_CHECK_VALUE(format != metadata.end() && format->second == kFormat,
                    path,
                    " is not an FHElium artifact");
  const auto version = metadata.find("fhelium.schema_version");
  TORCH_CHECK_VALUE(
      version != metadata.end() && version->second == kSchemaVersion,
      "Unsupported artifact schema version in ",
      path);
  s.manifest_text = metadata.at("fhelium.manifest");
  s.manifest = json::parse(s.manifest_text);
  const auto runtime = json::parse(io::native_identity());
  const auto& identity = s.manifest.at("identity");
  for (const auto& [field, value] : runtime.items()) {
    const auto recorded = identity.value(field, json());
    TORCH_CHECK(recorded == value,
                "Artifact identity mismatch: ",
                field,
                " is ",
                recorded.dump(),
                " in ",
                path,
                " and ",
                value.dump(),
                " in the loaded library");
  }
  for (auto& [name, tensor] : container.tensors)
    s.tensors.emplace(name, std::move(tensor));

  const auto& recorded = s.manifest.at("devices");
  const c10::Device execution(recorded.at("execution").get<std::string>());
  if (device && execution.is_cuda()) {
    auto target = *device;
    if (target.is_cuda() && !target.has_index()) target.set_index(0);
    TORCH_CHECK_VALUE(target.is_cuda(),
                      "The artifact executes on ",
                      execution,
                      "; place it on a CUDA device, not ",
                      target);
    s.placement[execution.index()] = target.index();
  }
  for (const auto& [source, target] : devices) {
    TORCH_CHECK_VALUE(source.is_cuda() && source.has_index() &&
                          target.is_cuda() && target.has_index(),
                      "A device mapping maps CUDA devices with indices, not ",
                      source,
                      " to ",
                      target);
    s.placement[source.index()] = target.index();
  }
  const auto available =
      c10::impl::hasDeviceGuardImpl(c10::DeviceType::CUDA)
          ? c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA)->deviceCount()
          : 0;
  std::vector<c10::Device> used{execution};
  for (const auto& name : recorded.at("other"))
    used.emplace_back(name.get<std::string>());
  for (const auto& source : used) {
    const auto target = s.place(source);
    TORCH_CHECK_VALUE(!target.is_cuda() || target.index() < available,
                      "The artifact uses ",
                      source,
                      target == source ? std::string(",")
                                       : ", placed on " + target.str() + ",",
                      " which is not a device of this process (",
                      static_cast<int>(available),
                      " CUDA device(s)); map it to an available device, for "
                      "example device={\"",
                      source,
                      "\": \"cuda:0\"}");
    s.devices.emplace_back(source, target);
  }
  s.device = s.place(execution);

  const auto architecture =
      s.device.is_cpu() ? std::string()
                        : exec::detail::device_architecture(s.device.index());
  const auto kernels = s.manifest.value("kernels", json::array());
  for (const auto& item : kernels) {
    KernelRecord record;
    record.name = item.at("name").get<std::string>();
    const auto& images = item.at("images");
    json image;
    if (images.contains(architecture)) {
      image = images.at(architecture);
      record.image_kind = architecture.rfind("sm_", 0) == 0 ? "cubin" : "hsaco";
    } else {
      TORCH_CHECK_VALUE(images.contains("ptx"),
                        "Kernel ",
                        record.name,
                        " has no image for ",
                        architecture,
                        " and no PTX");
      image = images.at("ptx");
      record.image_kind = "ptx";
    }
    if (image.is_string()) {
      const auto& bytes = s.tensor(image.get<std::string>());
      const auto* begin = bytes.const_data_ptr<uint8_t>();
      record.image.assign(begin, begin + bytes.numel());
    } else {
      const auto binary = std::filesystem::path(path).parent_path() /
                          s.manifest.at("kernel_library").get<std::string>() /
                          (image.at("sha256").get<std::string>() + ".bin");
      std::ifstream file(binary, std::ios::binary | std::ios::ate);
      const auto size = file.tellg();
      TORCH_CHECK_VALUE(
          size >= 0, "Cannot read kernel image ", binary.string());
      record.image.resize(static_cast<size_t>(size));
      file.seekg(0);
      file.read(reinterpret_cast<char*>(record.image.data()),
                static_cast<std::streamsize>(record.image.size()));
      TORCH_CHECK_VALUE(
          file.good(), "Cannot read kernel image ", binary.string());
    }
    record.num_warps = item.at("num_warps").get<int64_t>();
    record.warp_size = item.at("warp_size").get<int64_t>();
    record.num_ctas = item.at("num_ctas").get<int64_t>();
    record.shared = item.at("shared").get<int64_t>();
    record.parameter_types =
        item.at("parameter_types").get<std::vector<std::string>>();
    const auto scratch = item.at("scratch").get<std::vector<int64_t>>();
    record.global_scratch_size = scratch.at(0);
    record.global_scratch_align = scratch.at(1);
    record.profile_scratch_size = scratch.at(2);
    record.profile_scratch_align = scratch.at(3);
    record.triton_version = item.value("triton_version", "");
    s.kernels.push_back(std::move(record));
  }
  // Records that name one stored tensor share its placed copy.
  std::map<std::pair<std::string, std::string>, at::Tensor> placed;
  const auto base = [&](const json& record) -> const at::Tensor& {
    const auto name = record.at("tensor").get<std::string>();
    const auto target = s.place(record);
    auto& value = placed[{name, target.str()}];
    if (!value.defined()) value = own(s.tensor(name), target);
    return value;
  };
  const auto constants = s.manifest.value("constants", json::array());
  for (const auto& item : constants)
    s.constants.push_back(
        base(item).as_strided(item.at("sizes").get<std::vector<int64_t>>(),
                              item.at("strides").get<std::vector<int64_t>>(),
                              item.at("offset").get<int64_t>()));
  const auto materials = s.manifest.value("materials", json::object());
  for (const auto& [kind, records] : materials.items())
    for (const auto& record : records) {
      Material material{record, at::Tensor()};
      if (record.value("binding", "") == "embedded") {
        material.value = base(record);
        if (record.contains("view")) {
          const auto& view = record.at("view");
          material.value = material.value.as_strided(
              view.at("sizes").get<std::vector<int64_t>>(),
              view.at("strides").get<std::vector<int64_t>>(),
              view.at("offset").get<int64_t>());
        }
      }
      s.materials.emplace(record.at("symbol").get<std::string>(),
                          std::move(material));
    }
  for (const auto& [symbol, material] : s.materials)
    if (material.record.value("binding", "") == "table") s.write_table(symbol);
}

Artifact::~Artifact() = default;

std::string Artifact::manifest() const { return state_->manifest_text; }

DeviceMap Artifact::devices() const { return state_->devices; }

std::vector<std::string> Artifact::entries() const {
  std::vector<std::string> names;
  for (const auto& [name, item] : state_->manifest.at("entries").items())
    names.push_back(name);
  return names;
}

std::vector<ArtifactSignature> Artifact::signatures() const {
  std::vector<ArtifactSignature> result;
  for (const auto& item : state_->manifest.value("signatures", json::array())) {
    ArtifactSignature signature{item.at("name").get<std::string>(),
                                item.at("entry").get<std::string>(),
                                {},
                                item.value("prepare", std::string()),
                                0};
    if (!signature.prepare.empty())
      for (const auto& input :
           state_->manifest.at("prepare").at(signature.prepare).at("inputs"))
        signature.prepare_arguments += input.is_object();
    for (const auto& value : item.value("results", json::array()))
      signature.results.push_back(
          io::Value{value.at("value_type").get<std::string>(),
                    value.at("value_metadata").dump(),
                    {}});
    result.push_back(std::move(signature));
  }
  return result;
}

std::vector<std::string> Artifact::bind_key(const io::Value& key) {
  const auto metadata = json::parse(key.metadata);
  TORCH_CHECK_VALUE(key.tensors.count("data") != 0,
                    "Key value ",
                    key.type,
                    " has no data tensor");
  const auto& data = key.tensors.at("data");
  at::Tensor expanded;
  std::vector<std::string> bound;
  for (const auto& [symbol, material] : state_->materials) {
    const auto& record = material.record;
    if (record.value("binding", "") != "caller" ||
        record.value("role", "") != key.type || !record.contains("layout"))
      continue;
    bool same = true;
    for (const auto& [field, value] : record.at("layout").items())
      if (field != "kind" && field != "seed_rounds" &&
          (!metadata.contains(field) || metadata.at(field) != value))
        same = false;
    if (!same) continue;
    auto value = data;
    const auto shape = record.at("shape").get<std::vector<int64_t>>();
    if (value.sizes() != c10::IntArrayRef(shape) && metadata.contains("seed") &&
        key.tensors.count("seed") != 0) {
      if (!expanded.defined()) {
        static const auto expand =
            c10::Dispatcher::singleton()
                .findSchemaOrThrow("fhelium_ckks_ops::expand_key_switch_key",
                                   "")
                .typed<at::Tensor(const at::Tensor&,
                                  const at::Tensor&,
                                  c10::IntArrayRef,
                                  std::string_view,
                                  int64_t)>();
        const auto& seed = metadata.at("seed");
        expanded = expand.call(data,
                               key.tensors.at("seed"),
                               seed.at("moduli").get<std::vector<int64_t>>(),
                               seed.at("prf").get<std::string>(),
                               seed.at("rounds").get<int64_t>());
      }
      value = expanded;
    }
    bind(symbol, value);
    bound.push_back(symbol);
  }
  return bound;
}

void Artifact::bind(const std::string& symbol, const at::Tensor& value) {
  auto& s = *state_;
  const auto found = s.materials.find(symbol);
  TORCH_CHECK_VALUE(
      found != s.materials.end(), "Artifact declares no material ", symbol);
  const auto& record = found->second.record;
  if (record.contains("shape"))
    TORCH_CHECK_VALUE(
        value.sizes() ==
            c10::IntArrayRef(record.at("shape").get<std::vector<int64_t>>()),
        "Material ",
        symbol,
        " has shape ",
        record.at("shape").dump(),
        ", not ",
        value.sizes());
  if (record.contains("dtype"))
    TORCH_CHECK_VALUE(
        value.scalar_type() ==
            exec::dtype_named(record.at("dtype").get<std::string>()),
        "Material ",
        symbol,
        " has dtype ",
        record.at("dtype").get<std::string>(),
        ", not ",
        value.scalar_type());
  const auto device = s.place(record);
  TORCH_CHECK_VALUE(value.device() == device,
                    "Material ",
                    symbol,
                    " must be on ",
                    device,
                    ", not ",
                    value.device());
  found->second.value = value;
  // Runners already built read the new Tensor; Runner::bind keeps their
  // captured graphs when the address and layout are unchanged.
  std::erase_if(s.bound, [](const auto& item) { return item.first.expired(); });
  for (const auto& [weak, entry] : s.bound) {
    auto runner = weak.lock();
    if (!runner) continue;
    for (const auto& [buffer, name] : entry->materials)
      if (name == symbol) runner->bind(buffer, value);
    if (std::any_of(entry->fixed.begin(),
                    entry->fixed.end(),
                    [&](const auto& item) { return item.second == symbol; })) {
      std::vector<int64_t> positions;
      std::vector<at::Tensor> values;
      for (const auto& [position, name] : entry->fixed) {
        positions.push_back(position);
        values.push_back(s.materials.at(name).value);
      }
      runner->fix_inputs(std::move(positions), std::move(values));
    }
  }
  // Plaintext tables listing the material hold its item addresses.
  for (const auto& table : s.tables_of(symbol))
    if (s.write_table(table)) bind(table, s.materials.at(table).value);
}

at::Tensor Artifact::material(const std::string& symbol) const {
  const auto found = state_->materials.find(symbol);
  TORCH_CHECK_VALUE(found != state_->materials.end(),
                    "Artifact declares no material ",
                    symbol);
  return found->second.value;
}

std::vector<std::string> Artifact::unbound() const {
  std::vector<std::string> names;
  for (const auto& [symbol, material] : state_->materials)
    if (!material.value.defined()) names.push_back(symbol);
  return names;
}

namespace {

// The seed words of the random stream of `device` derived from `seed`:
// SHA-256 of "fhelium.random\0", the seed as 32 little-endian signed bytes
// and the stream id (0 for the CPU, 1 + index for a GPU) as 8 little-endian
// bytes gives four little-endian key words; the nonce word is 0.
at::Tensor derived_seed(int64_t seed, const c10::Device& device) {
  std::string message("fhelium.random", 15);
  for (int i = 0; i < 32; ++i)
    message.push_back(static_cast<char>(
        i < 8 ? (static_cast<uint64_t>(seed) >> (8 * i)) & 0xff
              : (seed < 0 ? 0xff : 0)));
  const uint64_t stream = device.is_cpu() ? 0 : 1 + device.index();
  for (int i = 0; i < 8; ++i)
    message.push_back(static_cast<char>((stream >> (8 * i)) & 0xff));
  const auto digest = io::detail::sha256_hex(message);
  auto words = at::zeros({5}, at::kLong);
  auto* data = words.mutable_data_ptr<int64_t>();
  for (int word = 0; word < 4; ++word) {
    uint64_t value = 0;
    for (int byte = 7; byte >= 0; --byte)
      value = value << 8 |
              std::stoul(digest.substr(16 * word + 2 * byte, 2), nullptr, 16);
    data[word] = static_cast<int64_t>(value);
  }
  return words;
}

}  // namespace

void Artifact::seed_rounding(std::optional<int64_t> seed) {
  auto& s = *state_;
  // One stream per device, as one Engine has one stream per device.
  std::map<std::string, at::Tensor> streams;
  for (auto& [symbol, material] : s.materials) {
    if (material.record.value("kind", "") != "rounding_state") continue;
    const auto device = s.place(material.record);
    auto& stream = streams[device.str()];
    if (!stream.defined()) {
      static const auto generate =
          c10::Dispatcher::singleton()
              .findSchemaOrThrow("fhelium_random_ops::generate_seed", "")
              .typed<at::Tensor()>();
      stream =
          (seed ? derived_seed(*seed, device) : generate.call()).to(device);
    }
    bind(symbol, stream);
  }
}

void Artifact::prepare() {
  auto& s = *state_;
  if (s.prepared) return;
  for (const auto& [symbol, material] : s.materials)
    if (material.record.value("kind", "") == "rounding_state" &&
        !material.value.defined()) {
      seed_rounding(std::nullopt);
      break;
    }
  // Built materials: each entry runs once.
  std::map<std::string, std::vector<std::pair<int64_t, std::string>>> built;
  for (const auto& [symbol, material] : s.materials)
    if (material.record.value("binding", "") == "built")
      built[material.record.at("entry").get<std::string>()].emplace_back(
          material.record.at("output").get<int64_t>(), symbol);
  // Tables already built by an artifact of the process are bound from the
  // table cache; an entry runs when any of its outputs is missing.
  for (const auto& [entry, outputs] : built) {
    const auto keys = s.table_keys(entry);
    std::vector<std::pair<int64_t, std::string>> missing;
    for (const auto& [output, symbol] : outputs) {
      auto cached = keys ? table_cache().find(keys->at(output)) : at::Tensor();
      if (cached.defined())
        s.set(symbol, std::move(cached));
      else
        missing.emplace_back(output, symbol);
    }
    if (missing.empty()) continue;
    const auto results = s.preparer(entry)->run({}, {}, {});
    for (const auto& [output, symbol] : missing) {
      s.set(symbol, results.at(output));
      if (keys) table_cache().insert(keys->at(output), results.at(output));
    }
  }
  s.prepared = true;
}

void Artifact::refresh(const std::string& name,
                       const std::vector<at::Tensor>& arguments) {
  auto& s = *state_;
  const auto& item = s.manifest.at("prepare").at(name);
  std::vector<at::Tensor> inputs;
  for (const auto& input : item.at("inputs")) {
    if (input.is_string()) {
      inputs.push_back(material(input.get<std::string>()));
      continue;
    }
    const auto position = input.at("argument").get<size_t>();
    TORCH_CHECK_VALUE(position < arguments.size(),
                      "Preparation entry ",
                      name,
                      " reads ",
                      position + 1,
                      " caller Tensors, got ",
                      arguments.size());
    inputs.push_back(arguments[position]);
  }
  const auto results =
      s.preparer(item.at("entry").get<std::string>())->run(inputs, {}, {});
  const auto outputs = item.at("outputs").get<std::vector<std::string>>();
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto& target = s.materials.at(outputs[i]).value;
    if (target.defined())
      target.copy_(results.at(i));
    else
      // The Runner reuses its result storage; the material owns a copy.
      bind(outputs[i], results.at(i).clone());
  }
}

void Artifact::bind_group(const std::string& symbol, const std::string& name) {
  bind_group(symbol, c10d::resolve_process_group(name));
}

void Artifact::bind_group(const std::string& symbol,
                          c10::intrusive_ptr<c10d::ProcessGroup> group) {
  TORCH_CHECK_VALUE(group, "Group ", symbol, " is bound to no process group");
  state_->groups[symbol] = std::move(group);
  // Called entries are built again with the new group.
  state_->callees.clear();
}

void Artifact::release_groups() {
  for (auto& weak : state_->grouped)
    if (auto runner = weak.lock()) runner->release_groups();
  state_->grouped.clear();
  state_->groups.clear();
  state_->callees.clear();
}

void Artifact::bind_callee(const std::string& callee,
                           c10::intrusive_ptr<exec::Runner> runner) {
  TORCH_CHECK_VALUE(runner, "Callee ", callee, " is bound to no Runner");
  state_->external[callee] = std::move(runner);
}

c10::intrusive_ptr<exec::Runner> Artifact::runner(
    const std::string& entry,
    const std::optional<c10::intrusive_ptr<exec::Arena>>& arena,
    const std::string& graphs,
    bool profile_segments) {
  return state_->build(entry, arena, graphs, profile_segments);
}

}  // namespace fhelium

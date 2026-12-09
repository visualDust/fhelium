// Launch descriptions (fhelium/describe.h) as the operators
// fhelium_describe::describe_begin and fhelium_describe::describe_end.
//
// Between them the calling thread records the launch rows of native kernels
// and, through a thread-local RecordFunction observer, every dispatched
// operator with the graph nodes that its launches create and the bytes of its
// Tensor inputs and outputs. The caller captures the same launches into a CUDA
// graph that is never instantiated; `end` reads that graph and returns
// columns:
//
//   nodes   [n, 21]: kind, name, grid xyz, block xyz, dynamic shared bytes,
//                    static shared bytes, registers, local bytes, memset or
//                    copy bytes, launch row (-1 for none), innermost operator
//                    (-1 for none), copy kind, source/target device, host
//                    pinned, host NUMA node, device (runner/describe_capture.h)
//   notes   [m, 6]:  variant, modmul32, modmul64, other ops, stream end, name
//   streams [s, 6]:  role, address, read bytes, write bytes, allocation
//                    address, allocation bytes
//   frames  [f, 6]:  name, parent (-1 for none), first node, end node,
//                    first stream, stream end
//   frame streams [t, 6]: as streams, with role -1
//   steps   [k, 4]:  first node, Runner call depth, program step, instruction
//                    (runner/describe_capture.h)
//   edges   [e, 2]:  dependency edges of the graph as (from, to) nodes
//   allocations [a, 5]: caching allocator requests of the calling thread as
//                    (1 allocation or 0 free request, device, address, bytes,
//                    node count at the request) (runner/describe_capture.h)
//
// `describe_begin` may name the multiprocessor count of another device, from
// which FHElium launch code then sizes its grids (fhelium/describe.h). ATen
// kernels keep the launch configuration of the executing device.
//
// `record_begin` and `record_end` return the same columns for launch code
// that runs on meta Tensors without a device graph. Native launches are noted
// and not executed; their nodes take the launch configuration and the kernel
// resources of the compiled kernel. Once a thread has recorded, the meta
// allocator gives each storage a distinct address that is never dereferenced;
// while the thread records, it records the allocation and free requests of
// these storages on the device named by `record_begin`. `record_input`
// returns a meta view of a device Tensor, such as a table, outside these
// requests; a recorded gather reads its indices from the device Tensor. A meta
// Tensor passed to `record_input` receives a new storage outside these
// requests, which describes an operand that exists before the recording. The
// ATen operators that launch work on CUDA become nodes: `zero_` and `fill_` a
// memset, `copy_` between contiguous Tensors of one dtype a device-to-device
// copy, and other copies and `index_select` an elementwise kernel of 128
// threads per block and two elements per thread. Nodes form one chain of edges.
//
// Names are indices into the returned string list. Kernel nodes created by
// native launches are joined to their launch rows by kernel name in launch
// order.
//
// `describe_position` returns the number of nodes captured so far on the
// current stream, the row of `nodes` that the next captured work starts at;
// `describe_allocations` the number of allocation rows so far.

#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/record_function.h>
#include <c10/core/Allocator.h>
#include <c10/util/Exception.h>
#include <fhelium/describe.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../runner/describe_capture.h"

namespace {

namespace detail = fhelium::exec::detail;

// A node of an ATen operator in a recording.
struct AtenNode {
  int64_t position;  // node index
  int8_t kind;       // 0 kernel, 1 memset, 2 copy
  std::string name;
  int64_t blocks = 0;
  int64_t threads = 0;
  int64_t bytes = 0;
};

struct Frame {
  std::string name;
  int64_t parent = -1;
  // Capture dependencies of the current stream when the operator starts and
  // ends; the nodes created in between are its nodes.
  std::vector<uint64_t> begin;
  std::vector<uint64_t> end;
  int64_t stream_begin = 0;
  int64_t stream_end = 0;
  std::vector<int64_t> inputs;  // address, bytes, allocation, bytes
  // Nodes of a recording: first node, end node and the node of an ATen
  // operator.
  int64_t first_node = 0;
  int64_t end_node = 0;
  std::optional<AtenNode> aten;
  // A recorded ATen operator outside is_aten_node that launches work: the
  // elements of its elementwise node, or -1 for its largest result.
  std::optional<int64_t> elementwise;
};

struct Observation {
  std::vector<Frame> frames;
  std::vector<int64_t> open;
  // address, read, write, allocation, allocation bytes per stream
  std::vector<int64_t> streams;
  at::CallbackHandle handle = 0;
  // Recording: the device of its nodes and allocations, its ATen nodes and
  // its allocation rows (as detail::end_allocations).
  bool record = false;
  int64_t device = 0;
  uint64_t generation = 0;
  std::vector<AtenNode> aten;
  std::vector<int64_t> allocations;
};

thread_local std::unique_ptr<Observation> observation;

// Nodes noted so far by a recording.
int64_t recorded_nodes() {
  return static_cast<int64_t>(fhelium::describe::active()->function.size() +
                              observation->aten.size());
}

std::atomic<uint64_t> generations{0};
std::atomic<int64_t> next_address{int64_t{1} << 44};

struct Recorded {
  uint64_t generation;
  int64_t address;
  int64_t bytes;
};

// Allocations of `record_input`, which no recording requests.
thread_local bool untracked = false;

bool recording() { return observation && observation->record && !untracked; }

// The device storage of each `record_input` meta storage, by meta address.
std::mutex inputs_mutex;
std::unordered_map<const void*, c10::Storage> input_storages;
// The meta storage of each device storage.
std::unordered_map<const void*, c10::Storage> meta_storages;

void release(void* context) {
  auto* recorded = static_cast<Recorded*>(context);
  if (recording() && observation->generation == recorded->generation)
    observation->allocations.insert(observation->allocations.end(),
                                    {0,
                                     observation->device,
                                     recorded->address,
                                     recorded->bytes,
                                     recorded_nodes()});
  delete recorded;
}

// The meta allocator: storage without data, which a recording addresses.
class MetaAllocator final : public c10::Allocator {
 public:
  c10::DataPtr allocate(size_t bytes) override {
    const c10::Device meta(c10::DeviceType::Meta);
    const auto size = static_cast<int64_t>(bytes);
    const auto address = next_address.fetch_add((size + 1023) / 512 * 512);
    if (!recording()) return {reinterpret_cast<void*>(address), meta};
    observation->allocations.insert(
        observation->allocations.end(),
        {1, observation->device, address, size, recorded_nodes()});
    return {reinterpret_cast<void*>(address),
            new Recorded{observation->generation, address, size},
            &release,
            meta};
  }
  void copy_data(void*, const void*, std::size_t) const override {}
};

MetaAllocator meta_allocator;

void install_meta_allocator() {
  static std::once_flag installed;
  std::call_once(installed, [] {
    c10::SetAllocator(c10::DeviceType::Meta, &meta_allocator, 1);
  });
}

at::Tensor record_input(const at::Tensor& tensor) {
  install_meta_allocator();
  if (tensor.is_meta()) {
    untracked = true;
    auto result =
        at::empty_strided(tensor.sizes(), tensor.strides(), tensor.options());
    untracked = false;
    return result;
  }
  const auto& storage = tensor.storage();
  std::lock_guard lock(inputs_mutex);
  auto found = meta_storages.find(storage.data());
  if (found == meta_storages.end()) {
    untracked = true;
    auto meta = at::empty({static_cast<int64_t>(storage.nbytes())},
                          at::TensorOptions(at::kByte).device(at::kMeta));
    untracked = false;
    input_storages.emplace(meta.storage().data(), storage);
    found = meta_storages.emplace(storage.data(), meta.storage()).first;
  }
  return at::empty({0}, tensor.options().device(at::kMeta))
      .set_(found->second,
            tensor.storage_offset(),
            tensor.sizes(),
            tensor.strides());
}

// The device Tensor that a `record_input` meta Tensor views.
at::Tensor recorded_input(const at::Tensor& tensor) {
  if (!tensor.is_meta()) return tensor;
  std::lock_guard lock(inputs_mutex);
  const auto& storage = input_storages.at(tensor.storage().data());
  return at::empty({0}, tensor.options().device(storage.device()))
      .set_(storage, tensor.storage_offset(), tensor.sizes(), tensor.strides());
}

bool is_aten_node(const std::string& name) {
  return name == "aten::zero_" || name == "aten::fill_" ||
         name == "aten::copy_" || name == "aten::index_select" ||
         name == "aten::cat";
}

// Whether an ATen operator launches work on CUDA: an operator that writes a
// Tensor operand or returns a new Tensor, other than allocations and views.
bool launches(const at::RecordFunction& call) {
  const auto name = call.operator_name();
  if (!name || name->name.rfind("aten::", 0) != 0) return false;
  static thread_local std::unordered_map<std::string, bool> found;
  const auto key = name->name + "." + name->overload_name;
  if (const auto it = found.find(key); it != found.end()) return it->second;
  const auto handle = c10::Dispatcher::singleton().findSchema(*name);
  bool result = false;
  if (handle && name->name.rfind("aten::empty", 0) != 0 &&
      name->name.rfind("aten::new_empty", 0) != 0 &&
      name->name != "aten::_unsafe_view" && name->name != "aten::resize_" &&
      name->name != "aten::set_") {
    const auto& schema = handle->schema();
    result =
        schema.is_mutable() ||
        std::any_of(schema.returns().begin(),
                    schema.returns().end(),
                    [](const c10::Argument& value) {
                      return value.alias_info() == nullptr &&
                             value.type()->kind() == c10::TypeKind::TensorType;
                    });
  }
  return found.emplace(key, result).first->second;
}

// The node of an ATen operator `name` with `inputs`.
AtenNode aten_node(const std::string& name,
                   c10::ArrayRef<const c10::IValue> inputs) {
  AtenNode node{0, 0, ""};
  if (name == "aten::cat") {
    // The vectorized batched copy moves 16 bytes per thread in blocks of
    // 128 threads, with the blocks of each input in one grid row.
    int64_t element = 0;
    for (const auto& tensor : inputs[0].toTensorList()) {
      const at::Tensor& input = tensor;
      element = input.element_size();
      node.blocks += (input.numel() * element + 2047) / 2048;
    }
    node.threads = 128;
    node.name =
        "void at::native::(anonymous namespace)::CatArrayBatchedCopy_"
        "vectorized<at::native::(anonymous namespace)::OpaqueType<" +
        std::to_string(element) +
        "u>, unsigned int, 1, 128, 1, 16, 4>(char*, "
        "at::native::(anonymous namespace)::CatArrInputTensorMetadata<"
        "at::native::(anonymous namespace)::OpaqueType<" +
        std::to_string(element) +
        "u>, unsigned int, 128, 1>, at::native::(anonymous "
        "namespace)::TensorSizeStride<unsigned int, 4u>, int, unsigned int)";
    return node;
  }
  const auto& target = inputs[0].toTensor();
  const auto& source = name == "aten::copy_" ? inputs[1].toTensor() : target;
  // index_select(self, dim, index) writes one element per selected element.
  const auto numel =
      name == "aten::index_select"
          ? target.numel() /
                std::max<int64_t>(target.size(inputs[1].toInt()), 1) *
                inputs[2].toTensor().numel()
          : target.numel();
  const auto bytes = numel * target.element_size();
  if ((name == "aten::zero_" || name == "aten::fill_") &&
      target.is_contiguous()) {
    node.kind = 1;
    node.bytes = bytes;
  } else if (name == "aten::copy_" && target.is_contiguous() &&
             source.is_contiguous() &&
             source.scalar_type() == target.scalar_type()) {
    node.kind = 2;
    node.bytes = bytes;
  } else {
    node.name = "at::native::elementwise_kernel<128, 2>";
    node.threads = 128;
    node.blocks = (numel + 255) / 256;
  }
  return node;
}

int64_t storage_bytes(const at::Tensor& tensor) {
  return tensor.defined() && tensor.has_storage()
             ? fhelium::describe::bytes(tensor)
             : 0;
}

template <typename Visit>
void tensors(const c10::IValue& value, Visit&& visit) {
  if (value.isTensor()) {
    visit(value.toTensor());
  } else if (value.isTensorList()) {
    for (const auto& item : value.toTensorList()) visit(item);
  } else if (value.isList()) {
    for (const auto& item : value.toListRef()) tensors(item, visit);
  }
}

// The node of another launching ATen operator: an elementwise kernel over
// `numel` elements.
AtenNode elementwise_node(int64_t numel) {
  AtenNode node{0, 0, "at::native::elementwise_kernel<128, 2>"};
  node.threads = 128;
  node.blocks = (numel + 255) / 256;
  return node;
}

// The elements of an operator's elementwise node: its largest operand other
// than the first for an operator that updates its first operand in place,
// such as index_copy_, or the first without other Tensor operands, read while
// it starts; otherwise its largest result.
int64_t largest(c10::ArrayRef<const c10::IValue> values, size_t first) {
  int64_t numel = 0;
  for (size_t i = first; i < values.size(); ++i)
    tensors(values[i], [&](const at::Tensor& tensor) {
      if (tensor.defined()) numel = std::max(numel, tensor.numel());
    });
  return numel;
}

// The operator that ends a description entered its observer before `end`
// released the observation.
std::unique_ptr<at::ObserverContext> enter(const at::RecordFunction& call) {
  if (!observation) return nullptr;
  auto& state = *observation;
  Frame frame;
  frame.name = call.name();
  frame.parent = state.open.empty() ? -1 : state.open.back();
  if (!state.record) frame.begin = detail::capture_dependencies();
  // Inputs are readable only while the operator starts. copy_, zero_ and
  // fill_ overwrite their first operand without reading it.
  const bool overwrite = frame.name == "aten::copy_" ||
                         frame.name == "fhelium_describe::capture_copy_" ||
                         frame.name == "aten::zero_" ||
                         frame.name == "aten::fill_";
  bool first = true;
  for (const auto& input : call.inputs()) {
    tensors(input, [&](const at::Tensor& tensor) {
      if (!(overwrite && first) && storage_bytes(tensor) > 0)
        frame.inputs.insert(frame.inputs.end(),
                            {reinterpret_cast<int64_t>(tensor.data_ptr()),
                             storage_bytes(tensor),
                             reinterpret_cast<int64_t>(tensor.storage().data()),
                             static_cast<int64_t>(tensor.storage().nbytes())});
      first = false;
    });
  }
  if (state.record) {
    frame.first_node = recorded_nodes();
    bool nested = false;
    for (auto f = frame.parent; f >= 0 && !nested; f = state.frames[f].parent)
      nested = is_aten_node(state.frames[f].name);
    if (!nested && is_aten_node(frame.name))
      frame.aten = aten_node(frame.name, call.inputs());
    if (!nested && !frame.aten && launches(call)) {
      frame.elementwise = -1;
      if (frame.name.back() == '_') {
        const auto inputs = call.inputs();
        const auto others = largest(inputs, 1);
        frame.elementwise =
            others > 0 ? others : largest(inputs.slice(0, 1), 0);
      }
    }
  }
  state.open.push_back(static_cast<int64_t>(state.frames.size()));
  state.frames.push_back(std::move(frame));
  return nullptr;
}

void leave(const at::RecordFunction& call, at::ObserverContext*) {
  if (!observation || observation->open.empty()) return;
  auto& state = *observation;
  auto& frame = state.frames[state.open.back()];
  state.open.pop_back();
  frame.stream_begin = static_cast<int64_t>(state.streams.size() / 5);
  bool launched = false;
  if (state.record) {
    // An operator whose nested operators noted nodes has those nodes.
    if (frame.elementwise && recorded_nodes() == frame.first_node)
      frame.aten = elementwise_node(
          *frame.elementwise >= 0
              ? *frame.elementwise
              : largest(c10::ArrayRef<c10::IValue>(call.outputs()), 0));
    if (frame.aten) {
      frame.aten->position = recorded_nodes();
      state.aten.push_back(*frame.aten);
    }
    frame.end_node = recorded_nodes();
    launched = frame.end_node != frame.first_node;
  } else {
    frame.end = detail::capture_dependencies();
    launched = frame.end != frame.begin;
  }
  // Operators without launches, such as views, have no streams.
  if (launched) {
    for (size_t i = 0; i < frame.inputs.size(); i += 4)
      state.streams.insert(state.streams.end(),
                           {frame.inputs[i],
                            frame.inputs[i + 1],
                            0,
                            frame.inputs[i + 2],
                            frame.inputs[i + 3]});
    for (const auto& output : call.outputs()) {
      tensors(output, [&](const at::Tensor& tensor) {
        if (storage_bytes(tensor) > 0)
          state.streams.insert(
              state.streams.end(),
              {reinterpret_cast<int64_t>(tensor.data_ptr()),
               0,
               storage_bytes(tensor),
               reinterpret_cast<int64_t>(tensor.storage().data()),
               static_cast<int64_t>(tensor.storage().nbytes())});
      });
    }
  }
  frame.inputs.clear();
  frame.inputs.shrink_to_fit();
  frame.stream_end = static_cast<int64_t>(state.streams.size() / 5);
}

void observe(int64_t multiprocessors, bool record) {
  TORCH_CHECK(!observation, "A launch description is already active");
  fhelium::describe::begin(multiprocessors, record);
  detail::take_steps();
  observation = std::make_unique<Observation>();
  observation->record = record;
  observation->handle =
      at::addThreadLocalCallback(at::RecordFunctionCallback(enter, leave)
                                     .needsInputs(true)
                                     .needsOutputs(true)
                                     .scopes({at::RecordScope::FUNCTION}));
}

void begin(int64_t multiprocessors) {
  observe(multiprocessors, false);
  detail::begin_allocations();
}

void record_begin(int64_t multiprocessors, int64_t device) {
  install_meta_allocator();
  observe(multiprocessors, true);
  observation->device = device;
  observation->generation = ++generations;
}

at::Tensor capture_copy(const at::Tensor& target, const at::Tensor& source) {
  TORCH_CHECK((source.is_cpu() && target.is_cuda()) ||
                  (source.is_cuda() && target.is_cpu()),
              "capture_copy_ requires a CPU/CUDA tensor pair");
  TORCH_CHECK(source.scalar_type() == target.scalar_type() &&
                  source.sizes() == target.sizes() && source.is_contiguous() &&
                  target.is_contiguous() &&
                  source.is_conj() == target.is_conj() &&
                  source.is_neg() == target.is_neg(),
              "Pageable copy descriptions require equal dtype, shape and "
              "view flags with contiguous storage");
  detail::capture_copy(
      target.data_ptr(),
      source.data_ptr(),
      source.numel() * source.element_size(),
      source.is_cuda() ? source.get_device() : target.get_device());
  return target;
}

class Strings {
 public:
  int64_t operator()(const std::string& text) {
    auto found = ids_.find(text);
    if (found != ids_.end()) return found->second;
    const auto id = static_cast<int64_t>(values_.size());
    values_.push_back(text);
    ids_.emplace(text, id);
    return id;
  }
  std::vector<std::string> take() { return std::move(values_); }

 private:
  std::unordered_map<std::string, int64_t> ids_;
  std::vector<std::string> values_;
};

at::Tensor table(const std::vector<int64_t>& values, int64_t columns) {
  const auto rows = static_cast<int64_t>(values.size()) / columns;
  auto result = at::empty({rows, columns}, at::kLong);
  std::copy(values.begin(), values.end(), result.data_ptr<int64_t>());
  return result;
}

using Tables = std::tuple<at::Tensor,
                          at::Tensor,
                          at::Tensor,
                          at::Tensor,
                          at::Tensor,
                          at::Tensor,
                          at::Tensor,
                          at::Tensor,
                          std::vector<std::string>>;

// The columns of a description from its launch rows, observed operators,
// nodes, the node range [first, end) of each observed operator, dependency
// edges as node pairs and allocation rows.
Tables finish(const fhelium::describe::Columns& columns,
              const Observation& observed,
              const detail::GraphNodes& nodes,
              const std::vector<std::pair<int64_t, int64_t>>& ranges,
              const std::vector<int64_t>& edges,
              const std::vector<int64_t>& allocations) {
  const auto* state = &observed;
  const auto node_count = static_cast<int64_t>(nodes.kind.size());
  Strings strings;
  // Launch rows by kernel name, in launch order.
  std::unordered_map<const void*, std::string> host_names;
  std::unordered_map<std::string, std::deque<int64_t>> pending;
  std::vector<int64_t> notes;
  const auto rows = static_cast<int64_t>(columns.function.size());
  for (int64_t i = 0; i < rows; ++i) {
    auto found = host_names.find(columns.function[i]);
    if (found == host_names.end()) {
      const auto named = columns.names.find(columns.function[i]);
      found = host_names
                  .emplace(columns.function[i],
                           named != columns.names.end()
                               ? named->second
                               : detail::host_kernel_name(columns.function[i]))
                  .first;
    }
    pending[found->second].push_back(i);
    notes.insert(notes.end(),
                 {strings(columns.variants[columns.variant[i]]),
                  columns.modmul32[i],
                  columns.modmul64[i],
                  columns.other_ops[i],
                  columns.stream_end[i],
                  strings(detail::demangle(found->second))});
  }

  std::vector<int64_t> innermost(node_count, -1);
  std::vector<int64_t> frames;
  for (size_t f = 0; f < state->frames.size(); ++f) {
    const auto& frame = state->frames[f];
    const auto [first, end] = ranges[f];
    for (int64_t node = first; node < end; ++node)
      innermost[node] = static_cast<int64_t>(f);
    frames.insert(frames.end(),
                  {strings(frame.name),
                   frame.parent,
                   first,
                   end,
                   frame.stream_begin,
                   frame.stream_end});
  }

  std::vector<int64_t> table_nodes;
  table_nodes.reserve(node_count * 21);
  int64_t matched = 0;
  for (int64_t i = 0; i < node_count; ++i) {
    int64_t note = -1;
    if (nodes.kind[i] == 0) {
      auto found = pending.find(nodes.name[i]);
      if (found != pending.end() && !found->second.empty()) {
        note = found->second.front();
        found->second.pop_front();
        ++matched;
      }
    }
    const auto* grid = &nodes.grid[3 * i];
    const auto* block = &nodes.block[3 * i];
    table_nodes.insert(
        table_nodes.end(),
        {static_cast<int64_t>(nodes.kind[i]),
         nodes.kind[i] == 0 ? strings(detail::demangle(nodes.name[i])) : -1,
         grid[0],
         grid[1],
         grid[2],
         block[0],
         block[1],
         block[2],
         nodes.dynamic_shared[i],
         nodes.static_shared[i],
         nodes.registers[i],
         nodes.local_bytes[i],
         nodes.bytes[i],
         note,
         innermost[i],
         nodes.copy_kind[i],
         nodes.copy_source_device[i],
         nodes.copy_target_device[i],
         nodes.copy_pinned[i],
         nodes.copy_host_numa[i],
         nodes.device[i]});
  }
  TORCH_CHECK(matched == rows,
              "The captured graph lacks ",
              rows - matched,
              " described native launches");

  // L2 read traffic of each stream (fhelium::work::gather_traffic): the bytes
  // of the 32-byte sectors that its reads move from L2 to the multiprocessors
  // and the number of requests of 128-byte lines carrying them. Plain reads
  // move their read bytes; every row of a gathered stream is gathered alike.
  std::vector<int64_t> sectors(columns.read);
  std::vector<int64_t> requests(columns.read.size(), 0);
  std::map<std::tuple<const void*, int64_t, int64_t>,
           std::pair<fhelium::work::Traffic, int64_t>>
      traffic;
  for (const auto& [row, indices, element, block] : columns.gathers) {
    auto& [gather, count] = traffic[{indices.data_ptr(), element, block}];
    if (count == 0) {
      const auto table =
          recorded_input(indices).to(at::kCPU, at::kLong).contiguous();
      count = table.numel();
      gather = fhelium::work::gather_traffic(
          table.const_data_ptr<int64_t>(), count, element, block);
    }
    const auto repeat = columns.read[row] / (count * element);
    sectors[row] = 32 * gather.sectors * repeat;
    requests[row] = gather.requests * repeat;
  }
  std::vector<int64_t> streams;
  streams.reserve(columns.role.size() * 8);
  for (size_t i = 0; i < columns.role.size(); ++i)
    streams.insert(streams.end(),
                   {static_cast<int64_t>(columns.role[i]),
                    columns.data[i],
                    columns.read[i],
                    columns.write[i],
                    columns.storage[i],
                    columns.storage_bytes[i],
                    sectors[i],
                    requests[i]});
  std::vector<int64_t> frame_streams;
  frame_streams.reserve(state->streams.size() / 5 * 8);
  for (size_t i = 0; i < state->streams.size(); i += 5)
    frame_streams.insert(frame_streams.end(),
                         {-1,
                          state->streams[i],
                          state->streams[i + 1],
                          state->streams[i + 2],
                          state->streams[i + 3],
                          state->streams[i + 4],
                          state->streams[i + 1],
                          0});
  return {table(table_nodes, 21),
          table(notes, 6),
          table(streams, 8),
          table(frames, 6),
          table(frame_streams, 8),
          table(detail::take_steps(), 4),
          table(edges, 2),
          table(allocations, 5),
          strings.take()};
}

Tables end(int64_t graph) {
  TORCH_CHECK(observation && !observation->record,
              "No launch description is active");
  at::removeCallback(observation->handle);
  const auto allocations = detail::end_allocations();
  const auto state = std::move(observation);
  const auto columns = fhelium::describe::end();
  const auto nodes = detail::graph_nodes(static_cast<uint64_t>(graph));
  const auto node_count = static_cast<int64_t>(nodes.kind.size());
  // Nodes are in creation order: an operator owns the nodes after its last
  // starting dependency up to its last ending dependency.
  std::unordered_map<uint64_t, int64_t> position;
  position.reserve(node_count);
  for (int64_t i = 0; i < node_count; ++i) position.emplace(nodes.handle[i], i);
  const auto after = [&](const std::vector<uint64_t>& dependencies) {
    int64_t last = -1;
    for (auto node : dependencies) {
      const auto found = position.find(node);
      if (found != position.end()) last = std::max(last, found->second);
    }
    return last + 1;
  };
  std::vector<std::pair<int64_t, int64_t>> ranges;
  ranges.reserve(state->frames.size());
  for (const auto& frame : state->frames) {
    const auto first = after(frame.begin);
    ranges.emplace_back(first, std::max(first, after(frame.end)));
  }
  std::vector<int64_t> edges;
  edges.reserve(nodes.edge_from.size() * 2);
  for (size_t i = 0; i < nodes.edge_from.size(); ++i)
    edges.insert(
        edges.end(),
        {position.at(nodes.edge_from[i]), position.at(nodes.edge_to[i])});
  return finish(columns, *state, nodes, ranges, edges, allocations);
}

Tables record_end() {
  TORCH_CHECK(observation && observation->record, "No recording is active");
  at::removeCallback(observation->handle);
  const auto state = std::move(observation);
  const auto columns = fhelium::describe::end();
  const auto rows = columns.function.size();
  const auto count = static_cast<int64_t>(rows + state->aten.size());
  detail::GraphNodes nodes;
  const auto node = [&](int8_t kind,
                        std::string name,
                        std::array<int64_t, 7> config,
                        detail::KernelAttributes attributes,
                        int64_t bytes) {
    nodes.kind.push_back(kind);
    nodes.name.push_back(std::move(name));
    nodes.grid.insert(nodes.grid.end(), config.begin(), config.begin() + 3);
    nodes.block.insert(
        nodes.block.end(), config.begin() + 3, config.begin() + 6);
    nodes.dynamic_shared.push_back(config[6]);
    nodes.static_shared.push_back(attributes.static_shared);
    nodes.registers.push_back(attributes.registers);
    nodes.local_bytes.push_back(attributes.local_bytes);
    nodes.bytes.push_back(bytes);
    nodes.copy_kind.push_back(kind == 2 ? 3 : 0);
    nodes.copy_source_device.push_back(kind == 2 ? state->device : -2);
    nodes.copy_target_device.push_back(kind == 2 ? state->device : -2);
    nodes.copy_pinned.push_back(-1);
    nodes.copy_host_numa.push_back(-1);
    nodes.device.push_back(state->device);
  };
  std::unordered_map<const void*,
                     std::pair<std::string, detail::KernelAttributes>>
      kernels;
  size_t row = 0, aten = 0;
  for (int64_t i = 0; i < count; ++i) {
    if (aten < state->aten.size() && state->aten[aten].position == i) {
      const auto& found = state->aten[aten++];
      node(found.kind,
           found.name,
           found.kind == 0
               ? std::array<int64_t,
                            7>{found.blocks, 1, 1, found.threads, 1, 1, 0}
               : std::array<int64_t, 7>{},
           {},
           found.bytes);
      continue;
    }
    const auto* function = columns.function[row];
    auto known = kernels.find(function);
    if (known == kernels.end()) {
      const auto named = columns.names.find(function);
      known = kernels
                  .emplace(
                      function,
                      named != columns.names.end()
                          ? std::pair(named->second, detail::KernelAttributes{})
                          : std::pair(detail::host_kernel_name(function),
                                      detail::kernel_attributes(function)))
                  .first;
    }
    std::array<int64_t, 7> config{};
    std::copy_n(columns.config.begin() + 7 * row, 7, config.begin());
    node(0, known->second.first, config, known->second.second, 0);
    ++row;
  }
  std::vector<std::pair<int64_t, int64_t>> ranges;
  ranges.reserve(state->frames.size());
  for (const auto& frame : state->frames)
    ranges.emplace_back(frame.first_node, frame.end_node);
  std::vector<int64_t> edges;
  for (int64_t i = 1; i < count; ++i) edges.insert(edges.end(), {i - 1, i});
  return finish(columns, *state, nodes, ranges, edges, state->allocations);
}

int64_t position() { return detail::captured_nodes(); }

int64_t allocation_count() { return detail::allocation_count(); }

// Ends an interrupted description without reading a graph.
void abandon() {
  if (observation) {
    at::removeCallback(observation->handle);
    observation.reset();
  }
  if (fhelium::describe::active() != nullptr) fhelium::describe::end();
  detail::take_steps();
  detail::end_allocations();
}

}  // namespace

TORCH_LIBRARY(fhelium_describe, m) {
  m.def("describe_begin(int multiprocessors) -> ()", &begin);
  m.def("record_begin(int multiprocessors, int device) -> ()", &record_begin);
  m.def("record_input(Tensor tensor) -> Tensor", &record_input);
  m.def(
      "record_end() -> (Tensor nodes, Tensor notes, Tensor streams, Tensor "
      "frames, Tensor frame_streams, Tensor steps, Tensor edges, Tensor "
      "allocations, str[] names)",
      &record_end);
  m.def(
      "describe_end(int graph) -> (Tensor nodes, Tensor notes, Tensor "
      "streams, Tensor frames, Tensor frame_streams, Tensor steps, Tensor "
      "edges, Tensor allocations, str[] names)",
      &end);
  m.def("describe_abandon() -> ()", &abandon);
  m.def("describe_position() -> int", &position);
  m.def("describe_allocations() -> int", &allocation_count);
  m.def("capture_copy_(Tensor(a!) target, Tensor source) -> Tensor(a!)",
        &capture_copy);
}

#pragma once

// Launch descriptions. While a thread describes, every native kernel launch
// (fhelium_launch) appends one row to the thread's Columns: the host function
// of the kernel and its L1 work (fhelium/cost/work.h), whose operand slots
// the launch binds to the Tensors or pointers it accesses. Graph capture of
// the same launches supplies the launch configuration and the resources of
// the compiled kernel; these rows add the work, which depends only on the
// operands and not on the device.
// A description may name the multiprocessor count of another device; launch
// code that sizes grids from the multiprocessor count reads it through
// `multiprocessors`. A recording description notes the launches without
// executing them, so its operands may be meta Tensors. Outside a description a
// launch reads one thread-local pointer.

#include <ATen/core/Tensor.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cost/work.h"
#include "export.h"

namespace fhelium::describe {

// Launch rows and their streams, one array per field. Streams of launch i are
// rows [stream_end[i - 1], stream_end[i]) of the stream arrays.
struct Columns {
  std::vector<const void*> function;
  // Grid xyz, block xyz and dynamic shared bytes of each launch.
  std::vector<int64_t> config;
  std::vector<int32_t> variant;
  std::vector<int64_t> modmul32;
  std::vector<int64_t> modmul64;
  std::vector<int64_t> other_ops;
  std::vector<int64_t> stream_end;
  std::vector<int8_t> role;
  std::vector<int64_t> data;
  std::vector<int64_t> read;
  std::vector<int64_t> write;
  // Base address and bytes of the allocation that holds each stream.
  std::vector<int64_t> storage;
  std::vector<int64_t> storage_bytes;
  // Streams read through an index table: (stream row, index Tensor, element
  // bytes, threads per block). Element j of the last axis of the stream is
  // read at position indices[j].
  std::vector<std::tuple<int64_t, at::Tensor, int64_t, int64_t>> gathers;
  std::vector<std::string> variants;
  std::unordered_map<std::string, int32_t> variant_ids;
  // Kernel names of launched functions that have no host stub, such as
  // generated kernels loaded from images.
  std::unordered_map<const void*, std::string> names;
  // Multiprocessor count of the described device; 0 for the executing device.
  int64_t multiprocessors = 0;
  // Launches are noted and not executed.
  bool record = false;

  FHELIUM_API int32_t intern(const std::string& variant);
};

// Bytes of the distinct elements of `tensor`: axes of stride zero, such as
// broadcast batch axes, repeat the same storage.
inline int64_t bytes(const at::Tensor& tensor) {
  int64_t count = 1;
  for (int64_t axis = 0; axis < tensor.dim(); ++axis)
    if (tensor.stride(axis) != 0) count *= tensor.size(axis);
  return count * static_cast<int64_t>(tensor.element_size());
}

// The operand bound to a slot of a launch: a Tensor, whose allocation holds
// it and whose distinct bytes are its extent, or a pointer, which is its own
// allocation.
struct Operand {
  Operand(const at::Tensor& value)
      : data(value.data_ptr()),
        storage(value.storage().data()),
        storage_bytes(static_cast<int64_t>(value.storage().nbytes())),
        bytes(describe::bytes(value)),
        tensor(value) {}
  Operand(const void* pointer) : data(pointer), storage(pointer) {}
  // A pointer operand of `bytes` bytes.
  Operand(const void* pointer, int64_t bytes)
      : data(pointer), storage(pointer), bytes(bytes) {}
  Operand() : Operand(nullptr) {}

  const void* data;
  const void* storage;
  int64_t storage_bytes = -1;
  int64_t bytes = 0;
  at::Tensor tensor;
};

// Operands of a launch by slot and their bytes (the `bytes` argument of the
// work functions).
class Operands {
 public:
  Operands() = default;
  Operands(std::initializer_list<Operand> operands) {
    for (const auto& operand : operands) push_back(operand);
  }
  void push_back(const Operand& operand) {
    operands_.push_back(operand);
    bytes_.push_back(operand.bytes);
  }
  const Operand& operator[](int slot) const { return operands_[slot]; }
  size_t size() const { return operands_.size(); }
  const int64_t* bytes() const { return bytes_.data(); }

 private:
  std::vector<Operand> operands_;
  std::vector<int64_t> bytes_;
};

// Writes the work of the current launch row of `columns`.
class Work {
 public:
  explicit Work(Columns& columns) : columns_(columns) {}

  // The work `launch` with its slots bound to `operands`.
  void add(const work::Launch& launch, const Operands& operands) {
    variant = launch.variant;
    columns_.modmul32.back() += launch.modmul32;
    columns_.modmul64.back() += launch.modmul64;
    columns_.other_ops.back() += launch.other_ops;
    for (const auto& flow : launch.flows) {
      const auto& operand = operands[flow.slot];
      columns_.role.push_back(static_cast<int8_t>(flow.role));
      columns_.data.push_back(reinterpret_cast<int64_t>(operand.data));
      columns_.read.push_back(flow.read);
      columns_.write.push_back(flow.write);
      columns_.storage.push_back(reinterpret_cast<int64_t>(operand.storage));
      columns_.storage_bytes.push_back(operand.storage_bytes >= 0
                                           ? operand.storage_bytes
                                           : std::max(flow.read, flow.write));
      if (flow.index >= 0)
        columns_.gathers.emplace_back(
            static_cast<int64_t>(columns_.role.size()) - 1,
            operands[flow.index].tensor,
            flow.element,
            flow.block);
    }
  }

  std::string variant;

 private:
  Columns& columns_;
};

// The description active on this thread, or null.
FHELIUM_API Columns* active();
// Starts a description on this thread for a device with `multiprocessors`
// multiprocessors (0 for the executing device), which records launches
// without executing them when `record` holds; descriptions do not nest.
FHELIUM_API void begin(int64_t multiprocessors = 0, bool record = false);
// Ends the description of this thread and returns its rows.
FHELIUM_API Columns end();

// The multiprocessor count that launch code sizes grids from: that of the
// device described on this thread, else `actual`, the executing device's.
inline int64_t multiprocessors(int64_t actual) {
  const auto* columns = active();
  return columns != nullptr && columns->multiprocessors > 0
             ? columns->multiprocessors
             : actual;
}

// Appends the row of a launch of the kernel whose host function is
// `function` with grid, block and dynamic shared bytes `config`;
// `annotate(Work&)` writes its work.
template <typename Annotate>
void note(Columns& columns,
          const void* function,
          std::initializer_list<int64_t> config,
          Annotate&& annotate) {
  columns.function.push_back(function);
  columns.config.insert(columns.config.end(), config);
  columns.modmul32.push_back(0);
  columns.modmul64.push_back(0);
  columns.other_ops.push_back(0);
  Work work(columns);
  annotate(work);
  columns.variant.push_back(columns.intern(work.variant));
  columns.stream_end.push_back(static_cast<int64_t>(columns.role.size()));
}

}  // namespace fhelium::describe

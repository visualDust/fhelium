#include <hip/hip_runtime.h>
#include "backends.h"
#include "cpu/info.h"
#include "cpu/numa_memory.h"

#include <pybind11/stl.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fhelium_runtime {
namespace py = pybind11;
namespace {
void check(hipError_t error) {
  if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}
int attribute(hipDeviceAttribute_t attr, int device) {
  int value = 0;
  check(hipDeviceGetAttribute(&value, attr, device));
  return value;
}
struct DeviceGuard {
  hipCtx_t previous = nullptr;
  DeviceGuard() {
    check(hipInit(0));
    check(hipCtxGetCurrent(&previous));
  }
  ~DeviceGuard() { hipCtxSetCurrent(previous); }
};
std::string pci_bus_id(int index) {
  char bus_id[32]{};
  check(hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), index));
  // HIP may use uppercase hex; Linux sysfs uses lowercase BDF names.
  std::string result(bus_id);
  std::transform(
      result.begin(), result.end(), result.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });
  return result;
}
std::string uuid_string(const hipUUID& uuid) {
  std::string result = "GPU-";
  for (int i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) result += '-';
    char byte[3];
    std::snprintf(
        byte, sizeof(byte), "%02x", static_cast<unsigned char>(uuid.bytes[i]));
    result += byte;
  }
  return result;
}

// Each resource records its owning device, including during exception cleanup.
struct Resources {
  std::vector<std::pair<int, void*>> buffers;
  std::vector<std::unique_ptr<NumaMemory>> hosts;
  std::optional<int> numa_node;
  explicit Resources(std::optional<int> node) : numa_node(node) {}
  std::vector<std::pair<int, hipStream_t>> streams;
  std::vector<std::pair<int, hipEvent_t>> events;
  std::vector<std::pair<int, int>> enabled_peers;
  ~Resources() {
    for (auto [device, stream] : streams) {
      hipSetDevice(device);
      hipStreamSynchronize(stream);
    }
    for (auto [device, event] : events) {
      hipSetDevice(device);
      hipEventDestroy(event);
    }
    for (auto [device, stream] : streams) {
      hipSetDevice(device);
      hipStreamDestroy(stream);
    }
    for (auto [device, buffer] : buffers) {
      hipSetDevice(device);
      hipFree(buffer);
    }
    for (const auto& host : hosts) hipHostUnregister(host->data());
    for (auto [source, target] : enabled_peers) {
      hipSetDevice(source);
      hipDeviceDisablePeerAccess(target);
    }
  }
  void* buffer(int device, size_t bytes) {
    check(hipSetDevice(device));
    void* result = nullptr;
    check(hipMalloc(&result, bytes));
    buffers.emplace_back(device, result);
    check(hipMemset(result, 0, bytes));
    return result;
  }
  void* host(size_t bytes) {
    auto memory = std::make_unique<NumaMemory>(bytes, numa_node);
    check(hipHostRegister(memory->data(), bytes, hipHostRegisterPortable));
    void* result = memory->data();
    hosts.push_back(std::move(memory));
    return result;
  }
  hipStream_t stream(int device) {
    check(hipSetDevice(device));
    hipStream_t result;
    check(hipStreamCreateWithFlags(&result, hipStreamNonBlocking));
    streams.emplace_back(device, result);
    return result;
  }
  hipEvent_t event(int device, bool timing = true) {
    check(hipSetDevice(device));
    hipEvent_t result;
    check(hipEventCreateWithFlags(
        &result, timing ? hipEventDefault : hipEventDisableTiming));
    events.emplace_back(device, result);
    return result;
  }
  void enable_peer(int source, int target) {
    check(hipSetDevice(source));
    const auto error = hipDeviceEnablePeerAccess(target, 0);
    if (error == hipSuccess)
      enabled_peers.emplace_back(source, target);
    else if (error == hipErrorPeerAccessAlreadyEnabled)
      hipGetLastError();
    else
      check(error);
  }
};

struct Transfer {
  int source, target, owner;
  bool staged;
  void *src, *dst, *staging = nullptr;
  hipStream_t stream, target_stream = nullptr;
  hipEvent_t start, stop, first_leg = nullptr, second_leg = nullptr;

  Transfer(Resources& resources,
           int from,
           int to,
           size_t bytes,
           bool host_staged = false)
      : source(from),
        target(to),
        owner(from < 0 ? to : from),
        staged(host_staged) {
    check(hipSetDevice(owner));
    src = source < 0 ? resources.host(bytes) : resources.buffer(source, bytes);
    dst = target < 0 ? resources.host(bytes) : resources.buffer(target, bytes);
    stream = resources.stream(owner);
    start = resources.event(owner);
    stop = resources.event(owner);
    if (staged) {
      staging = resources.host(bytes);
      target_stream = resources.stream(target);
      first_leg = resources.event(source, false);
      second_leg = resources.event(target, false);
    }
  }
  void begin() {
    check(hipSetDevice(owner));
    check(hipEventRecord(start, stream));
  }
  void enqueue(size_t bytes) {
    check(hipSetDevice(owner));
    if (source < 0)
      check(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream));
    else if (target < 0)
      check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream));
    else if (!staged)
      check(hipMemcpyPeerAsync(dst, target, src, source, bytes, stream));
    else {
      check(hipMemcpyAsync(staging, src, bytes, hipMemcpyDeviceToHost, stream));
      check(hipEventRecord(first_leg, stream));
      check(hipSetDevice(target));
      check(hipStreamWaitEvent(target_stream, first_leg, 0));
      check(hipMemcpyAsync(
          dst, staging, bytes, hipMemcpyHostToDevice, target_stream));
      check(hipEventRecord(second_leg, target_stream));
      check(hipSetDevice(source));
      // This wait also protects the staging buffer before the next D2H copy.
      check(hipStreamWaitEvent(stream, second_leg, 0));
    }
  }
  void end() {
    check(hipSetDevice(owner));
    check(hipEventRecord(stop, stream));
  }
  void synchronize() {
    check(hipSetDevice(owner));
    check(hipStreamSynchronize(stream));
  }
  double seconds(int copies) {
    check(hipSetDevice(owner));
    check(hipEventSynchronize(stop));
    float milliseconds = 0;
    check(hipEventElapsedTime(&milliseconds, start, stop));
    return milliseconds * 1e-3 / copies;
  }
};

}  // namespace

py::dict query_machine(bool runtime_devices) {
  int count = 0;
  if (runtime_devices) {
    const auto status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice || status == hipErrorInsufficientDriver)
      hipGetLastError();
    else
      check(status);
  }
  py::list devices, peers;
  for (int index = 0; index < count; ++index) {
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, index));
    const auto bus_id = pci_bus_id(index);
    py::dict device;
    device["index"] = index;
    device["physical_index"] = index;
    device["backend"] = "hip";
    device["architecture"] = prop.gcnArchName;
    device["name"] = prop.name;
    device["uuid"] = uuid_string(prop.uuid);
    device["compute_capability"] = std::vector<int>{prop.major, prop.minor};
    device["clock_hz"] =
        static_cast<double>(attribute(hipDeviceAttributeClockRate, index)) *
        1000;
    device["memory_clock_hz"] = static_cast<double>(attribute(
                                    hipDeviceAttributeMemoryClockRate, index)) *
                                1000;
    device["memory_bus_width_bits"] = prop.memoryBusWidth;
    device["multiprocessors"] = prop.multiProcessorCount;
    device["warp_size"] = prop.warpSize;
    device["max_threads_per_block"] = prop.maxThreadsPerBlock;
    device["max_threads_per_multiprocessor"] = prop.maxThreadsPerMultiProcessor;
    device["max_blocks_per_multiprocessor"] = prop.maxBlocksPerMultiProcessor;
    device["registers_per_multiprocessor"] = prop.regsPerMultiprocessor;
    device["max_registers_per_thread"] = py::none();
    device["shared_memory_per_block"] = prop.sharedMemPerBlock;
    device["shared_memory_per_multiprocessor"] =
        prop.sharedMemPerMultiprocessor;
    device["max_shared_memory_per_block"] = prop.sharedMemPerBlockOptin;
    device["l2_cache_bytes"] = prop.l2CacheSize;
    device["memory_bytes"] = prop.totalGlobalMem;
    device["copy_engines"] =
        attribute(hipDeviceAttributeAsyncEngineCount, index);
    device["pci_bus_id"] = bus_id;
    device["pci_domain"] = prop.pciDomainID;
    device["pci_bus"] = prop.pciBusID;
    device["pci_device"] = prop.pciDeviceID;
    add_pci_location(device, bus_id);
    device["power_limit_watts"] = py::none();
    device["sm_clock_hz"] = py::none();
    device["max_clock_hz"] = py::none();
    device["pcie_bandwidth"] = py::none();
    device["nvlinks"] = py::list();
    devices.append(device);
  }
  for (int source = 0; source < count; ++source) {
    for (int target = 0; target < count; ++target) {
      if (source == target) continue;
      int access = 0, rank = 0, atomics = 0;
      check(hipDeviceCanAccessPeer(&access, source, target));
      check(hipDeviceGetP2PAttribute(
          &rank, hipDevP2PAttrPerformanceRank, source, target));
      check(hipDeviceGetP2PAttribute(
          &atomics, hipDevP2PAttrNativeAtomicSupported, source, target));
      py::dict peer;
      peer["source"] = source;
      peer["target"] = target;
      peer["access"] = access != 0;
      peer["performance_rank"] = rank;
      peer["native_atomics"] = atomics != 0;
      peer["topology"] = "unknown";
      peers.append(peer);
    }
  }
  py::dict result;
  result["host"] = host_info();
  result["devices"] = devices;
  result["peers"] = peers;
  result["physical_devices"] = devices;
  result["physical_peers"] = peers;
  return result;
}

py::object sm_clock_hz(int index) {
  (void)index;
  return py::none();
}

py::dict measure_transfers(const py::list& requests, size_t size, int repeats) {
  DeviceGuard guard;
  std::vector<std::unique_ptr<Resources>> resources;
  std::vector<std::unique_ptr<Transfer>> transfers;
  std::vector<std::unique_ptr<NumaMemory>> pageable;
  std::vector<size_t> working_sets, cursors, sizes;
  const auto host = host_info();
  for (auto request : requests) {
    const size_t transfer_size =
        request.contains("bytes") ? py::cast<size_t>(request["bytes"]) : size;
    sizes.push_back(transfer_size);
    const int source = py::cast<int>(request["source"]),
              target = py::cast<int>(request["target"]);
    const auto node = py::cast<std::optional<int>>(request["numa_node"]);
    const auto mode = py::cast<std::string>(request["mode"]);
    resources.push_back(std::make_unique<Resources>(node));
    auto& owner = *resources.back();
    if (source >= 0 && target >= 0 && mode != "host-staged") {
      owner.enable_peer(source, target);
      owner.enable_peer(target, source);
    }
    transfers.push_back(std::make_unique<Transfer>(
        owner, source, target, transfer_size, mode == "host-staged"));
    size_t working = 0;
    if (mode == "pageable") {
      size_t cache = 0;
      for (auto numa : host["numa_nodes"])
        if (!node || py::cast<int>(numa["id"]) == *node)
          for (auto entry : numa["caches"])
            if (py::cast<int>(entry["level"]) == 3)
              cache += py::cast<size_t>(entry["capacity_bytes"]);
      working = ((std::max(transfer_size, 2 * cache) + transfer_size - 1) /
                 transfer_size) *
                transfer_size;
      pageable.push_back(std::make_unique<NumaMemory>(working, node));
    } else
      pageable.push_back(nullptr);
    working_sets.push_back(working);
    cursors.push_back(0);
  }
  auto enqueue = [&](size_t i) {
    auto& transfer = *transfers[i];
    if (pageable[i]) {
      void* address =
          static_cast<unsigned char*>(pageable[i]->data()) + cursors[i];
      if (transfer.source < 0)
        transfer.src = address;
      else
        transfer.dst = address;
      cursors[i] = (cursors[i] + sizes[i]) % working_sets[i];
    }
    transfer.enqueue(sizes[i]);
  };
  for (size_t i = 0; i < transfers.size(); ++i) enqueue(i);
  for (auto& transfer : transfers) transfer->synchronize();
  const int copies = size <= 4096 ? 50 : 5;
  const bool wall = std::any_of(pageable.begin(),
                                pageable.end(),
                                [](const auto& value) { return bool(value); });
  std::vector<std::vector<double>> samples(transfers.size()),
      own_intervals(transfers.size());
  std::vector<double> aggregate, spans;
  auto& first = *transfers.front();
  std::map<int, hipEvent_t> anchors;
  std::map<int, hipStream_t> controls;
  for (auto& transfer : transfers)
    if (!anchors.count(transfer->owner)) {
      anchors[transfer->owner] = resources.front()->event(transfer->owner);
      controls[transfer->owner] = resources.front()->stream(transfer->owner);
    }
  auto complete = resources.front()->event(first.owner);
  const auto elapsed = [&](hipEvent_t start, hipEvent_t end) {
    float milliseconds = 0;
    check(hipEventElapsedTime(&milliseconds, start, end));
    return milliseconds * 1e-3 / copies;
  };
  for (int repeat = 0; repeat < repeats; ++repeat) {
    // Complete anchors before enqueueing any work. A start event on a copy
    // stream can itself wait behind another engine's whole copy sequence.
    for (auto [device, anchor] : anchors) {
      check(hipSetDevice(device));
      check(hipEventRecord(anchor, controls[device]));
      check(hipEventSynchronize(anchor));
    }
    const auto began = std::chrono::steady_clock::now();
    for (auto& transfer : transfers) transfer->begin();
    for (int copy = 0; copy < copies; ++copy)
      for (size_t i = 0; i < transfers.size(); ++i) enqueue(i);
    for (auto& transfer : transfers) transfer->end();
    check(hipSetDevice(first.owner));
    for (auto& transfer : transfers)
      check(hipStreamWaitEvent(controls[first.owner], transfer->stop, 0));
    check(hipEventRecord(complete, controls[first.owner]));
    check(hipEventSynchronize(complete));
    const double wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - began)
            .count() /
        copies;
    const double span =
        wall ? wall_seconds : elapsed(anchors[first.owner], complete);
    spans.push_back(span);
    for (size_t i = 0; i < transfers.size(); ++i) {
      check(hipSetDevice(transfers[i]->owner));
      samples[i].push_back(
          wall ? wall_seconds
               : elapsed(anchors[transfers[i]->owner], transfers[i]->stop));
      own_intervals[i].push_back(transfers[i]->seconds(copies));
    }
    double payload = 0;
    for (auto bytes : sizes) payload += bytes;
    aggregate.push_back(payload / span);
  }
  py::dict result;
  result["seconds"] = samples;
  result["aggregate_rates"] = aggregate;
  result["span_seconds"] = spans;
  result["own_intervals"] = own_intervals;
  result["bytes"] = sizes;
  result["copies_per_sample"] = copies;
  return result;
}
}  // namespace fhelium_runtime

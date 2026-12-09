#include <cuda.h>
#include <cuda_runtime.h>
#include "backends.h"
#include "cpu/info.h"
#include "cpu/numa_memory.h"
#include "cuda/nvml_query.h"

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
void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
int attribute(cudaDeviceAttr attr, int device) {
  int value = 0;
  check(cudaDeviceGetAttribute(&value, attr, device));
  return value;
}
// Driver functions come from the runtime's entry-point table, so the module
// does not link libcuda and imports on hosts without an NVIDIA driver.
template <typename F>
F driver(const char* name) {
  void* function = nullptr;
  cudaDriverEntryPointQueryResult status{};
  check(cudaGetDriverEntryPointByVersion(
      name, &function, 12000, cudaEnableDefault, &status));
  if (status != cudaDriverEntryPointSuccess) {
    throw std::runtime_error(std::string("CUDA driver lacks ") + name);
  }
  return reinterpret_cast<F>(function);
}
void check_driver(CUresult error) {
  if (error != CUDA_SUCCESS) {
    const char* message = nullptr;
    driver<decltype(&cuGetErrorString)>("cuGetErrorString")(error, &message);
    throw std::runtime_error(message);
  }
}
// Restores the calling thread's current context, including none.
struct DeviceGuard {
  decltype(&cuCtxSetCurrent) set_current =
      driver<decltype(&cuCtxSetCurrent)>("cuCtxSetCurrent");
  CUcontext previous = nullptr;
  DeviceGuard() {
    check_driver(driver<decltype(&cuInit)>("cuInit")(0));
    check_driver(
        driver<decltype(&cuCtxGetCurrent)>("cuCtxGetCurrent")(&previous));
  }
  ~DeviceGuard() { set_current(previous); }
};
std::string pci_bus_id(int index) {
  char bus_id[32]{};
  check(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), index));
  // CUDA may use uppercase hex; Linux sysfs uses lowercase BDF names.
  std::string result(bus_id);
  std::transform(
      result.begin(), result.end(), result.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });
  return result;
}
std::string uuid_string(const cudaUUID_t& uuid) {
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
  std::vector<std::pair<int, cudaStream_t>> streams;
  std::vector<std::pair<int, cudaEvent_t>> events;
  std::vector<std::pair<int, int>> enabled_peers;
  ~Resources() {
    for (auto [device, stream] : streams) {
      cudaSetDevice(device);
      cudaStreamSynchronize(stream);
    }
    for (auto [device, event] : events) {
      cudaSetDevice(device);
      cudaEventDestroy(event);
    }
    for (auto [device, stream] : streams) {
      cudaSetDevice(device);
      cudaStreamDestroy(stream);
    }
    for (auto [device, buffer] : buffers) {
      cudaSetDevice(device);
      cudaFree(buffer);
    }
    for (const auto& host : hosts) cudaHostUnregister(host->data());
    for (auto [source, target] : enabled_peers) {
      cudaSetDevice(source);
      cudaDeviceDisablePeerAccess(target);
    }
  }
  void* buffer(int device, size_t bytes) {
    check(cudaSetDevice(device));
    void* result = nullptr;
    check(cudaMalloc(&result, bytes));
    buffers.emplace_back(device, result);
    check(cudaMemset(result, 0, bytes));
    return result;
  }
  void* host(size_t bytes) {
    auto memory = std::make_unique<NumaMemory>(bytes, numa_node);
    check(cudaHostRegister(memory->data(), bytes, cudaHostRegisterPortable));
    void* result = memory->data();
    hosts.push_back(std::move(memory));
    return result;
  }
  cudaStream_t stream(int device) {
    check(cudaSetDevice(device));
    cudaStream_t result;
    check(cudaStreamCreateWithFlags(&result, cudaStreamNonBlocking));
    streams.emplace_back(device, result);
    return result;
  }
  cudaEvent_t event(int device, bool timing = true) {
    check(cudaSetDevice(device));
    cudaEvent_t result;
    check(cudaEventCreateWithFlags(
        &result, timing ? cudaEventDefault : cudaEventDisableTiming));
    events.emplace_back(device, result);
    return result;
  }
  void enable_peer(int source, int target) {
    check(cudaSetDevice(source));
    const auto error = cudaDeviceEnablePeerAccess(target, 0);
    if (error == cudaSuccess)
      enabled_peers.emplace_back(source, target);
    else if (error == cudaErrorPeerAccessAlreadyEnabled)
      cudaGetLastError();
    else
      check(error);
  }
};

struct Transfer {
  int source, target, owner;
  bool staged;
  void *src, *dst, *staging = nullptr;
  cudaStream_t stream, target_stream = nullptr;
  cudaEvent_t start, stop, first_leg = nullptr, second_leg = nullptr;

  Transfer(Resources& resources,
           int from,
           int to,
           size_t bytes,
           bool host_staged = false)
      : source(from),
        target(to),
        owner(from < 0 ? to : from),
        staged(host_staged) {
    check(cudaSetDevice(owner));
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
    check(cudaSetDevice(owner));
    check(cudaEventRecord(start, stream));
  }
  void enqueue(size_t bytes) {
    check(cudaSetDevice(owner));
    if (source < 0)
      check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    else if (target < 0)
      check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
    else if (!staged)
      check(cudaMemcpyPeerAsync(dst, target, src, source, bytes, stream));
    else {
      check(
          cudaMemcpyAsync(staging, src, bytes, cudaMemcpyDeviceToHost, stream));
      check(cudaEventRecord(first_leg, stream));
      check(cudaSetDevice(target));
      check(cudaStreamWaitEvent(target_stream, first_leg, 0));
      check(cudaMemcpyAsync(
          dst, staging, bytes, cudaMemcpyHostToDevice, target_stream));
      check(cudaEventRecord(second_leg, target_stream));
      check(cudaSetDevice(source));
      // This wait also protects the staging buffer before the next D2H copy.
      check(cudaStreamWaitEvent(stream, second_leg, 0));
    }
  }
  void end() {
    check(cudaSetDevice(owner));
    check(cudaEventRecord(stop, stream));
  }
  void synchronize() {
    check(cudaSetDevice(owner));
    check(cudaStreamSynchronize(stream));
  }
  double seconds(int copies) {
    check(cudaSetDevice(owner));
    check(cudaEventSynchronize(stop));
    float milliseconds = 0;
    check(cudaEventElapsedTime(&milliseconds, start, stop));
    return milliseconds * 1e-3 / copies;
  }
};

}  // namespace

py::dict query_machine(bool runtime_devices) {
  int count = 0;
  if (runtime_devices) {
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver)
      cudaGetLastError();
    else
      check(status);
  }
  Nvml nvml;
  py::list devices, peers;
  std::vector<nvmlDevice_t> nvml_devices;
  for (int index = 0; index < count; ++index) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, index));
    const auto bus_id = pci_bus_id(index);
    const auto nvml_device = nvml.device(bus_id.c_str());
    nvml_devices.push_back(nvml_device);
    py::dict device;
    device["index"] = index;
    device["physical_index"] = index;
    device["backend"] = "cuda";
    device["architecture"] =
        "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
    device["name"] = prop.name;
    device["uuid"] = uuid_string(prop.uuid);
    device["compute_capability"] = std::vector<int>{prop.major, prop.minor};
    device["clock_hz"] =
        static_cast<double>(attribute(cudaDevAttrClockRate, index)) * 1000;
    device["memory_clock_hz"] =
        static_cast<double>(attribute(cudaDevAttrMemoryClockRate, index)) *
        1000;
    device["memory_bus_width_bits"] = prop.memoryBusWidth;
    device["multiprocessors"] = prop.multiProcessorCount;
    device["warp_size"] = prop.warpSize;
    device["max_threads_per_block"] = prop.maxThreadsPerBlock;
    device["max_threads_per_multiprocessor"] = prop.maxThreadsPerMultiProcessor;
    device["max_blocks_per_multiprocessor"] =
        attribute(cudaDevAttrMaxBlocksPerMultiprocessor, index);
    device["registers_per_multiprocessor"] = prop.regsPerMultiprocessor;
    // Supported SM architectures expose 255 physical 32-bit registers per
    // thread.
    device["max_registers_per_thread"] = 255;
    device["shared_memory_per_block"] = prop.sharedMemPerBlock;
    device["shared_memory_per_multiprocessor"] =
        prop.sharedMemPerMultiprocessor;
    device["max_shared_memory_per_block"] =
        attribute(cudaDevAttrMaxSharedMemoryPerBlockOptin, index);
    device["l2_cache_bytes"] = prop.l2CacheSize;
    device["memory_bytes"] = prop.totalGlobalMem;
    device["copy_engines"] = attribute(cudaDevAttrAsyncEngineCount, index);
    device["pci_bus_id"] = bus_id;
    device["pci_domain"] = prop.pciDomainID;
    device["pci_bus"] = prop.pciBusID;
    device["pci_device"] = prop.pciDeviceID;
    add_pci_location(device, bus_id);
    nvml.add_properties(device, nvml_device);
    nvml.add_nvlinks(device, nvml_device);
    devices.append(device);
  }
  for (int source = 0; source < count; ++source) {
    for (int target = 0; target < count; ++target) {
      if (source == target) continue;
      int access = 0, rank = 0, atomics = 0;
      check(cudaDeviceCanAccessPeer(&access, source, target));
      check(cudaDeviceGetP2PAttribute(
          &rank, cudaDevP2PAttrPerformanceRank, source, target));
      check(cudaDeviceGetP2PAttribute(
          &atomics, cudaDevP2PAttrNativeAtomicSupported, source, target));
      py::dict peer;
      peer["source"] = source;
      peer["target"] = target;
      peer["access"] = access != 0;
      peer["performance_rank"] = rank;
      peer["native_atomics"] = atomics != 0;
      peer["topology"] =
          nvml.topology(nvml_devices[source], nvml_devices[target]);
      peers.append(peer);
    }
  }
  auto physical = nvml.inventory();
  if (py::len(physical) == 0) physical = devices;
  for (auto item : physical) {
    auto device = py::reinterpret_borrow<py::dict>(item);
    const auto bus = py::cast<std::string>(device["pci_bus_id"]);
    add_pci_location(device, bus);
    for (auto visible : devices)
      if (py::cast<std::string>(visible["pci_bus_id"]) == bus)
        device.attr("update")(visible);
  }
  py::list physical_peers;
  for (auto source : physical)
    for (auto target : physical) {
      const int from = py::cast<int>(source["physical_index"]),
                to = py::cast<int>(target["physical_index"]);
      if (from == to) continue;
      auto a = nvml.device(py::cast<std::string>(source["pci_bus_id"]).c_str());
      auto b = nvml.device(py::cast<std::string>(target["pci_bus_id"]).c_str());
      py::dict peer;
      peer["source"] = from;
      peer["target"] = to;
      peer["access"] = nvml.peer_access(a, b);
      peer["topology"] = nvml.topology(a, b);
      if (!source["index"].is_none() && !target["index"].is_none())
        for (auto visible : peers)
          if (py::cast<int>(visible["source"]) ==
                  py::cast<int>(source["index"]) &&
              py::cast<int>(visible["target"]) ==
                  py::cast<int>(target["index"]))
            peer["access"] = visible["access"];
      physical_peers.append(peer);
    }
  py::dict result;
  result["host"] = host_info();
  result["devices"] = devices;
  result["peers"] = peers;
  result["physical_devices"] = physical;
  result["physical_peers"] = physical_peers;
  return result;
}

py::object sm_clock_hz(int index) {
  Nvml nvml;
  return nvml.sm_clock(nvml.device(pci_bus_id(index).c_str()));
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
  std::map<int, cudaEvent_t> anchors;
  std::map<int, cudaStream_t> controls;
  for (auto& transfer : transfers)
    if (!anchors.count(transfer->owner)) {
      anchors[transfer->owner] = resources.front()->event(transfer->owner);
      controls[transfer->owner] = resources.front()->stream(transfer->owner);
    }
  auto complete = resources.front()->event(first.owner);
  const auto elapsed = [&](cudaEvent_t start, cudaEvent_t end) {
    float milliseconds = 0;
    check(cudaEventElapsedTime(&milliseconds, start, end));
    return milliseconds * 1e-3 / copies;
  };
  for (int repeat = 0; repeat < repeats; ++repeat) {
    // Complete anchors before enqueueing any work. A start event on a copy
    // stream can itself wait behind another engine's whole copy sequence.
    for (auto [device, anchor] : anchors) {
      check(cudaSetDevice(device));
      check(cudaEventRecord(anchor, controls[device]));
      check(cudaEventSynchronize(anchor));
    }
    const auto began = std::chrono::steady_clock::now();
    for (auto& transfer : transfers) transfer->begin();
    for (int copy = 0; copy < copies; ++copy)
      for (size_t i = 0; i < transfers.size(); ++i) enqueue(i);
    for (auto& transfer : transfers) transfer->end();
    check(cudaSetDevice(first.owner));
    for (auto& transfer : transfers)
      check(cudaStreamWaitEvent(controls[first.owner], transfer->stop, 0));
    check(cudaEventRecord(complete, controls[first.owner]));
    check(cudaEventSynchronize(complete));
    const double wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - began)
            .count() /
        copies;
    const double span =
        wall ? wall_seconds : elapsed(anchors[first.owner], complete);
    spans.push_back(span);
    for (size_t i = 0; i < transfers.size(); ++i) {
      check(cudaSetDevice(transfers[i]->owner));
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

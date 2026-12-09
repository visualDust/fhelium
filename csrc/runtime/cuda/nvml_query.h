#pragma once

#include <nvml.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cctype>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace fhelium_runtime {

// NVML is optional; CUDA runtime discovery remains available without it.
class Nvml {
 public:
  Nvml() {
#ifdef _WIN32
    library_ = LoadLibraryW(L"nvml.dll");
#else
    library_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
#endif
    const auto init = symbol<decltype(&nvmlInit_v2)>("nvmlInit_v2");
    ready_ = init && init() == NVML_SUCCESS;
  }
  ~Nvml() {
    if (ready_) {
      const auto shutdown = symbol<decltype(&nvmlShutdown)>("nvmlShutdown");
      if (shutdown) shutdown();
    }
    if (library_) {
#ifdef _WIN32
      FreeLibrary(library_);
#else
      dlclose(library_);
#endif
    }
  }
  Nvml(const Nvml&) = delete;
  Nvml& operator=(const Nvml&) = delete;

  nvmlDevice_t device(const char* pci_bus_id) const {
    const auto get = symbol<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(
        "nvmlDeviceGetHandleByPciBusId_v2");
    nvmlDevice_t result = nullptr;
    if (ready_ && get) get(pci_bus_id, &result);
    return result;
  }

  pybind11::object sm_clock(nvmlDevice_t device) const {
    const auto get =
        symbol<decltype(&nvmlDeviceGetClockInfo)>("nvmlDeviceGetClockInfo");
    unsigned int mhz = 0;
    return device && get && get(device, NVML_CLOCK_SM, &mhz) == NVML_SUCCESS
               ? pybind11::cast(static_cast<double>(mhz) * 1e6)
               : pybind11::none();
  }

  void add_properties(pybind11::dict& out, nvmlDevice_t device) const {
    namespace py = pybind11;
    out["sm_clock_hz"] = sm_clock(device);
    out["power_limit_watts"] = py::none();
    out["max_clock_hz"] = py::none();
    out["pcie_bandwidth"] = py::none();
    if (!device) return;
    const auto get_index =
        symbol<decltype(&nvmlDeviceGetIndex)>("nvmlDeviceGetIndex");
    unsigned int index = 0;
    if (get_index && get_index(device, &index) == NVML_SUCCESS)
      out["physical_index"] = index;
    unsigned int value = 0;
    const auto power = symbol<decltype(&nvmlDeviceGetPowerManagementLimit)>(
        "nvmlDeviceGetPowerManagementLimit");
    if (power && power(device, &value) == NVML_SUCCESS)
      out["power_limit_watts"] = value / 1000.0;
    const auto clock = symbol<decltype(&nvmlDeviceGetMaxClockInfo)>(
        "nvmlDeviceGetMaxClockInfo");
    if (clock && clock(device, NVML_CLOCK_SM, &value) == NVML_SUCCESS)
      out["max_clock_hz"] = static_cast<double>(value) * 1e6;
    const auto generation =
        symbol<decltype(&nvmlDeviceGetMaxPcieLinkGeneration)>(
            "nvmlDeviceGetMaxPcieLinkGeneration");
    const auto width = symbol<decltype(&nvmlDeviceGetMaxPcieLinkWidth)>(
        "nvmlDeviceGetMaxPcieLinkWidth");
    unsigned int gen = 0, lanes = 0;
    if (generation && width && generation(device, &gen) == NVML_SUCCESS &&
        width(device, &lanes) == NVML_SUCCESS && gen > 0 && gen <= 5) {
      const double gigatransfers =
          gen <= 2 ? 2.5 * (1u << (gen - 1)) : 8.0 * (1u << (gen - 3));
      const double encoding = gen <= 2 ? 0.8 : 128.0 / 130.0;
      out["pcie_bandwidth"] = gigatransfers * 1e9 * encoding * lanes / 8.0;
    }
  }

  void add_nvlinks(pybind11::dict& out, nvmlDevice_t device) const {
    namespace py = pybind11;
    py::list links;
    const auto state =
        symbol<decltype(&nvmlDeviceGetNvLinkState)>("nvmlDeviceGetNvLinkState");
    const auto version = symbol<decltype(&nvmlDeviceGetNvLinkVersion)>(
        "nvmlDeviceGetNvLinkVersion");
    const auto remote = symbol<decltype(&nvmlDeviceGetNvLinkRemotePciInfo_v2)>(
        "nvmlDeviceGetNvLinkRemotePciInfo_v2");
    const auto type = symbol<decltype(&nvmlDeviceGetNvLinkRemoteDeviceType)>(
        "nvmlDeviceGetNvLinkRemoteDeviceType");
    if (device && state && version)
      for (unsigned int id = 0; id < NVML_NVLINK_MAX_LINKS; ++id) {
        unsigned int link_version = 0;
        nvmlEnableState_t active{};
        if (version(device, id, &link_version) != NVML_SUCCESS ||
            state(device, id, &active) != NVML_SUCCESS)
          continue;
        py::dict link;
        link["link_id"] = id;
        link["version"] = link_version;
        link["active"] = active == NVML_FEATURE_ENABLED;
        link["remote_pci_bus_id"] = py::none();
        link["remote_type"] = py::none();
        nvmlPciInfo_t pci{};
        if (remote && remote(device, id, &pci) == NVML_SUCCESS) {
          std::string bus = pci.busId;
          while (bus.size() > 12 && bus[0] == '0') bus.erase(0, 1);
          std::transform(
              bus.begin(), bus.end(), bus.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
              });
          link["remote_pci_bus_id"] = bus;
        }
        nvmlIntNvLinkDeviceType_t remote_type{};
        if (type && type(device, id, &remote_type) == NVML_SUCCESS) {
          if (remote_type == NVML_NVLINK_DEVICE_TYPE_GPU)
            link["remote_type"] = "gpu";
          else if (remote_type == NVML_NVLINK_DEVICE_TYPE_SWITCH)
            link["remote_type"] = "switch";
          else if (remote_type == NVML_NVLINK_DEVICE_TYPE_IBMNPU)
            link["remote_type"] = "cpu";
        }
        links.append(link);
      }
    out["nvlinks"] = links;
  }

  pybind11::list inventory() const {
    namespace py = pybind11;
    py::list devices;
    const auto count_devices =
        symbol<decltype(&nvmlDeviceGetCount_v2)>("nvmlDeviceGetCount_v2");
    const auto by_index = symbol<decltype(&nvmlDeviceGetHandleByIndex_v2)>(
        "nvmlDeviceGetHandleByIndex_v2");
    unsigned int count = 0;
    if (!ready_ || !count_devices || !by_index ||
        count_devices(&count) != NVML_SUCCESS)
      return devices;
    const auto get_name =
        symbol<decltype(&nvmlDeviceGetName)>("nvmlDeviceGetName");
    const auto get_uuid =
        symbol<decltype(&nvmlDeviceGetUUID)>("nvmlDeviceGetUUID");
    const auto get_pci =
        symbol<decltype(&nvmlDeviceGetPciInfo_v3)>("nvmlDeviceGetPciInfo_v3");
    const auto get_memory =
        symbol<decltype(&nvmlDeviceGetMemoryInfo)>("nvmlDeviceGetMemoryInfo");
    const auto capability =
        symbol<decltype(&nvmlDeviceGetCudaComputeCapability)>(
            "nvmlDeviceGetCudaComputeCapability");
    for (unsigned int index = 0; index < count; ++index) {
      nvmlDevice_t handle = nullptr;
      if (by_index(index, &handle) != NVML_SUCCESS) continue;
      py::dict out;
      char name[NVML_DEVICE_NAME_V2_BUFFER_SIZE]{},
          uuid[NVML_DEVICE_UUID_BUFFER_SIZE]{};
      nvmlPciInfo_t pci{};
      if (get_name) get_name(handle, name, sizeof(name));
      if (get_uuid) get_uuid(handle, uuid, sizeof(uuid));
      if (get_pci) get_pci(handle, &pci);
      std::string bus = pci.busId;
      while (bus.size() > 12 && bus[0] == '0') bus.erase(0, 1);
      std::transform(bus.begin(), bus.end(), bus.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });
      out["physical_index"] = index;
      out["index"] = py::none();
      out["backend"] = "cuda";
      out["name"] = name;
      out["uuid"] = uuid;
      out["pci_bus_id"] = bus;
      out["pci_domain"] = pci.domain;
      out["pci_bus"] = pci.bus;
      out["pci_device"] = pci.device;
      int major = 0, minor = 0;
      if (capability && capability(handle, &major, &minor) == NVML_SUCCESS) {
        out["architecture"] =
            "sm_" + std::to_string(major) + std::to_string(minor);
        out["compute_capability"] = py::make_tuple(major, minor);
      }
      nvmlMemory_t memory{};
      out["memory_bytes"] =
          get_memory && get_memory(handle, &memory) == NVML_SUCCESS
              ? py::cast(memory.total)
              : py::none();
      add_properties(out, handle);
      add_nvlinks(out, handle);
      devices.append(out);
    }
    return devices;
  }

  bool peer_access(nvmlDevice_t source, nvmlDevice_t target) const {
    const auto get =
        symbol<decltype(&nvmlDeviceGetP2PStatus)>("nvmlDeviceGetP2PStatus");
    nvmlGpuP2PStatus_t read{}, write{};
    return source && target && get &&
           get(source, target, NVML_P2P_CAPS_INDEX_READ, &read) ==
               NVML_SUCCESS &&
           get(source, target, NVML_P2P_CAPS_INDEX_WRITE, &write) ==
               NVML_SUCCESS &&
           read == NVML_P2P_STATUS_OK && write == NVML_P2P_STATUS_OK;
  }

  std::string topology(nvmlDevice_t source, nvmlDevice_t target) const {
    const auto get = symbol<decltype(&nvmlDeviceGetTopologyCommonAncestor)>(
        "nvmlDeviceGetTopologyCommonAncestor");
    nvmlGpuTopologyLevel_t level{};
    if (!source || !target || !get ||
        get(source, target, &level) != NVML_SUCCESS)
      return "unknown";
    switch (level) {
      case NVML_TOPOLOGY_SINGLE:
        return "PIX";
      case NVML_TOPOLOGY_MULTIPLE:
        return "PXB";
      case NVML_TOPOLOGY_HOSTBRIDGE:
        return "PHB";
      case NVML_TOPOLOGY_NODE:
        return "NODE";
      case NVML_TOPOLOGY_SYSTEM:
        return "SYS";
      default:
        return "unknown";
    }
  }

 private:
  template <typename Function>
  Function symbol(const char* name) const {
    if (!library_) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<Function>(GetProcAddress(library_, name));
#else
    return reinterpret_cast<Function>(dlsym(library_, name));
#endif
  }
#ifdef _WIN32
  HMODULE library_ = nullptr;
#else
  void* library_ = nullptr;
#endif
  bool ready_ = false;
};
}  // namespace fhelium_runtime

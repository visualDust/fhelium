#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <intrin.h>
#include <windows.h>
#else
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#elif defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#endif

namespace fhelium_runtime {
namespace py = pybind11;
inline std::string read_line(const std::filesystem::path& path) {
  std::ifstream input(path);
  std::string line;
  std::getline(input, line);
  return line;
}
inline std::vector<int> parse_cpu_list(const std::string& text) {
  std::vector<int> cpus;
  std::stringstream input(text);
  std::string range;
  while (std::getline(input, range, ',')) {
    if (range.empty()) continue;
    const auto dash = range.find('-');
    const int first = std::stoi(range);
    const int last =
        dash == std::string::npos ? first : std::stoi(range.substr(dash + 1));
    for (int cpu = first; cpu <= last; ++cpu) cpus.push_back(cpu);
  }
  return cpus;
}
inline int read_integer(const std::filesystem::path& path, int missing = -1) {
  int value = missing;
  std::ifstream(path) >> value;
  return value;
}
inline py::dict simd_info() {
  bool avx2 = false, avx512 = false, neon = false, sve = false;
#if defined(_M_X64) || defined(_M_IX86)
  int registers[4]{};
  __cpuid(registers, 1);
  const uint64_t xcr = (registers[2] & (1 << 27)) ? _xgetbv(0) : 0;
  __cpuidex(registers, 7, 0);
  avx2 = (xcr & 6) == 6 && (registers[1] & (1 << 5));
  avx512 = (xcr & 0xe6) == 0xe6 && (registers[1] & (1 << 16));
#elif defined(__x86_64__) || defined(__i386__)
  unsigned int a = 0, b = 0, c = 0, d = 0;
  __get_cpuid(1, &a, &b, &c, &d);
  uint32_t low = 0, high = 0;
  if (c & (1u << 27))
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
  const uint64_t xcr = (static_cast<uint64_t>(high) << 32) | low;
  if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
    avx2 = (xcr & 6) == 6 && (b & (1u << 5));
    avx512 = (xcr & 0xe6) == 0xe6 && (b & (1u << 16));
  }
#elif defined(__aarch64__) && defined(__linux__)
  const auto capabilities = getauxval(AT_HWCAP);
  neon = capabilities & HWCAP_ASIMD;
  sve = capabilities & HWCAP_SVE;
#elif defined(_M_ARM64)
  neon = true;
#endif
  py::dict result;
  result["avx2"] = avx2;
  result["avx512f"] = avx512;
  result["neon"] = neon;
  result["sve"] = sve;
  return result;
}

inline py::list linux_caches(const std::vector<int>& cpus) {
  py::list result;
#ifdef __linux__
  std::set<std::string> seen;
  for (int cpu : cpus) {
    const auto root = std::filesystem::path("/sys/devices/system/cpu") /
                      ("cpu" + std::to_string(cpu)) / "cache";
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(root, error)) {
      const auto level = read_integer(entry.path() / "level");
      const auto kind = read_line(entry.path() / "type");
      const auto shared = read_line(entry.path() / "shared_cpu_list");
      const auto size = read_line(entry.path() / "size");
      if (level < 0 || size.empty() ||
          !seen.insert(std::to_string(level) + kind + shared).second)
        continue;
      uint64_t bytes = std::stoull(size);
      if (size.back() == 'K') bytes *= 1024;
      if (size.back() == 'M') bytes *= 1024 * 1024;
      py::dict cache;
      cache["level"] = level;
      cache["kind"] = kind;
      cache["capacity_bytes"] = bytes;
      cache["shared_cpu_ids"] = parse_cpu_list(shared);
      result.append(cache);
    }
  }
#endif
  return result;
}

inline std::vector<int> node_cpus(int node) {
#ifdef __linux__
  auto cpus = parse_cpu_list(
      read_line(std::filesystem::path("/sys/devices/system/node") /
                ("node" + std::to_string(node)) / "cpulist"));
  if (node == 0 && cpus.empty())
    cpus = parse_cpu_list(read_line("/sys/devices/system/cpu/online"));
  return cpus;
#elif defined(_WIN32)
  GROUP_AFFINITY affinity{};
  std::vector<int> cpus;
  if (GetNumaNodeProcessorMaskEx(static_cast<USHORT>(node), &affinity))
    for (unsigned int bit = 0; bit < sizeof(KAFFINITY) * 8; ++bit)
      if (affinity.Mask & (KAFFINITY{1} << bit))
        cpus.push_back(affinity.Group * 64 + bit);
  return cpus;
#else
  return {};
#endif
}

inline std::vector<int> available_node_cpus(int node) {
  auto cpus = node_cpus(node);
#ifdef __linux__
  const long count = sysconf(_SC_NPROCESSORS_CONF);
  const size_t bytes = CPU_ALLOC_SIZE(count);
  auto* allowed = CPU_ALLOC(count);
  if (!allowed) throw std::bad_alloc();
  if (sched_getaffinity(0, bytes, allowed) != 0) {
    CPU_FREE(allowed);
    throw std::runtime_error("Cannot query CPU affinity");
  }
  cpus.erase(std::remove_if(
                 cpus.begin(),
                 cpus.end(),
                 [&](int cpu) { return !CPU_ISSET_S(cpu, bytes, allowed); }),
             cpus.end());
  CPU_FREE(allowed);
#endif
  return cpus;
}

inline py::object pci_acs_control(const std::filesystem::path& device) {
  std::ifstream config(device / "config", std::ios::binary);
  unsigned offset = 0x100;
  for (unsigned entries = 0; offset >= 0x100 && offset <= 4092 && entries < 960;
       ++entries) {
    unsigned char bytes[4];
    config.seekg(offset);
    config.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    if (!config) return py::none();
    const uint32_t header = uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 |
                            uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
    if ((header & 0xffff) == 0x000d) {
      config.seekg(offset + 6);
      config.read(reinterpret_cast<char*>(bytes), 2);
      if (!config) return py::none();
      return py::cast(unsigned(bytes[0]) | unsigned(bytes[1]) << 8);
    }
    offset = (header >> 20) & 0xffc;
  }
  return py::none();
}

inline void add_pci_location(py::dict& device, const std::string& bus_id);

inline py::dict host_info() {
  py::dict host;
#if defined(__x86_64__) || defined(_M_X64)
  host["architecture"] = "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
  host["architecture"] = "aarch64";
#else
  host["architecture"] = py::none();
#endif
  host["model"] = py::none();
  host["simd"] = simd_info();
  py::list sockets, nodes;
#ifdef _WIN32
  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof(memory);
  host["memory_bytes"] = GlobalMemoryStatusEx(&memory)
                             ? py::cast(memory.ullTotalPhys)
                             : py::none();
  host["logical_processors"] = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#if defined(_M_X64) || defined(_M_IX86)
  alignas(int) char brand[49]{};
  for (unsigned int i = 0; i < 3; ++i)
    __cpuid(reinterpret_cast<int*>(brand + i * 16),
            static_cast<int>(0x80000002u + i));
  host["model"] = std::string(brand);
#endif
  DWORD bytes = 0;
  GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
  std::vector<unsigned char> storage(bytes);
  auto* entries = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
      storage.data());
  std::vector<std::vector<int>> core_cpus, socket_cpus;
  py::list caches;
  if (GetLogicalProcessorInformationEx(RelationAll, entries, &bytes)) {
    for (DWORD offset = 0; offset < bytes;) {
      auto* entry = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
          storage.data() + offset);
      if (entry->Relationship == RelationProcessorCore ||
          entry->Relationship == RelationProcessorPackage) {
        std::vector<int> cpus;
        for (WORD group = 0; group < entry->Processor.GroupCount; ++group) {
          const auto& mask = entry->Processor.GroupMask[group];
          for (unsigned int bit = 0; bit < sizeof(KAFFINITY) * 8; ++bit)
            if (mask.Mask & (KAFFINITY{1} << bit))
              cpus.push_back(mask.Group * 64 + bit);
        }
        (entry->Relationship == RelationProcessorCore ? core_cpus : socket_cpus)
            .push_back(cpus);
      } else if (entry->Relationship == RelationCache) {
        py::dict cache;
        cache["level"] = entry->Cache.Level;
        const char* kinds[] = {"Unified", "Instruction", "Data", "Trace"};
        cache["kind"] = kinds[entry->Cache.Type];
        cache["capacity_bytes"] = entry->Cache.CacheSize;
        std::vector<int> cpus;
        for (unsigned int bit = 0; bit < sizeof(KAFFINITY) * 8; ++bit)
          if (entry->Cache.GroupMask.Mask & (KAFFINITY{1} << bit))
            cpus.push_back(entry->Cache.GroupMask.Group * 64 + bit);
        cache["shared_cpu_ids"] = cpus;
        caches.append(cache);
      }
      offset += entry->Size;
    }
  }
  const auto count_cores = [&](const std::vector<int>& cpus) {
    int count = 0;
    for (const auto& core : core_cpus)
      if (std::any_of(core.begin(), core.end(), [&](int cpu) {
            return std::find(cpus.begin(), cpus.end(), cpu) != cpus.end();
          }))
        ++count;
    return count;
  };
  host["physical_cores"] =
      core_cpus.empty() ? py::none() : py::cast(core_cpus.size());
  for (size_t id = 0; id < socket_cpus.size(); ++id) {
    py::dict socket;
    socket["id"] = id;
    socket["cpu_ids"] = socket_cpus[id];
    socket["physical_cores"] = count_cores(socket_cpus[id]);
    sockets.append(socket);
  }
  ULONG highest = 0;
  if (GetNumaHighestNodeNumber(&highest))
    for (ULONG id = 0; id <= highest; ++id) {
      const auto cpus = node_cpus(id);
      if (cpus.empty()) continue;
      py::dict node;
      node["id"] = id;
      node["memory_bytes"] = py::none();
      node["cpu_ids"] = cpus;
      node["physical_cores"] = count_cores(cpus);
      std::vector<int> ids;
      for (size_t socket = 0; socket < socket_cpus.size(); ++socket)
        if (std::any_of(cpus.begin(), cpus.end(), [&](int cpu) {
              const auto& group = socket_cpus[socket];
              return std::find(group.begin(), group.end(), cpu) != group.end();
            }))
          ids.push_back(socket);
      node["socket_ids"] = ids;
      py::list node_caches;
      for (auto item : caches) {
        const auto shared = py::cast<std::vector<int>>(item["shared_cpu_ids"]);
        if (std::any_of(shared.begin(), shared.end(), [&](int cpu) {
              return std::find(cpus.begin(), cpus.end(), cpu) != cpus.end();
            }))
          node_caches.append(item);
      }
      node["caches"] = node_caches;
      nodes.append(node);
    }
#else
  const long pages = sysconf(_SC_PHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
  host["memory_bytes"] =
      pages > 0 && page_size > 0
          ? py::cast(static_cast<uint64_t>(pages) * page_size)
          : py::none();
  host["logical_processors"] = std::thread::hardware_concurrency();
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    const auto colon = line.find(':');
    if (line.compare(0, 10, "model name") == 0 && colon != std::string::npos) {
      host["model"] = line.substr(colon + 2);
      break;
    }
  }
  std::set<std::pair<int, int>> all_cores;
  std::map<int, std::vector<int>> socket_cpus;
  std::map<int, std::pair<int, int>> cpu_cores;
  std::error_code error;
  for (const auto& entry :
       std::filesystem::directory_iterator("/sys/devices/system/cpu", error)) {
    const std::string name = entry.path().filename().string();
    if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
        name.find_first_not_of("0123456789", 3) != std::string::npos)
      continue;
    const int package =
        read_integer(entry.path() / "topology/physical_package_id");
    const int core = read_integer(entry.path() / "topology/core_id");
    if (package >= 0 && core >= 0) {
      const int cpu = std::stoi(name.substr(3));
      all_cores.emplace(package, core);
      socket_cpus[package].push_back(cpu);
      cpu_cores[cpu] = {package, core};
    }
  }
  host["physical_cores"] =
      all_cores.empty() ? py::none() : py::cast(all_cores.size());
  for (auto& [id, cpus] : socket_cpus) {
    std::sort(cpus.begin(), cpus.end());
    std::set<int> cores;
    for (int cpu : cpus) cores.insert(cpu_cores[cpu].second);
    py::dict socket;
    socket["id"] = id;
    socket["cpu_ids"] = cpus;
    socket["physical_cores"] = cores.size();
    sockets.append(socket);
  }
  for (const auto& entry :
       std::filesystem::directory_iterator("/sys/devices/system/node", error)) {
    const auto name = entry.path().filename().string();
    if (name.compare(0, 4, "node") != 0 || name.size() == 4 ||
        name.find_first_not_of("0123456789", 4) != std::string::npos)
      continue;
    const int id = std::stoi(name.substr(4));
    const auto cpus = node_cpus(id);
    std::set<int> ids;
    std::set<std::pair<int, int>> cores;
    for (int cpu : cpus) {
      const auto found = cpu_cores.find(cpu);
      if (found != cpu_cores.end()) {
        ids.insert(found->second.first);
        cores.insert(found->second);
      }
    }
    py::dict node;
    node["id"] = id;
    node["memory_bytes"] = py::none();
    std::ifstream memory(entry.path() / "meminfo");
    while (std::getline(memory, line)) {
      const auto pos = line.find("MemTotal:");
      if (pos != std::string::npos) {
        node["memory_bytes"] = std::stoull(line.substr(pos + 9)) * 1024;
        break;
      }
    }
    node["cpu_ids"] = cpus;
    node["socket_ids"] = std::vector<int>(ids.begin(), ids.end());
    node["physical_cores"] =
        cores.empty() ? py::none() : py::cast(cores.size());
    node["caches"] = linux_caches(cpus);
    nodes.append(node);
  }
#endif
  if (nodes.empty()) {
    py::dict node;
    std::vector<int> cpus;
    for (unsigned int cpu = 0;
         cpu < py::cast<unsigned int>(host["logical_processors"]);
         ++cpu)
      cpus.push_back(cpu);
    node["id"] = 0;
    node["memory_bytes"] = host["memory_bytes"];
    node["cpu_ids"] = cpus;
    node["physical_cores"] = host["physical_cores"];
    std::vector<int> ids;
    for (auto socket : sockets) ids.push_back(py::cast<int>(socket["id"]));
    node["socket_ids"] = ids;
    node["caches"] = linux_caches(cpus);
    nodes.append(node);
  }
  py::list network;
#ifdef __linux__
  std::error_code network_error;
  for (const auto& entry :
       std::filesystem::directory_iterator("/sys/class/net", network_error)) {
    const auto endpoint =
        std::filesystem::canonical(entry.path() / "device", network_error);
    if (network_error) continue;
    py::dict nic;
    nic["name"] = entry.path().filename().string();
    const auto bus = endpoint.filename().string();
    nic["pci_bus_id"] = bus;
    add_pci_location(nic, bus);
    network.append(nic);
  }
#endif
  host["network_devices"] = network;
  host["sockets"] = sockets;
  host["numa_nodes"] = nodes;
  return host;
}

inline void add_pci_location(py::dict& device, const std::string& bus_id) {
  py::list ancestors;
  py::object numa = py::none(), iommu_group = py::none();
  py::dict acs;
#ifdef __linux__
  std::error_code error;
  const auto endpoint = std::filesystem::canonical(
      std::filesystem::path("/sys/bus/pci/devices") / bus_id, error);
  if (!error) {
    const int node = read_integer(endpoint / "numa_node");
    if (node >= 0) numa = py::cast(node);
    const auto group =
        std::filesystem::canonical(endpoint / "iommu_group", error);
    if (!error) iommu_group = py::cast(std::stoi(group.filename().string()));
    std::vector<std::string> bridges;
    for (auto parent = endpoint.parent_path();
         !parent.empty() && parent != parent.root_path();
         parent = parent.parent_path()) {
      const auto name = parent.filename().string();
      const bool bridge = name.size() == 12 && name[4] == ':' &&
                          name[7] == ':' && name[10] == '.';
      const bool root =
          name.size() == 10 && name.compare(0, 3, "pci") == 0 && name[7] == ':';
      if (bridge || root) bridges.push_back(name);
      if (bridge) acs[py::str(name)] = pci_acs_control(parent);
    }
    std::reverse(bridges.begin(), bridges.end());
    for (const auto& bridge : bridges) ancestors.append(bridge);
  }
#endif
  device["pci_ancestors"] = ancestors;
  device["numa_node"] = numa;
  device["iommu_group"] = iommu_group;
  device["pci_acs"] = acs;
}
}  // namespace fhelium_runtime

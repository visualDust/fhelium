#include "backends.h"
#include "cpu/info.h"
#include "cpu/numa_memory.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace fhelium_runtime {
namespace cpu_measure {
inline void bind_thread(int cpu) {
#ifdef _WIN32
  GROUP_AFFINITY mask{};
  mask.Group = static_cast<WORD>(cpu / 64);
  mask.Mask = KAFFINITY{1} << (cpu % 64);
  if (!SetThreadGroupAffinity(GetCurrentThread(), &mask, nullptr))
    throw std::runtime_error("CPU thread affinity failed");
#elif defined(__linux__)
  const size_t bytes = CPU_ALLOC_SIZE(cpu + 1);
  auto* mask = CPU_ALLOC(cpu + 1);
  if (!mask) throw std::bad_alloc();
  CPU_ZERO_S(bytes, mask);
  CPU_SET_S(cpu, bytes, mask);
  const int status = sched_setaffinity(0, bytes, mask);
  CPU_FREE(mask);
  if (status != 0) throw std::runtime_error("CPU thread affinity failed");
#else
  throw std::runtime_error("CPU affinity is unavailable on this platform");
#endif
}

inline double parallel_seconds(const std::vector<int>& cpus,
                               const std::function<void(size_t)>& operation) {
  std::mutex mutex;
  std::condition_variable wake;
  size_t ready = 0;
  bool start = false;
  std::exception_ptr error;
  std::vector<std::thread> workers;
  try {
    for (size_t i = 0; i < cpus.size(); ++i) {
      workers.emplace_back([&, i] {
        try {
          bind_thread(cpus[i]);
        } catch (...) {
          std::lock_guard<std::mutex> lock(mutex);
          error = std::current_exception();
        }
        {
          std::unique_lock<std::mutex> lock(mutex);
          ++ready;
          wake.notify_all();
          wake.wait(lock, [&] { return start; });
        }
        try {
          operation(i);
        } catch (...) {
          std::lock_guard<std::mutex> lock(mutex);
          error = std::current_exception();
        }
      });
    }
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      start = true;
    }
    wake.notify_all();
    for (auto& worker : workers) worker.join();
    throw;
  }
  std::unique_lock<std::mutex> lock(mutex);
  wake.wait(lock, [&] { return ready == cpus.size(); });
  const auto began = std::chrono::steady_clock::now();
  start = true;
  lock.unlock();
  wake.notify_all();
  for (auto& worker : workers) worker.join();
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - began)
          .count();
  if (error) std::rethrow_exception(error);
  return seconds;
}

inline double median_seconds(const std::vector<int>& cpus,
                             int repeats,
                             const std::function<void(size_t)>& operation) {
  parallel_seconds(cpus, operation);
  std::vector<double> samples;
  for (int repeat = 0; repeat < repeats; ++repeat)
    samples.push_back(parallel_seconds(cpus, operation));
  std::sort(samples.begin(), samples.end());
  const size_t middle = samples.size() / 2;
  return samples.size() % 2 ? samples[middle]
                            : (samples[middle - 1] + samples[middle]) / 2;
}

inline uint64_t multiply_high(uint64_t a, uint64_t b) {
#if defined(_MSC_VER) && defined(_M_X64)
  uint64_t high = 0;
  _umul128(a, b, &high);
  return high;
#elif defined(_MSC_VER) && defined(_M_ARM64)
  return __umulh(a, b);
#else
  return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}
template <typename T>
constexpr T montgomery_inverse(T q) {
  T inverse = 1;
  for (unsigned int bits = 1; bits < sizeof(T) * 8; bits *= 2)
    inverse *= T{2} - q * inverse;
  return inverse;
}
inline uint32_t montgomery(uint32_t a, uint32_t b) {
  constexpr uint32_t q = 1073741789u, inverse = montgomery_inverse(q);
  const uint64_t product = static_cast<uint64_t>(a) * b;
  const uint32_t m = static_cast<uint32_t>(product) * inverse;
  const uint32_t high = static_cast<uint32_t>(product >> 32);
  const uint32_t correction =
      static_cast<uint32_t>((static_cast<uint64_t>(m) * q) >> 32);
  return high - correction + (high < correction ? q : 0u);
}
inline uint64_t montgomery(uint64_t a, uint64_t b) {
  constexpr uint64_t q = 2305843009213693951ull,
                     inverse = montgomery_inverse(q);
  const uint64_t m = (a * b) * inverse;
  const uint64_t high = multiply_high(a, b), correction = multiply_high(m, q);
  return high - correction + (high < correction ? q : 0ull);
}
template <typename T>
inline double measure_modmul(int node,
                             const std::vector<int>& cpus,
                             int repeats,
                             size_t l1_bytes) {
  const size_t elements = std::min(size_t{1024}, l1_bytes / (3 * sizeof(T)));
  constexpr size_t passes = 1u << 14;
  constexpr uint64_t modulus =
      sizeof(T) == 4 ? 1073741789ull : 2305843009213693951ull;
  std::vector<std::unique_ptr<NumaMemory>> arrays;
  std::vector<uint64_t> sums(cpus.size());
  for (size_t worker = 0; worker < cpus.size(); ++worker) {
    arrays.push_back(
        std::make_unique<NumaMemory>(3 * elements * sizeof(T), node));
    auto* a = static_cast<T*>(arrays.back()->data());
    auto* b = a + elements;
    uint64_t seed = worker + 1;
    for (size_t i = 0; i < elements; ++i) {
      seed = seed * 6364136223846793005ull + 1;
      a[i] = static_cast<T>(seed % modulus);
      seed = seed * 6364136223846793005ull + 1;
      b[i] = static_cast<T>(1 + seed % (modulus - 1));
    }
  }
  const double seconds = median_seconds(cpus, repeats, [&](size_t worker) {
    auto* a = static_cast<T*>(arrays[worker]->data());
    const auto* b = a + elements;
    auto* c = a + 2 * elements;
    for (size_t pass = 0; pass < passes; ++pass) {
      for (size_t i = 0; i < elements; ++i) c[i] = montgomery(a[i], b[i]);
      std::swap(a, c);
    }
    uint64_t sum = 0;
    for (size_t i = 0; i < elements; ++i) sum += a[i];
    sums[worker] = sum;
  });
  volatile uint64_t observed = 0;
  for (auto sum : sums) observed = observed ^ sum;
  (void)observed;
  return static_cast<double>(elements) * passes * cpus.size() / seconds;
}

inline py::dict measure_group(int node,
                              const std::vector<int>& cpus,
                              int repeats,
                              size_t bytes,
                              size_t l1_bytes) {
  NumaMemory first(bytes, node), second(bytes, node);
  auto* source = static_cast<uint64_t*>(first.data());
  auto* destination = static_cast<uint64_t*>(second.data());
  const size_t elements = bytes / sizeof(uint64_t);
  std::vector<uint64_t> sinks(cpus.size());
  auto read = [&](size_t worker) {
    const size_t begin = elements * worker / cpus.size(),
                 end = elements * (worker + 1) / cpus.size();
    uint64_t a = 0, b = 0, c = 0, d = 0;
    size_t i = begin;
    for (; i + 3 < end; i += 4) {
      a += source[i];
      b += source[i + 1];
      c += source[i + 2];
      d += source[i + 3];
    }
    for (; i < end; ++i) a += source[i];
    sinks[worker] = a + b + c + d;
  };
  auto write = [&](size_t worker) {
    const size_t begin = elements * worker / cpus.size(),
                 end = elements * (worker + 1) / cpus.size();
    for (size_t i = begin; i < end; ++i) destination[i] = i + 1;
  };
  auto copy = [&](size_t worker) {
    const size_t begin = elements * worker / cpus.size(),
                 end = elements * (worker + 1) / cpus.size();
    std::memcpy(
        destination + begin, source + begin, (end - begin) * sizeof(uint64_t));
  };
  py::dict result;
  result["threads"] = cpus.size();
  result["read_bandwidth"] = bytes / median_seconds(cpus, repeats, read);
  result["write_bandwidth"] = bytes / median_seconds(cpus, repeats, write);
  result["copy_bandwidth"] = 2.0 * bytes / median_seconds(cpus, repeats, copy);
  result["modmul_int32"] =
      measure_modmul<uint32_t>(node, cpus, repeats, l1_bytes);
  result["modmul_int64"] =
      measure_modmul<uint64_t>(node, cpus, repeats, l1_bytes);
  // Observe every read reduction and the written destination.
  volatile uint64_t observed = 0;
  for (auto sink : sinks) observed = observed ^ sink;
  observed = observed ^ destination[elements - 1];
  (void)observed;
  return result;
}
}  // namespace cpu_measure

py::dict measure_cpu(int numa_node,
                     int repeats,
                     std::optional<int> threads,
                     std::optional<int> memory_node) {
  auto cpus = available_node_cpus(numa_node);
  if (threads && *threads < static_cast<int>(cpus.size()))
    cpus.resize(*threads);
  if (cpus.empty())
    throw std::invalid_argument("NUMA node has no available CPUs");
  // Keep the working set beyond the node's shared last-level cache.
  size_t cache_bytes = 0;
  size_t l1_bytes = std::numeric_limits<size_t>::max();
  const auto host = host_info();
  for (auto node : host["numa_nodes"]) {
    if (py::cast<int>(node["id"]) != numa_node) continue;
    for (auto cache : node["caches"]) {
      const int level = py::cast<int>(cache["level"]);
      const auto kind = py::cast<std::string>(cache["kind"]);
      const size_t capacity = py::cast<size_t>(cache["capacity_bytes"]);
      if (level == 3) cache_bytes += capacity;
      if (level == 1 && (kind == "Data" || kind == "Unified"))
        l1_bytes = std::min(l1_bytes, capacity);
    }
  }
  const size_t bytes = std::max(size_t{256} << 20, cache_bytes * 4);
  py::dict result;
  result["single_core"] =
      cpu_measure::measure_group(memory_node.value_or(numa_node),
                                 {cpus.front()},
                                 repeats,
                                 bytes,
                                 l1_bytes);
  result["all_cores"] = cpu_measure::measure_group(
      memory_node.value_or(numa_node), cpus, repeats, bytes, l1_bytes);
  return result;
}
}  // namespace fhelium_runtime

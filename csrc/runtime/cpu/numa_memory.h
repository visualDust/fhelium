#pragma once

#include <cstddef>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
#ifdef __linux__
#include <linux/mempolicy.h>
#endif
#endif

namespace fhelium_runtime {
class NumaMemory {
 public:
  NumaMemory(size_t bytes, std::optional<int> node) : bytes_(bytes) {
#ifdef _WIN32
    data_ = node
                ? VirtualAllocExNuma(GetCurrentProcess(),
                                     nullptr,
                                     bytes,
                                     MEM_RESERVE | MEM_COMMIT,
                                     PAGE_READWRITE,
                                     *node)
                : VirtualAlloc(
                      nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!data_) throw std::runtime_error("NUMA host allocation failed");
#else
    data_ = mmap(nullptr,
                 bytes,
                 PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS,
                 -1,
                 0);
    if (data_ == MAP_FAILED) {
      data_ = nullptr;
      throw std::runtime_error("host mmap failed: " +
                               std::string(std::strerror(errno)));
    }
#ifdef __linux__
    if (node) {
      constexpr size_t word_bits = sizeof(unsigned long) * 8;
      // The Linux syscall consumes maxnode - 1 bitmap bits.
      const unsigned long maxnode = static_cast<unsigned long>(*node) + 2;
      std::vector<unsigned long> mask((maxnode + word_bits - 1) / word_bits, 0);
      mask[*node / word_bits] |= 1ul << (*node % word_bits);
      if (syscall(
              SYS_mbind, data_, bytes, MPOL_BIND, mask.data(), maxnode, 0) !=
          0) {
        const std::string message = std::strerror(errno);
        munmap(data_, bytes);
        data_ = nullptr;
        throw std::runtime_error("NUMA memory binding failed: " + message);
      }
    }
#else
    if (node) {
      munmap(data_, bytes);
      data_ = nullptr;
      throw std::runtime_error(
          "NUMA allocation is unavailable on this platform");
    }
#endif
#endif
    // Fault pages after applying the policy, before registering with the GPU
    // runtime.
    std::memset(data_, 0, bytes_);
  }
  ~NumaMemory() {
#ifdef _WIN32
    if (data_) VirtualFree(data_, 0, MEM_RELEASE);
#else
    if (data_) munmap(data_, bytes_);
#endif
  }
  NumaMemory(const NumaMemory&) = delete;
  NumaMemory& operator=(const NumaMemory&) = delete;
  void* data() const { return data_; }

 private:
  void* data_ = nullptr;
  size_t bytes_;
};
}  // namespace fhelium_runtime

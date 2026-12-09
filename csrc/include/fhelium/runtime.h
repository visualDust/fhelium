#pragma once

#include <cstdint>

#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace fhelium::runtime {
// Return the NUMA node of the page containing address, or -1 when unavailable.
inline int host_numa_node(const void* address) {
#ifdef __linux__
  const long page_size = sysconf(_SC_PAGESIZE);
  if (!address || page_size <= 0) return -1;
  const auto value = reinterpret_cast<uintptr_t>(address);
  void* page = reinterpret_cast<void*>(
      value - value % static_cast<uintptr_t>(page_size));
  int status = -1;
  if (syscall(SYS_move_pages, 0, 1ul, &page, nullptr, &status, 0) != 0)
    return -1;
  return status >= 0 ? status : -1;
#else
  (void)address;
  return -1;
#endif
}
}  // namespace fhelium::runtime

// Launch descriptions read CUDA graphs; other builds report that they are
// unavailable.
#if !defined(FHELIUM_WITH_CUDA)

#include <c10/util/Exception.h>

#include "describe_capture.h"

namespace fhelium::exec::detail {

std::vector<uint64_t> capture_dependencies() { return {}; }

int64_t captured_nodes() { return 0; }

void begin_allocations() {}
std::vector<int64_t> end_allocations() { return {}; }
int64_t allocation_count() { return 0; }

void capture_copy(void*, const void*, int64_t, int64_t) {
  TORCH_CHECK(false, "Launch descriptions require a CUDA build");
}

GraphNodes graph_nodes(uint64_t) {
  TORCH_CHECK(false, "Launch descriptions require a CUDA build");
}
std::string host_kernel_name(const void*) {
  TORCH_CHECK(false, "Launch descriptions require a CUDA build");
}
KernelAttributes kernel_attributes(const void*) {
  TORCH_CHECK(false, "Launch descriptions require a CUDA build");
}
std::string demangle(const std::string& name) { return name; }

}  // namespace fhelium::exec::detail

#endif

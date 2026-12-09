#pragma once

// Offsets of buffers in one memory region by lifetime. Runner schedule
// planning places arena buffers with it, and work graphs of compiler IR place
// their values with it. It depends only on the C++ standard library.

#include "mlir-c/Support.h"

#include <cstdint>
#include <vector>

namespace fhelium::cost {

// Offsets of buffers in one region. Buffer i of `sizes[i]` bytes holds its
// storage over positions [first[i], last[i]] of `positions`; buffers are
// placed largest first, earlier first among equal sizes and in index order
// among equal first positions, each at the lowest multiple of `alignment`
// past the ends of the placed buffers whose intervals intersect its own and
// that it would overlap.
MLIR_CAPI_EXPORTED std::vector<int64_t> place(const std::vector<int64_t>& sizes,
                                              const std::vector<int64_t>& first,
                                              const std::vector<int64_t>& last,
                                              int64_t positions,
                                              int64_t alignment);

}  // namespace fhelium::cost

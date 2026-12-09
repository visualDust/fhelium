#pragma once

#include <ATen/core/Tensor.h>
#include <fhelium/operation_tables.h>

namespace fhelium::rns {

// Gather the dropped rows, applying the restoration multiplier when present.
void rescale_gather(const at::Tensor& source,
                    const RescaleTables& tables,
                    at::Tensor& dropped);
// Add the restored rows selected by keep_positions times D^-1 to `out`.
// Coefficient-domain outputs are reduced to their standard representatives.
void rescale_finish(const at::Tensor& source,
                    const RescaleTables& tables,
                    bool coefficient,
                    at::Tensor& out);

namespace cpu {
decltype(rescale_gather) rescale_gather;
decltype(rescale_finish) rescale_finish;
}  // namespace cpu
namespace gpu {
decltype(rescale_gather) rescale_gather;
decltype(rescale_finish) rescale_finish;
}  // namespace gpu

C10_HOST_DEVICE inline int64_t rescale_source_row(
    const int64_t* keep_positions,
    const int64_t* target_positions,
    int64_t kept,
    int64_t row) {
  if (!kept) return -1;
  if (!target_positions) return keep_positions[row];
  for (int64_t k = 0; k < kept; ++k)
    if (target_positions[k] == row) return keep_positions[k];
  return -1;
}
}  // namespace fhelium::rns

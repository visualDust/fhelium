#pragma once

#include <ATen/core/Tensor.h>
#include <fhelium/operation_tables.h>

namespace fhelium::ntt {

// An indexed addend for a forward transform's last store. Each source_rows[k]
// contributes to target_rows[k], or to k when target_rows is undefined.
// source_multiplier optionally scales the source and reduces it to [0, q)
// before the per-target-row multiplier; both multipliers are Montgomery.
struct IndexedAddScaled {
  at::Tensor source;
  at::Tensor source_rows;
  at::Tensor target_rows;
  at::Tensor source_multiplier;
  at::Tensor multiplier;
};

using ForwardWriteback = void (*)(at::Tensor&,
                                  const NttTables&,
                                  const at::Tensor&,
                                  const IndexedAddScaled&);

namespace gpu {
void forward_compact_writeback(at::Tensor& correction,
                               const NttTables& forward,
                               const at::Tensor& parameters,
                               const IndexedAddScaled& addend);
}
}  // namespace fhelium::ntt

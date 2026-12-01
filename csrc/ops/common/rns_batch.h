#pragma once

#include "overlap.h"
#include "rns_broadcast.h"

#include <ATen/MemoryOverlap.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <optional>
#include <vector>

// Public dense RNS operands use [..., limb, coefficient] layout. Native
// implementations flatten only the homogeneous batch prefix into a
// metadata-only [batch, limb, coefficient] view. Tensor::view rejects layouts
// that cannot be collapsed without copying; callers must make any required
// repacking visible to the caller.
inline torch::Tensor view_rns_batch_3d(const torch::Tensor& tensor,
                                       const char* name) {
  TORCH_CHECK(tensor.dim() >= 2,
              name,
              " must have [..., limb, coefficient] layout; got rank ",
              tensor.dim());
  TORCH_CHECK(tensor.size(-2) > 0, name, " must contain at least one RNS limb");
  TORCH_CHECK(
      tensor.size(-1) > 0, name, " must contain at least one coefficient");
  for (int64_t axis = 0; axis < tensor.dim() - 2; ++axis) {
    TORCH_CHECK(
        tensor.size(axis) > 0, name, " batch dimensions must be nonzero");
  }
  return tensor.view({-1, tensor.size(-2), tensor.size(-1)});
}

namespace fhelium::detail {

// Batch axes are [leading, dim - 2) of a [..., limb, coefficient] operand;
// axes before `leading` belong to the operation, such as ciphertext
// components. Undefined Tensors and empty lists take no part.

inline int64_t rns_batch_rank(const at::Tensor& tensor, int64_t leading) {
  return tensor.defined() ? std::max<int64_t>(tensor.dim() - 2 - leading, 0)
                          : 0;
}

inline int64_t rns_batch_numel(const at::Tensor& tensor, int64_t leading) {
  int64_t numel = 1;
  for (int64_t axis = leading; axis < leading + rns_batch_rank(tensor, leading);
       ++axis)
    numel *= tensor.size(axis);
  return numel;
}

// Whether the batch axes merge into one strided axis, the layout that
// `view_rns_batch_3d` accepts.
inline bool rns_batch_collapses(const at::Tensor& tensor, int64_t leading) {
  int64_t extent = 0;
  for (int64_t axis = leading + rns_batch_rank(tensor, leading) - 1;
       axis >= leading;
       --axis) {
    if (tensor.size(axis) == 1) continue;
    if (extent != 0 && tensor.stride(axis) != extent) return false;
    extent = tensor.stride(axis) * tensor.size(axis);
  }
  return true;
}

inline bool rns_batch_collapses(const std::optional<at::Tensor>& tensor,
                                int64_t leading) {
  return !tensor.has_value() || rns_batch_collapses(*tensor, leading);
}

inline bool rns_batch_collapses(at::TensorList tensors, int64_t leading) {
  return std::all_of(tensors.begin(), tensors.end(), [&](const auto& tensor) {
    return rns_batch_collapses(tensor, leading);
  });
}

// The batch shape with the most elements among the operands, preferring more
// batch axes among equal element counts.
inline void widen_rns_batch(std::vector<int64_t>& shape,
                            int64_t& numel,
                            const at::Tensor& tensor,
                            int64_t leading) {
  const int64_t candidate = rns_batch_numel(tensor, leading);
  const auto rank = static_cast<size_t>(rns_batch_rank(tensor, leading));
  if (candidate < numel || (candidate == numel && rank <= shape.size())) return;
  numel = candidate;
  const auto sizes = tensor.sizes();
  shape.assign(sizes.begin() + leading,
               sizes.begin() + leading + rns_batch_rank(tensor, leading));
}

inline void widen_rns_batch(std::vector<int64_t>& shape,
                            int64_t& numel,
                            const std::optional<at::Tensor>& tensor,
                            int64_t leading) {
  if (tensor.has_value()) widen_rns_batch(shape, numel, *tensor, leading);
}

inline void widen_rns_batch(std::vector<int64_t>& shape,
                            int64_t& numel,
                            at::TensorList tensors,
                            int64_t leading) {
  for (const auto& tensor : tensors)
    widen_rns_batch(shape, numel, tensor, leading);
}

// Element `index` of the first batch axis of `shape`. An operand with one
// batch element broadcasts unchanged; an operand with the same element count
// in a different batch shape is first viewed in `shape`, as the flattened
// [batch, limb, coefficient] pairing implies.
inline at::Tensor select_rns_batch(const at::Tensor& tensor,
                                   int64_t leading,
                                   c10::IntArrayRef shape,
                                   int64_t index) {
  if (!tensor.defined() || rns_batch_numel(tensor, leading) == 1) return tensor;
  const auto sizes = tensor.sizes();
  const auto batch = sizes.slice(leading, rns_batch_rank(tensor, leading));
  if (batch == shape) return tensor.select(leading, index);
  std::vector<int64_t> viewed(sizes.begin(), sizes.begin() + leading);
  viewed.insert(viewed.end(), shape.begin(), shape.end());
  viewed.insert(viewed.end(), sizes.end() - 2, sizes.end());
  return tensor.view(viewed).select(leading, index);
}

inline std::optional<at::Tensor> select_rns_batch(
    const std::optional<at::Tensor>& tensor,
    int64_t leading,
    c10::IntArrayRef shape,
    int64_t index) {
  if (!tensor.has_value()) return tensor;
  return select_rns_batch(*tensor, leading, shape, index);
}

inline std::vector<at::Tensor> select_rns_batch(at::TensorList tensors,
                                                int64_t leading,
                                                c10::IntArrayRef shape,
                                                int64_t index) {
  std::vector<at::Tensor> selected;
  selected.reserve(tensors.size());
  for (const auto& tensor : tensors)
    selected.push_back(select_rns_batch(tensor, leading, shape, index));
  return selected;
}

// Calls `body(operands...)` once when the batch axes of every operand merge
// into one strided axis, which native implementations address as
// [batch, limb, coefficient] rows. Otherwise, such as for a batch slice of a
// component-major ciphertext, it iterates the first batch axis and recurses
// on the selected views, so implementations receive the caller's strides
// without a copy. Operands are Tensors, optional Tensors or Tensor lists that
// share one batch shape or broadcast a single batch element; `leading` axes
// precede the batch axes.
template <int64_t leading = 0, typename Body, typename... Operands>
void for_each_rns_batch_block(Body&& body, Operands... operands) {
  if ((rns_batch_collapses(operands, leading) && ...)) {
    body(operands...);
    return;
  }
  std::vector<int64_t> shape;
  int64_t numel = 1;
  (widen_rns_batch(shape, numel, operands, leading), ...);
  for (int64_t index = 0; index < shape.front(); ++index)
    for_each_rns_batch_block<leading>(
        body, select_rns_batch(operands, leading, shape, index)...);
}

}  // namespace fhelium::detail

// Validate caller-owned RNS output storage and collapse its batch prefix.
inline torch::Tensor view_rns_output_3d(const torch::Tensor& out,
                                        const torch::Tensor& reference,
                                        const int64_t limb_count,
                                        at::TensorList read_only,
                                        const char* operation) {
  TORCH_CHECK(out.device() == reference.device(),
              operation,
              " requires out on the operand device");
  TORCH_CHECK(out.scalar_type() == reference.scalar_type(),
              operation,
              " requires out with the operand dtype");
  TORCH_CHECK(out.dim() == reference.dim(),
              operation,
              " output rank must match the operand");
  for (int64_t axis = 0; axis < out.dim(); ++axis) {
    const int64_t expected =
        axis == out.dim() - 2 ? limb_count : reference.size(axis);
    TORCH_CHECK(out.size(axis) == expected,
                operation,
                " output shape mismatch at axis ",
                axis);
  }
  auto rows = view_rns_batch_3d(out, "out");
  // Sorted strides prove disjoint writes for dense and padded row layouts,
  // including sliced limb intervals whose overlap status is otherwise unknown.
  std::array<int64_t, 3> axes{0, 1, 2};
  std::sort(axes.begin(), axes.end(), [&](int64_t a, int64_t b) {
    return rows.stride(a) < rows.stride(b);
  });
  int64_t span = 1;
  for (const int64_t axis : axes) {
    if (rows.size(axis) <= 1) continue;
    TORCH_CHECK(rows.stride(axis) >= span,
                operation,
                " requires out with non-overlapping strides");
    span += (rows.size(axis) - 1) * rows.stride(axis);
  }
  for (const auto& input : read_only) {
    TORCH_CHECK(fhelium::detail::storage_disjoint(out, input),
                operation,
                " requires out disjoint from inputs and tables");
  }
  return rows;
}

inline torch::Tensor view_coefficient_batch_2d(const torch::Tensor& tensor,
                                               const char* name) {
  TORCH_CHECK(tensor.dim() >= 1,
              name,
              " must have [..., coefficient] layout; got rank ",
              tensor.dim());
  TORCH_CHECK(
      tensor.size(-1) > 0, name, " must contain at least one coefficient");
  for (int64_t axis = 0; axis < tensor.dim() - 1; ++axis) {
    TORCH_CHECK(
        tensor.size(axis) > 0, name, " batch dimensions must be nonzero");
  }
  return tensor.view({-1, tensor.size(-1)});
}

inline void check_rns_binary_3d(const torch::Tensor& lhs,
                                const torch::Tensor& rhs,
                                const char* operation,
                                bool allow_rhs_singleton_batch) {
  TORCH_CHECK(lhs.device() == rhs.device(),
              operation,
              " requires operands on the same device; got ",
              lhs.device(),
              " and ",
              rhs.device());
  TORCH_CHECK(lhs.dim() == 3 && rhs.dim() == 3,
              operation,
              " requires [batch, limb, coefficient] operands");
  TORCH_CHECK(lhs.size(1) == rhs.size(1),
              operation,
              " operand limb counts differ: ",
              lhs.size(1),
              " vs ",
              rhs.size(1));
  TORCH_CHECK(lhs.size(2) == rhs.size(2),
              operation,
              " operand coefficient counts differ: ",
              lhs.size(2),
              " vs ",
              rhs.size(2));
  TORCH_CHECK(rhs.size(0) == lhs.size(0) ||
                  (allow_rhs_singleton_batch && rhs.size(0) == 1),
              operation,
              " operand batch counts differ: ",
              lhs.size(0),
              " vs ",
              rhs.size(0));
}

inline void check_rns_parameter_rows(const torch::Tensor& operand,
                                     const torch::Tensor& rns_params,
                                     const char* operation) {
  TORCH_CHECK(operand.device() == rns_params.device(),
              operation,
              " requires RNS parameters on the operand device; got ",
              operand.device(),
              " and ",
              rns_params.device());
  TORCH_CHECK(rns_params.dim() == 2,
              operation,
              " requires [parameter, limb] RNS parameters");
  TORCH_CHECK(operand.dim() == 3,
              operation,
              " requires a [batch, limb, coefficient] operand");
  TORCH_CHECK(operand.size(1) == rns_params.size(1),
              operation,
              " operand and parameter limb counts differ: ",
              operand.size(1),
              " vs ",
              rns_params.size(1));
}

inline void check_mutable_rns_output(const torch::Tensor& out,
                                     const torch::Tensor& read_only_operand,
                                     const torch::Tensor& rns_params) {
  // Parallel native kernels require every logical output element to own a
  // distinct storage location. The in-place schema permits out to alias its
  // lhs input, but read-only operands and parameter tables must remain
  // independent of the storage being mutated.
  at::assert_no_internal_overlap(out);
  at::assert_no_overlap(out, read_only_operand);
  at::assert_no_overlap(out, rns_params);
}

inline void check_rns_row_vector(const torch::Tensor& values,
                                 int64_t limb_count,
                                 const char* operation,
                                 const char* name) {
  TORCH_CHECK(values.dim() == 1,
              operation,
              " requires ",
              name,
              " to be a rank-one limb vector");
  TORCH_CHECK(values.size(0) == limb_count,
              operation,
              " ",
              name,
              " count must match limbs: ",
              values.size(0),
              " vs ",
              limb_count);
}

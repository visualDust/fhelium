#pragma once

#include <ATen/core/TensorAccessor.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FHELIUM_RNS_HOST_DEVICE __host__ __device__
#else
#define FHELIUM_RNS_HOST_DEVICE
#endif

// Batch broadcasting of two-operand RNS operations.
//
// An RNS operand is [*prefix, *batch, limb, coefficient]. Batch shapes
// broadcast as in torch.broadcast_shapes: right-aligned, with missing or
// size-one axes repeating. The prefix (such as ciphertext components), limbs
// and coefficients do not broadcast. Shared entry points expand the operands
// to the result batch shape as metadata-only views, and native kernels address
// every operand through `RnsRows`, which maps a flattened batch index to a
// storage offset; a repeated axis has stride zero, so no operand is copied.

namespace fhelium::detail {

// Batch axes [leading, dim - 2) of an RNS operand.
inline c10::IntArrayRef rns_batch_shape(const at::Tensor& tensor,
                                        int64_t leading) {
  TORCH_CHECK_VALUE(tensor.dim() >= leading + 2,
                    "RNS operands require [..., limb, coefficient] axes after ",
                    leading,
                    " leading axes; got shape ",
                    tensor.sizes());
  return tensor.sizes().slice(leading, tensor.dim() - 2 - leading);
}

inline std::vector<int64_t> broadcast_rns_batch(c10::IntArrayRef lhs,
                                                c10::IntArrayRef rhs,
                                                const char* operation) {
  const size_t rank = std::max(lhs.size(), rhs.size());
  std::vector<int64_t> shape(rank);
  for (size_t axis = 0; axis < rank; ++axis) {
    const size_t from_end = rank - axis;
    const int64_t left =
        from_end <= lhs.size() ? lhs[lhs.size() - from_end] : 1;
    const int64_t right =
        from_end <= rhs.size() ? rhs[rhs.size() - from_end] : 1;
    TORCH_CHECK(left == right || left == 1 || right == 1,
                operation,
                " batch shapes ",
                lhs,
                " and ",
                rhs,
                " do not broadcast");
    shape[axis] = left == 1 ? right : left;
  }
  return shape;
}

// Broadcast batch shape of two operands whose batch axes follow
// `lhs_leading` and `rhs_leading` operation axes.
inline std::vector<int64_t> broadcast_rns_batch(const at::Tensor& lhs,
                                                int64_t lhs_leading,
                                                const at::Tensor& rhs,
                                                int64_t rhs_leading,
                                                const char* operation) {
  return broadcast_rns_batch(rns_batch_shape(lhs, lhs_leading),
                             rns_batch_shape(rhs, rhs_leading),
                             operation);
}

// Shape [*tensor prefix, *batch, tensor limbs, tensor final extent].
inline std::vector<int64_t> rns_shape_with_batch(const at::Tensor& tensor,
                                                 int64_t leading,
                                                 c10::IntArrayRef batch) {
  std::vector<int64_t> shape(tensor.sizes().begin(),
                             tensor.sizes().begin() + leading);
  shape.insert(shape.end(), batch.begin(), batch.end());
  shape.push_back(tensor.size(-2));
  shape.push_back(tensor.size(-1));
  return shape;
}

// Metadata-only view of `tensor` with batch shape `batch`, which the
// operand's batch shape broadcasts to.
inline at::Tensor expand_rns_batch(const at::Tensor& tensor,
                                   int64_t leading,
                                   c10::IntArrayRef batch) {
  auto view = tensor;
  const auto rank = static_cast<int64_t>(batch.size());
  for (int64_t axis = rns_batch_shape(tensor, leading).size(); axis < rank;
       ++axis)
    view = view.unsqueeze(leading);
  return view.expand(rns_shape_with_batch(tensor, leading, batch));
}

constexpr int kMaxRnsBatchAxes = 16;

// Storage offset of flattened batch element `batch`: the sum over stored axes
// of ((batch / inner) % size) * stride. Axes of size one or stride zero do not
// contribute, and adjacent axes that address contiguous blocks merge, so
// [G, B] repeating [G, 1] stores one axis and evaluates (batch / B) * stride.
// A unit `inner` needs no division, and the outermost stored axis needs no
// modulo unless repeated axes lie outside it (`outer_repeats`).
template <typename index_t>
struct RnsBatchOffsets {
  int rank = 0;
  bool outer_repeats = false;
  index_t inner[kMaxRnsBatchAxes]{};
  index_t size[kMaxRnsBatchAxes]{};
  index_t stride[kMaxRnsBatchAxes]{};

  FHELIUM_RNS_HOST_DEVICE index_t operator()(index_t batch) const {
    index_t offset = 0;
    // Constant indices keep the axis arrays in parameter space on devices.
#pragma unroll
    for (int axis = 0; axis < kMaxRnsBatchAxes; ++axis) {
      if (axis >= rank) break;
      index_t position = inner[axis] == 1 ? batch : batch / inner[axis];
      if (axis + 1 < rank || outer_repeats) position %= size[axis];
      offset += position * stride[axis];
    }
    return offset;
  }
};

// Collapsed batches with no periodic repetition have one affine offset.
template <typename index_t>
struct RnsAffineBatchOffsets {
  index_t stride = 0;

  FHELIUM_RNS_HOST_DEVICE index_t operator()(index_t batch) const {
    return batch * stride;
  }
};

// Device view of RnsRows with 32-bit indices: `rows[batch][limb][index]`.
template <typename scalar_t, typename offsets_t = RnsBatchOffsets<int32_t>>
struct RnsRowsAccessor32 {
  scalar_t* data;
  offsets_t offsets;
  int32_t sizes[3];
  int32_t strides[2];

  FHELIUM_RNS_HOST_DEVICE int32_t size(int axis) const { return sizes[axis]; }
  FHELIUM_RNS_HOST_DEVICE
  at::TensorAccessor<scalar_t, 2, at::DefaultPtrTraits, int32_t> operator[](
      int32_t batch) const {
    return at::TensorAccessor<scalar_t, 2, at::DefaultPtrTraits, int32_t>(
        data + offsets(batch), sizes + 1, strides);
  }
};

// [batch, limb, index] addressing of an RNS operand whose batch axes have
// arbitrary strides, including zero strides from expand_rns_batch.
struct RnsRows {
  at::Tensor tensor;
  int64_t batch_count = 1;
  RnsBatchOffsets<int64_t> offsets;

  int64_t size(int64_t axis) const {
    return axis == 0 ? batch_count : tensor.size(axis - 3);
  }
  // Limb (1) and final-axis (2) strides.
  int64_t stride(int64_t axis) const { return tensor.stride(axis - 3); }
  int64_t batch_offset(int64_t batch) const { return offsets(batch); }
  at::Device device() const { return tensor.device(); }
  at::ScalarType scalar_type() const { return tensor.scalar_type(); }
  template <typename scalar_t>
  scalar_t* data() const {
    return tensor.data_ptr<scalar_t>();
  }

  bool has_affine_batch() const {
    return offsets.rank == 0 || (offsets.rank == 1 && offsets.inner[0] == 1 &&
                                 !offsets.outer_repeats);
  }

  template <typename scalar_t, typename offsets_t = RnsBatchOffsets<int32_t>>
  RnsRowsAccessor32<scalar_t, offsets_t> accessor32() const {
    constexpr int64_t limit = std::numeric_limits<int32_t>::max();
    int64_t extent = 0;
    for (int64_t axis = 0; axis < tensor.dim(); ++axis)
      extent += (tensor.size(axis) - 1) * tensor.stride(axis);
    TORCH_CHECK(batch_count * size(1) * size(2) <= limit && extent <= limit,
                "RNS operand exceeds 32-bit indexing");
    RnsRowsAccessor32<scalar_t, offsets_t> view{};
    view.data = tensor.data_ptr<scalar_t>();
    if constexpr (std::is_same_v<offsets_t, RnsAffineBatchOffsets<int32_t>>) {
      view.offsets.stride =
          offsets.rank == 0 ? 0 : static_cast<int32_t>(offsets.stride[0]);
    } else {
      view.offsets.rank = offsets.rank;
      view.offsets.outer_repeats = offsets.outer_repeats;
      for (int axis = 0; axis < offsets.rank; ++axis) {
        view.offsets.inner[axis] = static_cast<int32_t>(offsets.inner[axis]);
        view.offsets.size[axis] = static_cast<int32_t>(offsets.size[axis]);
        view.offsets.stride[axis] = static_cast<int32_t>(offsets.stride[axis]);
      }
    }
    for (int axis = 0; axis < 3; ++axis)
      view.sizes[axis] = static_cast<int32_t>(size(axis));
    view.strides[0] = static_cast<int32_t>(stride(1));
    view.strides[1] = static_cast<int32_t>(stride(2));
    return view;
  }
};

// Keep one arithmetic kernel with two addressing specializations. Mixed or
// periodic layouts retain the general mapping for every operand of the launch.
template <typename scalar_t, typename Launch, typename... Rows>
void dispatch_rns_rows32(Launch&& launch, const Rows&... rows) {
  if ((rows.has_affine_batch() && ...)) {
    std::forward<Launch>(launch)(
        rows.template accessor32<scalar_t,
                                 RnsAffineBatchOffsets<int32_t>>()...);
  } else {
    std::forward<Launch>(launch)(rows.template accessor32<scalar_t>()...);
  }
}

inline RnsRows view_rns_rows(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.dim() >= 2,
              name,
              " must have [..., limb, coefficient] layout; got rank ",
              tensor.dim());
  TORCH_CHECK(tensor.size(-2) > 0, name, " must contain at least one RNS limb");
  TORCH_CHECK(
      tensor.size(-1) > 0, name, " must contain at least one coefficient");
  RnsRows rows{tensor};
  auto& offsets = rows.offsets;
  for (int64_t axis = tensor.dim() - 3; axis >= 0; --axis) {
    const int64_t size = tensor.size(axis);
    const int64_t stride = tensor.stride(axis);
    TORCH_CHECK(size > 0, name, " batch dimensions must be nonzero");
    if (size > 1 && stride != 0) {
      const int last = offsets.rank - 1;
      if (last >= 0 &&
          offsets.inner[last] * offsets.size[last] == rows.batch_count &&
          offsets.stride[last] * offsets.size[last] == stride) {
        offsets.size[last] *= size;
      } else {
        TORCH_CHECK(offsets.rank < kMaxRnsBatchAxes,
                    name,
                    " batch layout needs more than ",
                    kMaxRnsBatchAxes,
                    " strided axes");
        offsets.inner[offsets.rank] = rows.batch_count;
        offsets.size[offsets.rank] = size;
        offsets.stride[offsets.rank] = stride;
        ++offsets.rank;
      }
    }
    rows.batch_count *= size;
  }
  const int last = offsets.rank - 1;
  offsets.outer_repeats =
      last >= 0 && offsets.inner[last] * offsets.size[last] != rows.batch_count;
  return rows;
}

// Two operands of one batch, limb count and device; `compressed` permits a
// power-of-two rhs final extent dividing the lhs extent.
inline void check_rns_rows_binary(const RnsRows& lhs,
                                  const RnsRows& rhs,
                                  const char* operation,
                                  bool compressed = false) {
  TORCH_CHECK(lhs.device() == rhs.device(),
              operation,
              " requires operands on the same device; got ",
              lhs.device(),
              " and ",
              rhs.device());
  TORCH_CHECK(lhs.scalar_type() == rhs.scalar_type(),
              operation,
              " operand dtypes differ: ",
              lhs.scalar_type(),
              " vs ",
              rhs.scalar_type());
  TORCH_CHECK(lhs.size(0) == rhs.size(0),
              operation,
              " operand batch counts differ: ",
              lhs.size(0),
              " vs ",
              rhs.size(0));
  TORCH_CHECK(lhs.size(1) == rhs.size(1),
              operation,
              " operand limb counts differ: ",
              lhs.size(1),
              " vs ",
              rhs.size(1));
  const int64_t ring = lhs.size(2);
  const int64_t extent = rhs.size(2);
  if (!compressed) {
    TORCH_CHECK(extent == ring,
                operation,
                " operand coefficient counts differ: ",
                ring,
                " vs ",
                extent);
    return;
  }
  TORCH_CHECK(
      (ring & (ring - 1)) == 0 && extent < ring && (extent & (extent - 1)) == 0,
      operation,
      " requires a power-of-two compressed extent below the "
      "power-of-two ring dimension; got ",
      extent,
      " and ",
      ring);
}

inline void check_rns_rows_parameters(const RnsRows& operand,
                                      const at::Tensor& rns_params,
                                      const char* operation) {
  TORCH_CHECK(operand.device() == rns_params.device(),
              operation,
              " requires RNS parameters on the operand device");
  TORCH_CHECK(rns_params.dim() == 2 && rns_params.size(1) == operand.size(1),
              operation,
              " requires [parameter, limb] RNS parameters for ",
              operand.size(1),
              " limbs");
}

}  // namespace fhelium::detail

using fhelium::detail::check_rns_rows_binary;
using fhelium::detail::check_rns_rows_parameters;
using fhelium::detail::dispatch_rns_rows32;
using fhelium::detail::RnsRows;
using fhelium::detail::RnsRowsAccessor32;
using fhelium::detail::view_rns_rows;

#undef FHELIUM_RNS_HOST_DEVICE

#include "rns_standard_arithmetic_cuda.h"

#include "../../common/cuda/kernel_support.cuh"
#include "../../common/montgomery.hpp"
#include "../../common/rns_batch.h"
#include "../../common/rns_parameters.h"

namespace {

enum class StandardBinaryOperation : int { kAdd, kSubtract, kNegate };

template <typename scalar_t,
          StandardBinaryOperation operation,
          typename offsets_t>
__global__ void rns_standard_binary_kernel(
    RnsRowsAccessor32<scalar_t, offsets_t> out,
    const RnsRowsAccessor32<scalar_t, offsets_t> lhs,
    const RnsRowsAccessor32<scalar_t, offsets_t> rhs,
    const CudaTensorAccessor32<scalar_t, 2> params) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= lhs.size(2)) return;

  const scalar_t twice_modulus = params[RNS_PARAM_TWICE_MODULUS][row];
  scalar_t value;
  if constexpr (operation == StandardBinaryOperation::kAdd) {
    value = add_lazy_residues(lhs[batch][row][coefficient],
                              rhs[batch][row][coefficient],
                              twice_modulus);
  } else if constexpr (operation == StandardBinaryOperation::kSubtract) {
    value = sub_lazy_residues(lhs[batch][row][coefficient],
                              rhs[batch][row][coefficient],
                              twice_modulus);
  } else {
    value = sub_lazy_residues(
        scalar_t(0), lhs[batch][row][coefficient], twice_modulus);
  }
  out[batch][row][coefficient] = reduce_lazy_residue(value, twice_modulus);
}

template <typename scalar_t, StandardBinaryOperation operation>
void launch_standard_binary(const RnsRows& out,
                            const RnsRows& lhs,
                            const RnsRows& rhs,
                            const torch::Tensor params) {
  const int device = lhs.device().index();
  fhelium::gpu::set_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{lhs.size(0), lhs.size(1), lhs.size(2)};
  dispatch_rns_rows32<scalar_t>(
      [&](auto out_view, auto lhs_view, auto rhs_view) {
        fhelium_launch(
            rns_standard_binary_kernel<scalar_t,
                                       operation,
                                       decltype(out_view.offsets)>,
            fhelium::work::tiled(planes),
            stream,
            [&](fhelium::describe::Work& work) {
              using fhelium::work::Mode;
              using fhelium::work::Role;
              if constexpr (operation == StandardBinaryOperation::kNegate) {
                const fhelium::describe::Operands operands{
                    lhs.tensor, params, out.tensor};
                work.add(fhelium::work::elementwise(
                             planes,
                             sizeof(scalar_t),
                             0,
                             3,
                             {{Role::ciphertext, Mode::read},
                              {Role::table, Mode::read},
                              {Role::ciphertext, Mode::write}},
                             operands.bytes()),
                         operands);
              } else {
                const fhelium::describe::Operands operands{
                    lhs.tensor, rhs.tensor, params, out.tensor};
                work.add(fhelium::work::elementwise(
                             planes,
                             sizeof(scalar_t),
                             0,
                             3,
                             {{Role::ciphertext, Mode::read},
                              {Role::ciphertext, Mode::read},
                              {Role::table, Mode::read},
                              {Role::ciphertext, Mode::write}},
                             operands.bytes()),
                         operands);
              }
            },
            out_view,
            lhs_view,
            rhs_view,
            FHELIUM_CUDA_ACCESSOR32(params, scalar_t, 2));
      },
      out,
      lhs,
      rhs);
}

template <StandardBinaryOperation operation>
void standard_binary_into(torch::Tensor out,
                          const torch::Tensor lhs,
                          const torch::Tensor rhs,
                          const torch::Tensor params,
                          const char* operation_name) {
  const auto out_rows = view_rns_rows(out, "out");
  const auto lhs_rows = view_rns_rows(lhs, "lhs");
  const auto rhs_rows = view_rns_rows(rhs, "rhs");
  check_rns_rows_binary(lhs_rows, rhs_rows, operation_name);
  check_rns_rows_binary(lhs_rows, out_rows, operation_name);
  check_rns_rows_parameters(lhs_rows, params, operation_name);
  check_mutable_rns_output(out, rhs, params);
  AT_DISPATCH_INTEGRAL_TYPES(lhs.scalar_type(), "rns_standard_binary", [&] {
    launch_standard_binary<scalar_t, operation>(
        out_rows, lhs_rows, rhs_rows, params);
  });
}

void standard_negate_into(torch::Tensor out,
                          const torch::Tensor source,
                          const torch::Tensor params) {
  constexpr const char* operation_name = "rns_negate_standard";
  const auto out_rows = view_rns_rows(out, "out");
  const auto source_rows = view_rns_rows(source, "source");
  TORCH_CHECK(out.sizes() == source.sizes(),
              operation_name,
              " output shape must match source");
  check_rns_rows_parameters(source_rows, params, operation_name);
  at::assert_no_internal_overlap(out);
  at::assert_no_partial_overlap(out, source);
  at::assert_no_overlap(out, params);
  AT_DISPATCH_INTEGRAL_TYPES(source.scalar_type(), operation_name, [&] {
    launch_standard_binary<scalar_t, StandardBinaryOperation::kNegate>(
        out_rows, source_rows, source_rows, params);
  });
}

template <typename scalar_t>
__global__ void rns_montgomery_mul_row_scalars_standard_kernel(
    CudaTensorAccessor32<scalar_t, 3> out,
    const CudaTensorAccessor32<scalar_t, 3> residues,
    const CudaTensorAccessor32<scalar_t, 1> row_scalars,
    const CudaTensorAccessor32<scalar_t, 2> params) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= residues.size(2)) return;

  const scalar_t value =
      montgomery_mul(residues[batch][row][coefficient],
                     row_scalars[row],
                     params[RNS_PARAM_MODULUS_LO][row],
                     params[RNS_PARAM_MODULUS_HI][row],
                     params[RNS_PARAM_NEG_INV_MODULUS_LO][row],
                     params[RNS_PARAM_NEG_INV_MODULUS_HI][row]);
  out[batch][row][coefficient] =
      reduce_lazy_residue(value, params[RNS_PARAM_TWICE_MODULUS][row]);
}

}  // namespace

void rns_add_standard_out_cuda(const torch::Tensor lhs,
                               const torch::Tensor rhs,
                               const torch::Tensor rns_params,
                               torch::Tensor out) {
  standard_binary_into<StandardBinaryOperation::kAdd>(
      out, lhs, rhs, rns_params, "rns_add_standard");
}

void rns_sub_standard_out_cuda(const torch::Tensor lhs,
                               const torch::Tensor rhs,
                               const torch::Tensor rns_params,
                               torch::Tensor out) {
  standard_binary_into<StandardBinaryOperation::kSubtract>(
      out, lhs, rhs, rns_params, "rns_sub_standard");
}

void rns_negate_standard_out_cuda(const torch::Tensor source,
                                  const torch::Tensor rns_params,
                                  torch::Tensor out) {
  standard_negate_into(out, source, rns_params);
}

void rns_montgomery_mul_row_scalars_standard_out_cuda(
    const torch::Tensor residues,
    const torch::Tensor row_scalars,
    const torch::Tensor rns_params,
    torch::Tensor out) {
  const auto residue_rows = view_rns_batch_3d(residues, "residues");
  auto out_rows = view_rns_batch_3d(out, "out");
  check_rns_parameter_rows(
      residue_rows, rns_params, "rns_montgomery_mul_row_scalars_standard");
  check_rns_row_vector(row_scalars,
                       residue_rows.size(1),
                       "rns_montgomery_mul_row_scalars_standard",
                       "row_scalars");
  AT_DISPATCH_INTEGRAL_TYPES(
      residues.scalar_type(), "rns_montgomery_mul_row_scalars_standard", [&] {
        const int device = residue_rows.device().index();
        fhelium::gpu::set_device(device);
        auto stream = at::cuda::getCurrentCUDAStream(device);
        const fhelium::work::Planes planes{
            residue_rows.size(0), residue_rows.size(1), residue_rows.size(2)};
        fhelium_launch(
            rns_montgomery_mul_row_scalars_standard_kernel<scalar_t>,
            fhelium::work::tiled(planes),
            stream,
            [&](fhelium::describe::Work& work) {
              using fhelium::work::Mode;
              using fhelium::work::Role;
              const fhelium::describe::Operands operands{
                  residue_rows, row_scalars, rns_params, out_rows};
              work.add(
                  fhelium::work::elementwise(planes,
                                             sizeof(scalar_t),
                                             1,
                                             0,
                                             {{Role::ciphertext, Mode::read},
                                              {Role::table, Mode::read},
                                              {Role::table, Mode::read},
                                              {Role::ciphertext, Mode::write}},
                                             operands.bytes()),
                  operands);
            },
            FHELIUM_CUDA_ACCESSOR32(out_rows, scalar_t, 3),
            FHELIUM_CUDA_ACCESSOR32(residue_rows, scalar_t, 3),
            FHELIUM_CUDA_ACCESSOR32(row_scalars, scalar_t, 1),
            FHELIUM_CUDA_ACCESSOR32(rns_params, scalar_t, 2));
      });
}

template <typename scalar_t>
__global__ void rns_sum_standard_batch_kernel(
    CudaTensorAccessor32<scalar_t, 3> out,
    const CudaTensorAccessor32<scalar_t, 3> source,
    const CudaTensorAccessor32<scalar_t, 2> params,
    const int64_t count,
    const int64_t inner) {
  const int row = blockIdx.z;
  const int64_t coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  if (coefficient >= source.size(2)) return;
  const int64_t plane = blockIdx.x;
  const int64_t outer = plane / inner;
  const int64_t inner_index = plane - outer * inner;
  const scalar_t twice_modulus = params[RNS_PARAM_TWICE_MODULUS][row];
  const int64_t base = (outer * count) * inner + inner_index;
  scalar_t value = source[base][row][coefficient];
  for (int64_t index = 1; index < count; ++index) {
    value = reduce_lazy_residue(
        add_lazy_residues(value,
                          source[base + index * inner][row][coefficient],
                          twice_modulus),
        twice_modulus);
  }
  out[plane][row][coefficient] = value;
}

void rns_sum_standard_batch_out_cuda(const torch::Tensor source,
                                     const int64_t dim,
                                     const torch::Tensor rns_params,
                                     torch::Tensor out) {
  constexpr const char* operation = "rns_sum_standard_batch";
  TORCH_CHECK(dim >= 0 && dim <= source.dim() - 3,
              operation,
              " dim must select a leading batch axis");
  TORCH_CHECK(
      source.size(dim) > 0, operation, " cannot reduce an empty batch axis");
  const auto source_rows = view_rns_batch_3d(source, "source");
  check_rns_parameter_rows(source_rows, rns_params, operation);
  auto out_rows = view_rns_batch_3d(out, "out");
  const int64_t count = source.size(dim);
  int64_t inner = 1;
  for (int64_t axis = dim + 1; axis < source.dim() - 2; ++axis) {
    inner *= source.size(axis);
  }
  const int64_t plane_count = source_rows.size(0) / (count * inner) * inner;
  TORCH_CHECK(plane_count <= 65535,
              operation,
              " supports at most 65535 reduced planes");
  AT_DISPATCH_INTEGRAL_TYPES(source.scalar_type(), operation, [&] {
    const int device = source_rows.device().index();
    fhelium::gpu::set_device(device);
    auto stream = at::cuda::getCurrentCUDAStream(device);
    const fhelium::work::Planes planes{
        plane_count, source_rows.size(1), source_rows.size(2)};
    fhelium_launch(
        rns_sum_standard_batch_kernel<scalar_t>,
        fhelium::work::tiled(planes),
        stream,
        [&](fhelium::describe::Work& work) {
          const fhelium::describe::Operands operands{source_rows, out_rows};
          work.add(fhelium::work::sum_batch(planes, count, operands.bytes()),
                   operands);
        },
        FHELIUM_CUDA_ACCESSOR32(out_rows, scalar_t, 3),
        FHELIUM_CUDA_ACCESSOR32(source_rows, scalar_t, 3),
        FHELIUM_CUDA_ACCESSOR32(rns_params, scalar_t, 2),
        count,
        inner);
  });
}

namespace {

// Row j < Q: v = [s_j b_j]_{q_j} + a_j, the same reductions as
// montgomery_mul_row_scalars_standard followed by add_standard; rows j >= Q
// copy the P rows of the products.
template <typename scalar_t>
__global__ void rns_moddown_rescale_numerator_kernel(
    CudaTensorAccessor32<scalar_t, 3> numerator,
    CudaTensorAccessor32<scalar_t, 3> dropped,
    const CudaTensorAccessor32<scalar_t, 3> base,
    const CudaTensorAccessor32<scalar_t, 3> products,
    const CudaTensorAccessor32<scalar_t, 1> row_scalars,
    const CudaTensorAccessor32<scalar_t, 2> params,
    const int drop_count) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= products.size(2)) return;
  const int q_rows = base.size(1);
  if (row >= q_rows) {
    dropped[batch][drop_count + row - q_rows][coefficient] =
        products[batch][row][coefficient];
    return;
  }
  const scalar_t twice_modulus = params[RNS_PARAM_TWICE_MODULUS][row];
  const scalar_t scaled = reduce_lazy_residue(
      montgomery_mul(base[batch][row][coefficient],
                     row_scalars[row],
                     params[RNS_PARAM_MODULUS_LO][row],
                     params[RNS_PARAM_MODULUS_HI][row],
                     params[RNS_PARAM_NEG_INV_MODULUS_LO][row],
                     params[RNS_PARAM_NEG_INV_MODULUS_HI][row]),
      twice_modulus);
  const scalar_t value = reduce_lazy_residue(
      add_lazy_residues(
          scaled, products[batch][row][coefficient], twice_modulus),
      twice_modulus);
  if (row < drop_count)
    dropped[batch][row][coefficient] = value;
  else
    numerator[batch][row][coefficient] = value;
}

}  // namespace

void rns_moddown_rescale_numerator_out_cuda(const torch::Tensor base,
                                            const torch::Tensor products,
                                            const torch::Tensor row_scalars,
                                            const torch::Tensor rns_params,
                                            const int64_t drop_count,
                                            torch::Tensor numerator,
                                            torch::Tensor dropped) {
  constexpr const char* operation = "moddown_rescale_numerator";
  const auto base_rows = view_rns_batch_3d(base, "base");
  const auto product_rows = view_rns_batch_3d(products, "products");
  auto numerator_rows = view_rns_batch_3d(numerator, "numerator");
  auto dropped_rows = view_rns_batch_3d(dropped, "dropped");
  check_rns_parameter_rows(base_rows, rns_params, operation);
  check_rns_row_vector(
      row_scalars, base_rows.size(1), operation, "p_times_base");
  TORCH_CHECK(product_rows.size(0) == base_rows.size(0) &&
                  numerator_rows.size(0) == base_rows.size(0) &&
                  dropped_rows.size(0) == base_rows.size(0),
              operation,
              " batch extents differ");
  AT_DISPATCH_INTEGRAL_TYPES(base.scalar_type(), operation, [&] {
    const int device = base_rows.device().index();
    fhelium::gpu::set_device(device);
    auto stream = at::cuda::getCurrentCUDAStream(device);
    const fhelium::work::Planes planes{
        product_rows.size(0), product_rows.size(1), product_rows.size(2)};
    fhelium_launch(
        rns_moddown_rescale_numerator_kernel<scalar_t>,
        fhelium::work::tiled(planes),
        stream,
        [&](fhelium::describe::Work& work) {
          const fhelium::describe::Operands operands{base_rows,
                                                     product_rows,
                                                     row_scalars,
                                                     numerator_rows,
                                                     dropped_rows};
          work.add(fhelium::work::moddown_rescale_numerator(planes,
                                                            base_rows.size(1),
                                                            sizeof(scalar_t),
                                                            operands.bytes()),
                   operands);
        },
        FHELIUM_CUDA_ACCESSOR32(numerator_rows, scalar_t, 3),
        FHELIUM_CUDA_ACCESSOR32(dropped_rows, scalar_t, 3),
        FHELIUM_CUDA_ACCESSOR32(base_rows, scalar_t, 3),
        FHELIUM_CUDA_ACCESSOR32(product_rows, scalar_t, 3),
        FHELIUM_CUDA_ACCESSOR32(row_scalars, scalar_t, 1),
        FHELIUM_CUDA_ACCESSOR32(rns_params, scalar_t, 2),
        static_cast<int>(drop_count));
  });
}

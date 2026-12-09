#include "rns_arithmetic_cuda.h"

#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <vector>

#include "../../common/cuda/kernel_support.cuh"
#include "../../common/cuda/repetition.cuh"
#include "../../common/integer_lift.h"
#include "../../common/montgomery.hpp"
#include "../../common/rns_batch.h"
#include "../../common/rns_parameters.h"

namespace {

enum class BinaryRnsOperation : int { kMontgomeryMul, kAddLazy, kSubLazy };
enum class UnaryRnsOperation : int {
  kToMontgomery,
  kFromMontgomery,
  kCanonicalize,
  kCenter,
  kShiftPositive,
};

template <typename scalar_t, BinaryRnsOperation operation, typename offsets_t>
__global__ void rns_binary_kernel(
    RnsRowsAccessor32<scalar_t, offsets_t> out,
    const RnsRowsAccessor32<scalar_t, offsets_t> lhs,
    const RnsRowsAccessor32<scalar_t, offsets_t> rhs,
    const CudaTensorAccessor32<scalar_t, 2> params) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= lhs.size(2)) return;

  const scalar_t a = lhs[batch][row][coefficient];
  const scalar_t b = rhs[batch][row][coefficient];

  if constexpr (operation == BinaryRnsOperation::kMontgomeryMul) {
    out[batch][row][coefficient] =
        montgomery_mul(a,
                       b,
                       params[RNS_PARAM_MODULUS_LO][row],
                       params[RNS_PARAM_MODULUS_HI][row],
                       params[RNS_PARAM_NEG_INV_MODULUS_LO][row],
                       params[RNS_PARAM_NEG_INV_MODULUS_HI][row]);
  } else if constexpr (operation == BinaryRnsOperation::kAddLazy) {
    out[batch][row][coefficient] =
        add_lazy_residues(a, b, params[RNS_PARAM_TWICE_MODULUS][row]);
  } else {
    out[batch][row][coefficient] =
        sub_lazy_residues(a, b, params[RNS_PARAM_TWICE_MODULUS][row]);
  }
}

template <typename scalar_t, RepetitionLayout layout, typename offsets_t>
__global__ void rns_montgomery_mul_compressed_kernel(
    RnsRowsAccessor32<scalar_t, offsets_t> out,
    const RnsRowsAccessor32<scalar_t, offsets_t> lhs,
    const RnsRowsAccessor32<scalar_t, offsets_t> compressed_rhs,
    const CudaTensorAccessor32<scalar_t, 2> params,
    int unique_mask,
    int repeat_shift) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= lhs.size(2)) return;

  const int rhs_index =
      repeated_rhs_index<layout>(coefficient, unique_mask, repeat_shift);
  out[batch][row][coefficient] =
      montgomery_mul(lhs[batch][row][coefficient],
                     compressed_rhs[batch][row][rhs_index],
                     params[RNS_PARAM_MODULUS_LO][row],
                     params[RNS_PARAM_MODULUS_HI][row],
                     params[RNS_PARAM_NEG_INV_MODULUS_LO][row],
                     params[RNS_PARAM_NEG_INV_MODULUS_HI][row]);
}

template <typename scalar_t, BinaryRnsOperation operation>
void launch_binary(const RnsRows& out,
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
            rns_binary_kernel<scalar_t, operation, decltype(out_view.offsets)>,
            fhelium::work::tiled(planes),
            stream,
            [&](fhelium::describe::Work& work) {
              using fhelium::work::Mode;
              using fhelium::work::Role;
              constexpr bool multiply =
                  operation == BinaryRnsOperation::kMontgomeryMul;
              const fhelium::describe::Operands operands{
                  lhs.tensor, rhs.tensor, params, out.tensor};
              work.add(
                  fhelium::work::elementwise(planes,
                                             sizeof(scalar_t),
                                             multiply ? 1 : 0,
                                             multiply ? 0 : 2,
                                             {{Role::ciphertext, Mode::read},
                                              {Role::ciphertext, Mode::read},
                                              {Role::table, Mode::read},
                                              {Role::ciphertext, Mode::write}},
                                             operands.bytes()),
                  operands);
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

template <BinaryRnsOperation operation>
void binary_rns_into(torch::Tensor out,
                     const torch::Tensor& lhs,
                     const torch::Tensor& rhs,
                     const torch::Tensor& params,
                     const char* operation_name) {
  const auto lhs_rows = view_rns_rows(lhs, "lhs");
  const auto rhs_rows = view_rns_rows(rhs, "rhs");
  const auto out_rows = view_rns_rows(out, "out");
  check_rns_rows_binary(lhs_rows, rhs_rows, operation_name);
  check_rns_rows_binary(lhs_rows, out_rows, operation_name);
  check_rns_rows_parameters(lhs_rows, params, operation_name);
  AT_DISPATCH_INTEGRAL_TYPES(lhs.scalar_type(), "rns_binary", [&] {
    launch_binary<scalar_t, operation>(out_rows, lhs_rows, rhs_rows, params);
  });
}

template <BinaryRnsOperation operation>
torch::Tensor binary_rns(const torch::Tensor& lhs,
                         const torch::Tensor& rhs,
                         const torch::Tensor& params,
                         const char* operation_name) {
  auto out = torch::empty(lhs.sizes(), lhs.options());
  binary_rns_into<operation>(out, lhs, rhs, params, operation_name);
  return out;
}

// Out forms write into a caller-owned Tensor, such as one slice of a
// stacked result. `out` may coincide with an operand element by element.
template <BinaryRnsOperation operation>
void binary_rns_out(torch::Tensor out,
                    const torch::Tensor& lhs,
                    const torch::Tensor& rhs,
                    const torch::Tensor& params,
                    const char* operation_name) {
  at::assert_no_internal_overlap(out);
  at::assert_no_partial_overlap(out, lhs);
  at::assert_no_partial_overlap(out, rhs);
  at::assert_no_overlap(out, params);
  binary_rns_into<operation>(out, lhs, rhs, params, operation_name);
}

template <typename scalar_t, UnaryRnsOperation operation>
__global__ void rns_unary_inplace_kernel(
    CudaTensorAccessor32<scalar_t, 3> residues,
    const CudaTensorAccessor32<scalar_t, 2> params) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= residues.size(2)) return;

  scalar_t value = residues[batch][row][coefficient];
  if constexpr (operation == UnaryRnsOperation::kToMontgomery) {
    value = montgomery_mul(value,
                           params[RNS_PARAM_R2][row],
                           params[RNS_PARAM_MODULUS_LO][row],
                           params[RNS_PARAM_MODULUS_HI][row],
                           params[RNS_PARAM_NEG_INV_MODULUS_LO][row],
                           params[RNS_PARAM_NEG_INV_MODULUS_HI][row]);
  } else if constexpr (operation == UnaryRnsOperation::kFromMontgomery) {
    value = montgomery_reduce(value,
                              params[RNS_PARAM_MODULUS_LO][row],
                              params[RNS_PARAM_MODULUS_HI][row],
                              params[RNS_PARAM_NEG_INV_MODULUS_LO][row],
                              params[RNS_PARAM_NEG_INV_MODULUS_HI][row]);
  } else if constexpr (operation == UnaryRnsOperation::kCanonicalize) {
    value = reduce_lazy_residue(value, params[RNS_PARAM_TWICE_MODULUS][row]);
  } else if constexpr (operation == UnaryRnsOperation::kCenter) {
    value = center_residue(value, params[RNS_PARAM_TWICE_MODULUS][row]);
  } else {
    value = shift_residue_positive(value, params[RNS_PARAM_TWICE_MODULUS][row]);
  }
  residues[batch][row][coefficient] = value;
}

template <typename scalar_t, UnaryRnsOperation operation>
void launch_unary(torch::Tensor residues, const torch::Tensor params) {
  const int device = residues.device().index();
  fhelium::gpu::set_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{
      residues.size(0), residues.size(1), residues.size(2)};
  fhelium_launch(
      rns_unary_inplace_kernel<scalar_t, operation>,
      fhelium::work::tiled(planes),
      stream,
      [&](fhelium::describe::Work& work) {
        using fhelium::work::Mode;
        using fhelium::work::Role;
        constexpr bool multiply =
            operation == UnaryRnsOperation::kToMontgomery ||
            operation == UnaryRnsOperation::kFromMontgomery;
        const fhelium::describe::Operands operands{residues, params};
        work.add(fhelium::work::elementwise(planes,
                                            sizeof(scalar_t),
                                            multiply ? 1 : 0,
                                            multiply ? 0 : 2,
                                            {{Role::ciphertext, Mode::update},
                                             {Role::table, Mode::read}},
                                            operands.bytes()),
                 operands);
      },
      FHELIUM_CUDA_ACCESSOR32(residues, scalar_t, 3),
      FHELIUM_CUDA_ACCESSOR32(params, scalar_t, 2));
}

template <UnaryRnsOperation operation>
void unary_rns_inplace(torch::Tensor residues,
                       const torch::Tensor& params,
                       const char* operand_name,
                       const char* operation_name) {
  auto rows = view_rns_batch_3d(residues, operand_name);
  check_rns_parameter_rows(rows, params, operation_name);
  AT_DISPATCH_INTEGRAL_TYPES(residues.scalar_type(), "rns_unary", [&] {
    launch_unary<scalar_t, operation>(rows, params);
  });
}

template <typename scalar_t>
__global__ void rns_montgomery_mul_row_scalars_kernel(
    CudaTensorAccessor32<scalar_t, 3> residues,
    const CudaTensorAccessor32<scalar_t, 1> scalars,
    const CudaTensorAccessor32<scalar_t, 2> params) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= residues.size(2)) return;
  residues[batch][row][coefficient] =
      montgomery_mul(residues[batch][row][coefficient],
                     scalars[row],
                     params[RNS_PARAM_MODULUS_LO][row],
                     params[RNS_PARAM_MODULUS_HI][row],
                     params[RNS_PARAM_NEG_INV_MODULUS_LO][row],
                     params[RNS_PARAM_NEG_INV_MODULUS_HI][row]);
}

template <typename scalar_t, typename offsets_t>
__global__ void rns_add_lazy_twice_modulus_kernel(
    RnsRowsAccessor32<scalar_t, offsets_t> out,
    const RnsRowsAccessor32<scalar_t, offsets_t> lhs,
    const RnsRowsAccessor32<scalar_t, offsets_t> rhs,
    const CudaTensorAccessor32<scalar_t, 1> twice_modulus) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= lhs.size(2)) return;
  out[batch][row][coefficient] = add_lazy_residues(lhs[batch][row][coefficient],
                                                   rhs[batch][row][coefficient],
                                                   twice_modulus[row]);
}

template <typename residue_t, typename integer_t>
__global__ void rns_lift_integer_coefficients_kernel(
    CudaTensorAccessor32<residue_t, 3> out,
    const CudaTensorAccessor32<integer_t, 2> coefficients,
    const CudaTensorAccessor32<residue_t, 1> twice_modulus) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= coefficients.size(1)) return;
  out[batch][row][coefficient] = fhelium::lift_integer_residue(
      coefficients[batch][coefficient], twice_modulus[row]);
}

template <typename residue_t>
void launch_lift_integer_coefficients(const torch::Tensor& coefficient_rows,
                                      const torch::Tensor& twice_modulus,
                                      torch::Tensor& out_rows) {
  const int device = coefficient_rows.device().index();
  fhelium::gpu::set_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{
      out_rows.size(0), out_rows.size(1), out_rows.size(2)};
  const auto lift_work = [&](fhelium::describe::Work& work) {
    using fhelium::work::Mode;
    using fhelium::work::Role;
    const fhelium::describe::Operands operands{coefficient_rows, out_rows};
    work.add(fhelium::work::elementwise(planes,
                                        sizeof(residue_t),
                                        0,
                                        3,
                                        {{Role::plaintext, Mode::read},
                                         {Role::ciphertext, Mode::write}},
                                        operands.bytes()),
             operands);
  };
  AT_DISPATCH_SWITCH(
      coefficient_rows.scalar_type(),
      "rns_lift_integer_coefficients",
      AT_DISPATCH_CASE(at::kInt, [&] {
        fhelium_launch(
            rns_lift_integer_coefficients_kernel<residue_t, scalar_t>,
            fhelium::work::tiled(planes),
            stream,
            lift_work,
            FHELIUM_CUDA_ACCESSOR32(out_rows, residue_t, 3),
            FHELIUM_CUDA_ACCESSOR32(coefficient_rows, scalar_t, 2),
            FHELIUM_CUDA_ACCESSOR32(twice_modulus, residue_t, 1));
      }) AT_DISPATCH_CASE(at::kLong, [&] {
        fhelium_launch(
            rns_lift_integer_coefficients_kernel<residue_t, scalar_t>,
            fhelium::work::tiled(planes),
            stream,
            lift_work,
            FHELIUM_CUDA_ACCESSOR32(out_rows, residue_t, 3),
            FHELIUM_CUDA_ACCESSOR32(coefficient_rows, scalar_t, 2),
            FHELIUM_CUDA_ACCESSOR32(twice_modulus, residue_t, 1));
      }) AT_DISPATCH_CASE(at::kDouble, [&] {
        fhelium_launch(
            rns_lift_integer_coefficients_kernel<residue_t, scalar_t>,
            fhelium::work::tiled(planes),
            stream,
            lift_work,
            FHELIUM_CUDA_ACCESSOR32(out_rows, residue_t, 3),
            FHELIUM_CUDA_ACCESSOR32(coefficient_rows, scalar_t, 2),
            FHELIUM_CUDA_ACCESSOR32(twice_modulus, residue_t, 1));
      }));
}

}  // namespace

torch::Tensor rns_montgomery_mul_cuda(const torch::Tensor lhs,
                                      const torch::Tensor rhs,
                                      const torch::Tensor rns_params) {
  return binary_rns<BinaryRnsOperation::kMontgomeryMul>(
      lhs, rhs, rns_params, "rns_montgomery_mul");
}

void rns_montgomery_mul_out_cuda(const torch::Tensor lhs,
                                 const torch::Tensor rhs,
                                 const torch::Tensor rns_params,
                                 torch::Tensor out) {
  binary_rns_out<BinaryRnsOperation::kMontgomeryMul>(
      out, lhs, rhs, rns_params, "rns_montgomery_mul_out");
}

void rns_add_lazy_out_cuda(const torch::Tensor lhs,
                           const torch::Tensor rhs,
                           const torch::Tensor rns_params,
                           torch::Tensor out) {
  binary_rns_out<BinaryRnsOperation::kAddLazy>(
      out, lhs, rhs, rns_params, "rns_add_lazy_out");
}

namespace {

template <RepetitionLayout layout>
void rns_montgomery_mul_compressed_cuda(const torch::Tensor lhs,
                                        const torch::Tensor compressed_rhs,
                                        const torch::Tensor rns_params,
                                        torch::Tensor out,
                                        const char* operation_name) {
  const auto lhs_rows = view_rns_rows(lhs, "lhs");
  const auto rhs_rows = view_rns_rows(compressed_rhs, "compressed_rhs");
  const auto out_rows = view_rns_rows(out, "out");
  check_rns_rows_binary(lhs_rows, rhs_rows, operation_name, true);
  check_rns_rows_binary(lhs_rows, out_rows, operation_name);
  check_rns_rows_parameters(lhs_rows, rns_params, operation_name);
  at::assert_no_internal_overlap(out);
  const int unique_mask = rhs_rows.size(2) - 1;
  const int repeat_shift =
      compressed_repeat_shift(lhs_rows.size(2), rhs_rows.size(2));
  AT_DISPATCH_INTEGRAL_TYPES(
      lhs.scalar_type(), "rns_montgomery_mul_compressed", [&] {
        const int device = lhs_rows.device().index();
        fhelium::gpu::set_device(device);
        auto stream = at::cuda::getCurrentCUDAStream(device);
        const fhelium::work::Planes planes{
            lhs_rows.size(0), lhs_rows.size(1), lhs_rows.size(2)};
        dispatch_rns_rows32<scalar_t>(
            [&](auto out_rows_view, auto lhs_rows_view, auto rhs_rows_view) {
              fhelium_launch(
                  rns_montgomery_mul_compressed_kernel<
                      scalar_t,
                      layout,
                      decltype(out_rows_view.offsets)>,
                  fhelium::work::tiled(planes),
                  stream,
                  [&](fhelium::describe::Work& work) {
                    using fhelium::work::Mode;
                    using fhelium::work::Role;
                    const fhelium::describe::Operands operands{lhs_rows.tensor,
                                                               rhs_rows.tensor,
                                                               rns_params,
                                                               out_rows.tensor};
                    work.add(fhelium::work::elementwise(
                                 planes,
                                 sizeof(scalar_t),
                                 1,
                                 0,
                                 {{Role::ciphertext, Mode::read},
                                  {Role::plaintext, Mode::read},
                                  {Role::table, Mode::read},
                                  {Role::ciphertext, Mode::write}},
                                 operands.bytes()),
                             operands);
                  },
                  out_rows_view,
                  lhs_rows_view,
                  rhs_rows_view,
                  FHELIUM_CUDA_ACCESSOR32(rns_params, scalar_t, 2),
                  unique_mask,
                  repeat_shift);
            },
            out_rows,
            lhs_rows,
            rhs_rows);
      });
}

}  // namespace

void rns_montgomery_mul_cyclic_compressed_out_cuda(
    const torch::Tensor lhs,
    const torch::Tensor compressed_rhs,
    const torch::Tensor rns_params,
    torch::Tensor out) {
  rns_montgomery_mul_compressed_cuda<RepetitionLayout::kCyclic>(
      lhs,
      compressed_rhs,
      rns_params,
      out,
      "rns_montgomery_mul_cyclic_compressed");
}

void rns_montgomery_mul_contiguous_compressed_out_cuda(
    const torch::Tensor lhs,
    const torch::Tensor compressed_rhs,
    const torch::Tensor rns_params,
    torch::Tensor out) {
  rns_montgomery_mul_compressed_cuda<RepetitionLayout::kContiguous>(
      lhs,
      compressed_rhs,
      rns_params,
      out,
      "rns_montgomery_mul_contiguous_compressed");
}

void rns_montgomery_mul_row_scalars_inplace_cuda(
    torch::Tensor residues,
    const torch::Tensor row_scalars,
    const torch::Tensor rns_params) {
  auto rows = view_rns_batch_3d(residues, "residues");
  check_rns_parameter_rows(rows, rns_params, "rns_montgomery_mul_row_scalars");
  check_rns_row_vector(row_scalars,
                       rows.size(1),
                       "rns_montgomery_mul_row_scalars",
                       "row_scalars");
  AT_DISPATCH_INTEGRAL_TYPES(
      residues.scalar_type(), "rns_montgomery_mul_row_scalars", [&] {
        const int device = rows.device().index();
        fhelium::gpu::set_device(device);
        auto stream = at::cuda::getCurrentCUDAStream(device);
        const fhelium::work::Planes planes{
            rows.size(0), rows.size(1), rows.size(2)};
        fhelium_launch(
            rns_montgomery_mul_row_scalars_kernel<scalar_t>,
            fhelium::work::tiled(planes),
            stream,
            [&](fhelium::describe::Work& work) {
              using fhelium::work::Mode;
              using fhelium::work::Role;
              const fhelium::describe::Operands operands{
                  rows, row_scalars, rns_params};
              work.add(
                  fhelium::work::elementwise(planes,
                                             sizeof(scalar_t),
                                             1,
                                             0,
                                             {{Role::ciphertext, Mode::update},
                                              {Role::table, Mode::read},
                                              {Role::table, Mode::read}},
                                             operands.bytes()),
                  operands);
            },
            FHELIUM_CUDA_ACCESSOR32(rows, scalar_t, 3),
            FHELIUM_CUDA_ACCESSOR32(row_scalars, scalar_t, 1),
            FHELIUM_CUDA_ACCESSOR32(rns_params, scalar_t, 2));
      });
}

void rns_to_montgomery_inplace_cuda(torch::Tensor standard_residues,
                                    const torch::Tensor rns_params) {
  unary_rns_inplace<UnaryRnsOperation::kToMontgomery>(
      standard_residues, rns_params, "standard_residues", "rns_to_montgomery");
}

void rns_from_montgomery_inplace_cuda(torch::Tensor montgomery_residues,
                                      const torch::Tensor rns_params) {
  unary_rns_inplace<UnaryRnsOperation::kFromMontgomery>(montgomery_residues,
                                                        rns_params,
                                                        "montgomery_residues",
                                                        "rns_from_montgomery");
}

void rns_reduce_to_standard_inplace_cuda(torch::Tensor lazy_residues,
                                         const torch::Tensor rns_params) {
  unary_rns_inplace<UnaryRnsOperation::kCanonicalize>(
      lazy_residues, rns_params, "lazy_residues", "rns_reduce_to_standard");
}

void rns_add_lazy_with_twice_modulus_out_cuda(const torch::Tensor lhs,
                                              const torch::Tensor rhs,
                                              const torch::Tensor twice_modulus,
                                              torch::Tensor out) {
  const auto lhs_rows = view_rns_rows(lhs, "lhs");
  const auto rhs_rows = view_rns_rows(rhs, "rhs");
  const auto out_rows = view_rns_rows(out, "out");
  at::assert_no_internal_overlap(out);
  at::assert_no_partial_overlap(out, rhs);
  check_rns_rows_binary(lhs_rows, rhs_rows, "rns_add_lazy_with_twice_modulus");
  check_rns_rows_binary(lhs_rows, out_rows, "rns_add_lazy_with_twice_modulus");
  check_rns_row_vector(twice_modulus,
                       lhs_rows.size(1),
                       "rns_add_lazy_with_twice_modulus",
                       "twice_modulus");
  AT_DISPATCH_INTEGRAL_TYPES(
      lhs.scalar_type(), "rns_add_lazy_with_twice_modulus", [&] {
        const int device = lhs_rows.device().index();
        fhelium::gpu::set_device(device);
        auto stream = at::cuda::getCurrentCUDAStream(device);
        const fhelium::work::Planes planes{
            lhs_rows.size(0), lhs_rows.size(1), lhs_rows.size(2)};
        dispatch_rns_rows32<scalar_t>(
            [&](auto out_rows_view, auto lhs_rows_view, auto rhs_rows_view) {
              fhelium_launch(
                  rns_add_lazy_twice_modulus_kernel<
                      scalar_t,
                      decltype(out_rows_view.offsets)>,
                  fhelium::work::tiled(planes),
                  stream,
                  [&](fhelium::describe::Work& work) {
                    using fhelium::work::Mode;
                    using fhelium::work::Role;
                    const fhelium::describe::Operands operands{
                        lhs_rows.tensor, rhs_rows.tensor, out_rows.tensor};
                    work.add(fhelium::work::elementwise(
                                 planes,
                                 sizeof(scalar_t),
                                 0,
                                 2,
                                 {{Role::ciphertext, Mode::read},
                                  {Role::ciphertext, Mode::read},
                                  {Role::ciphertext, Mode::write}},
                                 operands.bytes()),
                             operands);
                  },
                  out_rows_view,
                  lhs_rows_view,
                  rhs_rows_view,
                  FHELIUM_CUDA_ACCESSOR32(twice_modulus, scalar_t, 1));
            },
            out_rows,
            lhs_rows,
            rhs_rows);
      });
}

void rns_sub_lazy_out_cuda(const torch::Tensor lhs,
                           const torch::Tensor rhs,
                           const torch::Tensor rns_params,
                           torch::Tensor out) {
  binary_rns_out<BinaryRnsOperation::kSubLazy>(
      out, lhs, rhs, rns_params, "rns_sub_lazy_out");
}

void rns_center_residues_inplace_cuda(torch::Tensor standard_residues,
                                      const torch::Tensor rns_params) {
  unary_rns_inplace<UnaryRnsOperation::kCenter>(standard_residues,
                                                rns_params,
                                                "standard_residues",
                                                "rns_center_residues");
}

void rns_shift_residues_positive_inplace_cuda(torch::Tensor centered_residues,
                                              const torch::Tensor rns_params) {
  unary_rns_inplace<UnaryRnsOperation::kShiftPositive>(
      centered_residues,
      rns_params,
      "centered_residues",
      "rns_shift_residues_positive");
}

torch::Tensor rns_lift_integer_coefficients_cuda(
    const torch::Tensor coefficients, const torch::Tensor twice_modulus) {
  const auto coefficient_rows =
      view_coefficient_batch_2d(coefficients, "coefficients");
  check_rns_row_vector(twice_modulus,
                       twice_modulus.size(0),
                       "rns_lift_integer_coefficients",
                       "twice_modulus");
  std::vector<int64_t> output_shape(coefficients.sizes().begin(),
                                    coefficients.sizes().end() - 1);
  output_shape.push_back(twice_modulus.size(0));
  output_shape.push_back(coefficients.size(-1));
  auto out = twice_modulus.new_empty(output_shape);
  auto out_rows = view_rns_batch_3d(out, "out");
  AT_DISPATCH_SWITCH(twice_modulus.scalar_type(),
                     "rns_lift_integer_coefficients",
                     AT_DISPATCH_CASE(at::kInt, [&] {
                       launch_lift_integer_coefficients<scalar_t>(
                           coefficient_rows, twice_modulus, out_rows);
                     }) AT_DISPATCH_CASE(at::kLong, [&] {
                       launch_lift_integer_coefficients<scalar_t>(
                           coefficient_rows, twice_modulus, out_rows);
                     }));
  return out;
}

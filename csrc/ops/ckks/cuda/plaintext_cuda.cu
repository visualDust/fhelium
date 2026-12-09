#include <torch/torch.h>

#include "../../common/cuda/kernel_support.cuh"
#include "../../common/cuda/repetition.cuh"
#include "../../common/montgomery.hpp"
#include "../../common/rns_batch.h"
#include "../../common/rns_parameters.h"
#include "../backends.h"

namespace {

// Prepared-plaintext addition requirements. Ciphertext components are integral
// CUDA [*batch, limb, coefficient] standard residues. Prepared plaintexts use
// the same prime rows in coefficient-domain Montgomery representation;
// dense shape is [*batch, limb, coefficient]. Compressed variants replace the
// final extent with repeated power-of-two support, and strided
// form supplies [*batch, limb] implicit values. rns_params is
// [parameter, limb] in the same prime_ids order. The kernel computes
// $c'_{0,i}=c_{0,i}+p_i\bmod q_i$ and returns standard residues in [0, q_i).
// The output is the ciphertext component itself or storage-disjoint from it.
// Plaintext/tables are read-only. Operands share one batch shape in which
// repeated batch axes have stride zero; limb/coefficient axes never broadcast.

template <typename scalar_t>
__device__ __forceinline__ scalar_t
add_prepared_plaintext_residue(scalar_t ciphertext_value,
                               scalar_t plaintext_value,
                               const CudaTensorAccessor32<scalar_t, 2>& params,
                               int row) {
  const scalar_t twice_modulus = params[RNS_PARAM_TWICE_MODULUS][row];
  const scalar_t modulus_lo = params[RNS_PARAM_MODULUS_LO][row];
  const scalar_t modulus_hi = params[RNS_PARAM_MODULUS_HI][row];
  const scalar_t neg_inv_modulus_lo = params[RNS_PARAM_NEG_INV_MODULUS_LO][row];
  const scalar_t neg_inv_modulus_hi = params[RNS_PARAM_NEG_INV_MODULUS_HI][row];

  scalar_t value = montgomery_mul(ciphertext_value,
                                  params[RNS_PARAM_R2][row],
                                  modulus_lo,
                                  modulus_hi,
                                  neg_inv_modulus_lo,
                                  neg_inv_modulus_hi);
  value = add_lazy_residues(value, plaintext_value, twice_modulus);
  value = montgomery_reduce(
      value, modulus_lo, modulus_hi, neg_inv_modulus_lo, neg_inv_modulus_hi);
  return reduce_lazy_residue(value, twice_modulus);
}

// Add one operation-ready coefficient-domain plaintext to a ciphertext
// component; the plaintext rows repeat along broadcast batch axes.
template <typename scalar_t, typename offsets_t>
__global__ void ckks_add_prepared_plaintext_component_kernel(
    RnsRowsAccessor32<scalar_t, offsets_t> out,
    const RnsRowsAccessor32<scalar_t, offsets_t> ciphertext,
    const RnsRowsAccessor32<scalar_t, offsets_t> plaintext,
    const CudaTensorAccessor32<scalar_t, 2> params) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= ciphertext.size(2)) return;

  out[batch][row][coefficient] =
      add_prepared_plaintext_residue(ciphertext[batch][row][coefficient],
                                     plaintext[batch][row][coefficient],
                                     params,
                                     row);
}

template <typename scalar_t, RepetitionLayout layout, typename offsets_t>
__global__ void ckks_add_compressed_plaintext_component_kernel(
    RnsRowsAccessor32<scalar_t, offsets_t> out,
    const RnsRowsAccessor32<scalar_t, offsets_t> ciphertext,
    const RnsRowsAccessor32<scalar_t, offsets_t> compressed_plaintext,
    const CudaTensorAccessor32<scalar_t, 2> params,
    int unique_mask,
    int repeat_shift) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= ciphertext.size(2)) return;
  const int plaintext_index =
      repeated_rhs_index<layout>(coefficient, unique_mask, repeat_shift);

  out[batch][row][coefficient] = add_prepared_plaintext_residue(
      ciphertext[batch][row][coefficient],
      compressed_plaintext[batch][row][plaintext_index],
      params,
      row);
}

template <typename scalar_t, typename offsets_t>
__global__ void ckks_add_strided_plaintext_component_kernel(
    RnsRowsAccessor32<scalar_t, offsets_t> out,
    const RnsRowsAccessor32<scalar_t, offsets_t> ciphertext,
    const RnsRowsAccessor32<scalar_t, offsets_t> strided_plaintext,
    const RnsRowsAccessor32<scalar_t, offsets_t> implicit_plaintext,
    const CudaTensorAccessor32<scalar_t, 2> params,
    int support_mask,
    int support_shift) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= ciphertext.size(2)) return;
  scalar_t plaintext_value = implicit_plaintext[batch][row][0];
  if ((coefficient & support_mask) == 0) {
    plaintext_value =
        strided_plaintext[batch][row][coefficient >> support_shift];
  }
  out[batch][row][coefficient] = add_prepared_plaintext_residue(
      ciphertext[batch][row][coefficient], plaintext_value, params, row);
}

template <typename scalar_t>
void launch_ckks_add_prepared_plaintext_component_cuda(
    const RnsRows& out,
    const RnsRows& ciphertext,
    const RnsRows& plaintext,
    const torch::Tensor params) {
  const int device = ciphertext.device().index();
  fhelium::gpu::set_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{
      ciphertext.size(0), ciphertext.size(1), ciphertext.size(2)};
  dispatch_rns_rows32<scalar_t>(
      [&](auto out_view, auto ciphertext_view, auto plaintext_view) {
        fhelium_launch(
            ckks_add_prepared_plaintext_component_kernel<
                scalar_t,
                decltype(out_view.offsets)>,
            fhelium::work::tiled(planes),
            stream,
            [&](fhelium::describe::Work& work) {
              const fhelium::describe::Operands operands{
                  ciphertext.tensor, out.tensor, plaintext.tensor};
              work.add(
                  fhelium::work::add_plaintext(1, planes, operands.bytes()),
                  operands);
            },
            out_view,
            ciphertext_view,
            plaintext_view,
            FHELIUM_CUDA_ACCESSOR32(params, scalar_t, 2));
      },
      out,
      ciphertext,
      plaintext);
}

void validate_add_prepared_plaintext(const RnsRows& ciphertext,
                                     const RnsRows& plaintext,
                                     const RnsRows& out,
                                     const torch::Tensor& params) {
  constexpr const char* operation = "ckks_add_prepared_plaintext_component";
  check_rns_rows_binary(ciphertext, plaintext, operation);
  check_rns_rows_binary(ciphertext, out, operation);
  check_rns_rows_parameters(ciphertext, params, operation);
}

void ckks_add_prepared_plaintext_component_out_cuda(
    const torch::Tensor ciphertext_component,
    const torch::Tensor prepared_plaintext,
    const torch::Tensor rns_params,
    torch::Tensor out) {
  const auto ciphertext_rows =
      view_rns_rows(ciphertext_component, "ciphertext_component");
  const auto plaintext_rows =
      view_rns_rows(prepared_plaintext, "prepared_plaintext");
  const auto out_rows = view_rns_rows(out, "out");
  validate_add_prepared_plaintext(
      ciphertext_rows, plaintext_rows, out_rows, rns_params);
  AT_DISPATCH_INTEGRAL_TYPES(
      ciphertext_component.scalar_type(),
      "ckks_add_prepared_plaintext_component",
      [&] {
        launch_ckks_add_prepared_plaintext_component_cuda<scalar_t>(
            out_rows, ciphertext_rows, plaintext_rows, rns_params);
      });
}

void validate_add_compressed_plaintext(const RnsRows& ciphertext,
                                       const RnsRows& compressed_plaintext,
                                       const RnsRows& out,
                                       const torch::Tensor& params,
                                       const char* operation_name) {
  check_rns_rows_binary(ciphertext, compressed_plaintext, operation_name, true);
  check_rns_rows_binary(ciphertext, out, operation_name);
  check_rns_rows_parameters(ciphertext, params, operation_name);
}

template <typename scalar_t, RepetitionLayout layout>
void launch_ckks_add_compressed_plaintext_component_cuda(
    const RnsRows& out,
    const RnsRows& ciphertext,
    const RnsRows& compressed_plaintext,
    const torch::Tensor params) {
  const int device = ciphertext.device().index();
  fhelium::gpu::set_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{
      ciphertext.size(0), ciphertext.size(1), ciphertext.size(2)};
  const int unique_mask = compressed_plaintext.size(2) - 1;
  const int repeat_shift =
      compressed_repeat_shift(ciphertext.size(2), compressed_plaintext.size(2));
  dispatch_rns_rows32<scalar_t>(
      [&](auto out_view, auto ciphertext_view, auto compressed_plaintext_view) {
        fhelium_launch(
            ckks_add_compressed_plaintext_component_kernel<
                scalar_t,
                layout,
                decltype(out_view.offsets)>,
            fhelium::work::tiled(planes),
            stream,
            [&](fhelium::describe::Work& work) {
              const fhelium::describe::Operands operands{
                  ciphertext.tensor, out.tensor, compressed_plaintext.tensor};
              work.add(
                  fhelium::work::add_plaintext(1, planes, operands.bytes()),
                  operands);
            },
            out_view,
            ciphertext_view,
            compressed_plaintext_view,
            FHELIUM_CUDA_ACCESSOR32(params, scalar_t, 2),
            unique_mask,
            repeat_shift);
      },
      out,
      ciphertext,
      compressed_plaintext);
}

template <RepetitionLayout layout>
void add_compressed_plaintext_component_out(
    const torch::Tensor ciphertext_component,
    const torch::Tensor compressed_plaintext,
    const torch::Tensor rns_params,
    torch::Tensor out,
    const char* operation_name) {
  const auto ciphertext_rows =
      view_rns_rows(ciphertext_component, "ciphertext_component");
  const auto plaintext_rows =
      view_rns_rows(compressed_plaintext, "compressed_plaintext");
  const auto out_rows = view_rns_rows(out, "out");
  validate_add_compressed_plaintext(
      ciphertext_rows, plaintext_rows, out_rows, rns_params, operation_name);
  AT_DISPATCH_INTEGRAL_TYPES(
      ciphertext_component.scalar_type(),
      "ckks_add_compressed_plaintext_component",
      [&] {
        launch_ckks_add_compressed_plaintext_component_cuda<scalar_t, layout>(
            out_rows, ciphertext_rows, plaintext_rows, rns_params);
      });
}

void ckks_add_cyclic_compressed_plaintext_component_out_cuda(
    const torch::Tensor ciphertext_component,
    const torch::Tensor compressed_plaintext,
    const torch::Tensor rns_params,
    torch::Tensor out) {
  add_compressed_plaintext_component_out<RepetitionLayout::kCyclic>(
      ciphertext_component,
      compressed_plaintext,
      rns_params,
      out,
      "ckks_add_cyclic_compressed_plaintext_component");
}

void ckks_add_contiguous_compressed_plaintext_component_out_cuda(
    const torch::Tensor ciphertext_component,
    const torch::Tensor compressed_plaintext,
    const torch::Tensor rns_params,
    torch::Tensor out) {
  add_compressed_plaintext_component_out<RepetitionLayout::kContiguous>(
      ciphertext_component,
      compressed_plaintext,
      rns_params,
      out,
      "ckks_add_contiguous_compressed_plaintext_component");
}

void validate_add_strided_plaintext(const RnsRows& ciphertext,
                                    const RnsRows& strided_plaintext,
                                    const RnsRows& implicit_plaintext,
                                    const RnsRows& out,
                                    const torch::Tensor& params) {
  constexpr const char* operation = "ckks_add_strided_plaintext_component";
  check_rns_rows_binary(ciphertext, strided_plaintext, operation, true);
  check_rns_rows_binary(ciphertext, implicit_plaintext, operation, true);
  check_rns_rows_binary(ciphertext, out, operation);
  check_rns_rows_parameters(ciphertext, params, operation);
}

template <typename scalar_t>
void launch_ckks_add_strided_plaintext_component_cuda(
    const RnsRows& out,
    const RnsRows& ciphertext,
    const RnsRows& strided_plaintext,
    const RnsRows& implicit_plaintext,
    const torch::Tensor params) {
  const int device = ciphertext.device().index();
  fhelium::gpu::set_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{
      ciphertext.size(0), ciphertext.size(1), ciphertext.size(2)};
  const int support_stride = ciphertext.size(2) / strided_plaintext.size(2);
  const int support_mask = support_stride - 1;
  const int support_shift =
      compressed_repeat_shift(ciphertext.size(2), strided_plaintext.size(2));
  dispatch_rns_rows32<scalar_t>(
      [&](auto out_view,
          auto ciphertext_view,
          auto strided_plaintext_view,
          auto implicit_plaintext_view) {
        fhelium_launch(
            ckks_add_strided_plaintext_component_kernel<
                scalar_t,
                decltype(out_view.offsets)>,
            fhelium::work::tiled(planes),
            stream,
            [&](fhelium::describe::Work& work) {
              const fhelium::describe::Operands operands{
                  ciphertext.tensor,
                  out.tensor,
                  strided_plaintext.tensor,
                  implicit_plaintext.tensor};
              work.add(
                  fhelium::work::add_plaintext(2, planes, operands.bytes()),
                  operands);
            },
            out_view,
            ciphertext_view,
            strided_plaintext_view,
            implicit_plaintext_view,
            FHELIUM_CUDA_ACCESSOR32(params, scalar_t, 2),
            support_mask,
            support_shift);
      },
      out,
      ciphertext,
      strided_plaintext,
      implicit_plaintext);
}

void ckks_add_strided_plaintext_component_out_cuda(
    const torch::Tensor ciphertext_component,
    const torch::Tensor strided_plaintext,
    const torch::Tensor implicit_plaintext,
    const torch::Tensor rns_params,
    torch::Tensor out) {
  const auto ciphertext_rows =
      view_rns_rows(ciphertext_component, "ciphertext_component");
  const auto plaintext_rows =
      view_rns_rows(strided_plaintext, "strided_plaintext");
  const auto implicit_rows =
      view_rns_rows(implicit_plaintext, "implicit_plaintext");
  const auto out_rows = view_rns_rows(out, "out");
  validate_add_strided_plaintext(
      ciphertext_rows, plaintext_rows, implicit_rows, out_rows, rns_params);
  AT_DISPATCH_INTEGRAL_TYPES(
      ciphertext_component.scalar_type(),
      "ckks_add_strided_plaintext_component",
      [&] {
        launch_ckks_add_strided_plaintext_component_cuda<scalar_t>(
            out_rows,
            ciphertext_rows,
            plaintext_rows,
            implicit_rows,
            rns_params);
      });
}

}  // namespace

namespace fhelium::ckks::gpu {

void add_prepared_plaintext_component_out(
    const at::Tensor& ciphertext_component,
    const at::Tensor& prepared_plaintext,
    const at::Tensor& rns_params,
    at::Tensor& out) {
  ::ckks_add_prepared_plaintext_component_out_cuda(
      ciphertext_component, prepared_plaintext, rns_params, out);
}

void add_cyclic_compressed_plaintext_component_out(
    const at::Tensor& ciphertext_component,
    const at::Tensor& compressed_plaintext,
    const at::Tensor& rns_params,
    at::Tensor& out) {
  ::ckks_add_cyclic_compressed_plaintext_component_out_cuda(
      ciphertext_component, compressed_plaintext, rns_params, out);
}

void add_contiguous_compressed_plaintext_component_out(
    const at::Tensor& ciphertext_component,
    const at::Tensor& compressed_plaintext,
    const at::Tensor& rns_params,
    at::Tensor& out) {
  ::ckks_add_contiguous_compressed_plaintext_component_out_cuda(
      ciphertext_component, compressed_plaintext, rns_params, out);
}

void add_strided_plaintext_component_out(const at::Tensor& ciphertext_component,
                                         const at::Tensor& strided_plaintext,
                                         const at::Tensor& implicit_plaintext,
                                         const at::Tensor& rns_params,
                                         at::Tensor& out) {
  ::ckks_add_strided_plaintext_component_out_cuda(ciphertext_component,
                                                  strided_plaintext,
                                                  implicit_plaintext,
                                                  rns_params,
                                                  out);
}

}  // namespace fhelium::ckks::gpu

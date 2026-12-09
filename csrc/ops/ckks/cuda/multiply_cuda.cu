#include <torch/torch.h>

#include <cuda_runtime.h>

#include <cstdint>

#include "../../common/cuda/kernel_support.cuh"
#include "../../common/montgomery.hpp"
#include "../backends.h"
#include "../ciphertext_components.h"

namespace {

using fhelium::ckks::ThreeComponentMultiplyOutput;
using fhelium::ckks::TwoComponentMultiplyInputs;

constexpr const char* kOperation = "multiply_two_component_ntt_montgomery";

void check_cuda_status(const cudaError_t status,
                       const char* operation,
                       const char* action) {
  TORCH_CHECK(status == cudaSuccess,
              operation,
              " could not ",
              action,
              ": ",
              cudaGetErrorString(status));
}

template <typename scalar_t, typename offsets_t>
__global__ void fused_scalar_kernel(
    RnsRowsAccessor32<scalar_t, offsets_t> d0,
    RnsRowsAccessor32<scalar_t, offsets_t> d1,
    RnsRowsAccessor32<scalar_t, offsets_t> d2,
    const RnsRowsAccessor32<scalar_t, offsets_t> lhs0,
    const RnsRowsAccessor32<scalar_t, offsets_t> lhs1,
    const RnsRowsAccessor32<scalar_t, offsets_t> rhs0,
    const RnsRowsAccessor32<scalar_t, offsets_t> rhs1,
    const CudaTensorAccessor32<scalar_t, 2> params) {
  const int row = blockIdx.z;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (coefficient >= lhs0.size(2)) return;

  const scalar_t modulus_lo = params[RNS_PARAM_MODULUS_LO][row];
  const scalar_t modulus_hi = params[RNS_PARAM_MODULUS_HI][row];
  const scalar_t neg_inv_modulus_lo = params[RNS_PARAM_NEG_INV_MODULUS_LO][row];
  const scalar_t neg_inv_modulus_hi = params[RNS_PARAM_NEG_INV_MODULUS_HI][row];
  const scalar_t a0 = lhs0[batch][row][coefficient];
  const scalar_t a1 = lhs1[batch][row][coefficient];
  const scalar_t b0 = rhs0[batch][row][coefficient];
  const scalar_t b1 = rhs1[batch][row][coefficient];
  d0[batch][row][coefficient] = montgomery_mul(
      a0, b0, modulus_lo, modulus_hi, neg_inv_modulus_lo, neg_inv_modulus_hi);
  const scalar_t cross01 = montgomery_mul(
      a0, b1, modulus_lo, modulus_hi, neg_inv_modulus_lo, neg_inv_modulus_hi);
  const scalar_t cross10 = montgomery_mul(
      a1, b0, modulus_lo, modulus_hi, neg_inv_modulus_lo, neg_inv_modulus_hi);
  d1[batch][row][coefficient] =
      add_lazy_residues(cross01, cross10, params[RNS_PARAM_TWICE_MODULUS][row]);
  d2[batch][row][coefficient] = montgomery_mul(
      a1, b1, modulus_lo, modulus_hi, neg_inv_modulus_lo, neg_inv_modulus_hi);
}

template <typename scalar_t>
void launch(const TwoComponentMultiplyInputs& inputs,
            const ThreeComponentMultiplyOutput& output,
            const torch::Tensor& params) {
  const int device = inputs.lhs0.device().index();
  check_cuda_status(fhelium::gpu::set_device(device),
                    kOperation,
                    "select the input CUDA device");
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{
      inputs.lhs0.size(0), inputs.lhs0.size(1), inputs.lhs0.size(2)};
  dispatch_rns_rows32<scalar_t>(
      [&](auto d0_view,
          auto d1_view,
          auto d2_view,
          auto lhs0_view,
          auto lhs1_view,
          auto rhs0_view,
          auto rhs1_view) {
        fhelium_launch(
            fused_scalar_kernel<scalar_t, decltype(d0_view.offsets)>,
            fhelium::work::tiled(planes),
            stream,
            [&](fhelium::describe::Work& work) {
              const fhelium::describe::Operands operands{inputs.lhs0.tensor,
                                                         inputs.lhs1.tensor,
                                                         inputs.rhs0.tensor,
                                                         inputs.rhs1.tensor,
                                                         output.d0.tensor,
                                                         output.d1.tensor,
                                                         output.d2.tensor};
              work.add(fhelium::work::tensor_product(
                           planes, sizeof(scalar_t), operands.bytes()),
                       operands);
            },
            d0_view,
            d1_view,
            d2_view,
            lhs0_view,
            lhs1_view,
            rhs0_view,
            rhs1_view,
            FHELIUM_CUDA_ACCESSOR32(params, scalar_t, 2));
      },
      output.d0,
      output.d1,
      output.d2,
      inputs.lhs0,
      inputs.lhs1,
      inputs.rhs0,
      inputs.rhs1);
}

void multiply_two_component_out_cuda(const torch::Tensor lhs_components,
                                     const torch::Tensor rhs_components,
                                     const torch::Tensor rns_params,
                                     torch::Tensor out) {
  const auto inputs = fhelium::ckks::check_two_component_multiply_inputs(
      lhs_components, rhs_components, rns_params, kOperation);
  const auto output = fhelium::ckks::three_component_output(out);
  if (lhs_components.scalar_type() == torch::kInt32) {
    launch<int32_t>(inputs, output, rns_params);
  } else {
    launch<int64_t>(inputs, output, rns_params);
  }
}

}  // namespace

namespace fhelium::ckks::gpu {

void multiply_two_component_ntt_montgomery_out(const at::Tensor& lhs_components,
                                               const at::Tensor& rhs_components,
                                               const at::Tensor& rns_params,
                                               at::Tensor& out) {
  ::multiply_two_component_out_cuda(
      lhs_components, rhs_components, rns_params, out);
}

}  // namespace fhelium::ckks::gpu

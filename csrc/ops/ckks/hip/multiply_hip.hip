#include <torch/torch.h>

#include <hip/hip_runtime.h>

#include <cstdint>

#include "../../common/hip/kernel_support.hpp"
#include "../../common/montgomery.hpp"
#include "../backends.h"
#include "../ciphertext_components.h"

namespace {

using fhelium::ckks::ThreeComponentMultiplyOutput;
using fhelium::ckks::TwoComponentMultiplyInputs;

constexpr const char* kOperation = "multiply_two_component_ntt_montgomery";

void check_hip_status(const hipError_t status,
                      const char* operation,
                      const char* action) {
  TORCH_CHECK(status == hipSuccess,
              operation,
              " could not ",
              action,
              ": ",
              hipGetErrorString(status));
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
    const HipTensorAccessor32<scalar_t, 2> params) {
  const int row = blockIdx.x;
  const int coefficient = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.z;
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
  check_hip_status(
      hipSetDevice(device), kOperation, "select the input CUDA device");
  auto stream = c10::hip::getCurrentHIPStream(device);
  const dim3 grid(inputs.lhs0.size(1),
                  (inputs.lhs0.size(2) + kHipBlockSize - 1) / kHipBlockSize,
                  inputs.lhs0.size(0));
  dispatch_rns_rows32<scalar_t>(
      [&](auto d0_view,
          auto d1_view,
          auto d2_view,
          auto lhs0_view,
          auto lhs1_view,
          auto rhs0_view,
          auto rhs1_view) {
        fused_scalar_kernel<scalar_t><<<grid, kHipBlockSize, 0, stream>>>(
            d0_view,
            d1_view,
            d2_view,
            lhs0_view,
            lhs1_view,
            rhs0_view,
            rhs1_view,
            FHELIUM_HIP_ACCESSOR32(params, scalar_t, 2));
      },
      output.d0,
      output.d1,
      output.d2,
      inputs.lhs0,
      inputs.lhs1,
      inputs.rhs0,
      inputs.rhs1);
}

void multiply_two_component_out_hip(const torch::Tensor lhs_components,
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
  ::multiply_two_component_out_hip(
      lhs_components, rhs_components, rns_params, out);
}

}  // namespace fhelium::ckks::gpu

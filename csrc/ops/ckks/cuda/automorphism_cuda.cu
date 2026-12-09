#include <torch/torch.h>

#include "../../common/cuda/kernel_support.cuh"
#include "../../common/montgomery.hpp"
#include "../../common/rns_batch.h"
#include "../../common/rns_parameters.h"
#include "../backends.h"

namespace {

// Galois automorphism representation requirements. Input is integral CUDA
// [*batch, limb, coefficient_or_ntt_index]; output is newly allocated with the
// same shape, dtype/device, prime rows, domain, representation, and lazy
// or standard range. source_indices is int32 [N] destination-to-source order.
// The coefficient variant also consumes int8 source_sign [N] and integral
// twice_modulus [limb] to implement $\sigma_g:X\mapsto X^g$ modulo $X^N+1$;
// it returns standard residues. The NTT variant is a pure gather of NTT
// evaluations. All inputs are read-only and no output aliases an input.
template <typename scalar_t>
__global__ void coefficient_galois_automorphism_kernel(
    CudaTensorAccessor32<scalar_t, 3> out,
    const CudaTensorAccessor32<scalar_t, 3> residues,
    const CudaTensorAccessor32<int32_t, 1> source_indices,
    const CudaTensorAccessor32<int8_t, 1> source_sign,
    const CudaTensorAccessor32<scalar_t, 1> twice_modulus) {
  const int row = blockIdx.z;
  const int destination = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (destination >= residues.size(2)) return;
  scalar_t value = residues[batch][row][source_indices[destination]];
  if (source_sign[destination] == static_cast<int8_t>(-1)) value = -value;
  value = shift_residue_positive(value, twice_modulus[row]);
  out[batch][row][destination] = reduce_lazy_residue(value, twice_modulus[row]);
}

template <typename scalar_t>
__global__ void ntt_galois_automorphism_kernel(
    CudaTensorAccessor32<scalar_t, 3> out,
    const CudaTensorAccessor32<scalar_t, 3> residues,
    const CudaTensorAccessor32<int32_t, 1> source_indices) {
  const int row = blockIdx.z;
  const int destination = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (destination >= residues.size(2)) return;
  const int source = source_indices[destination];
  CUDA_KERNEL_ASSERT(source >= 0 && source < residues.size(2));
  out[batch][row][destination] = residues[batch][row][source];
}

template <typename scalar_t>
__global__ void add_ntt_galois_automorphism_kernel(
    CudaTensorAccessor32<scalar_t, 3> target,
    const CudaTensorAccessor32<scalar_t, 3> residues,
    const CudaTensorAccessor32<int32_t, 1> source_indices,
    const CudaTensorAccessor32<scalar_t, 2> params) {
  const int row = blockIdx.z;
  const int destination = blockIdx.y * blockDim.x + threadIdx.x;
  const int batch = blockIdx.x;
  if (destination >= residues.size(2)) return;
  const int source = source_indices[destination];
  target[batch][row][destination] =
      add_lazy_residues(target[batch][row][destination],
                        residues[batch][row][source],
                        params[RNS_PARAM_TWICE_MODULUS][row]);
}

void validate_automorphism(const torch::Tensor& residues,
                           const torch::Tensor& source_indices,
                           const char* operation) {
  TORCH_CHECK(
      source_indices.dim() == 1 && source_indices.size(0) == residues.size(2),
      operation,
      " source index count must match coefficient count");
}

void apply_coefficient_galois_automorphism_cuda(
    const torch::Tensor residues,
    const torch::Tensor source_indices,
    const torch::Tensor source_sign,
    const torch::Tensor twice_modulus,
    torch::Tensor& out) {
  const auto input = view_rns_batch_3d(residues, "residues");
  auto output = view_rns_batch_3d(out, "out");
  validate_automorphism(
      input, source_indices, "apply_coefficient_galois_automorphism");
  TORCH_CHECK(source_sign.dim() == 1 && source_sign.size(0) == input.size(2),
              "apply_coefficient_galois_automorphism source sign count must "
              "match coefficient count");
  check_rns_row_vector(twice_modulus,
                       input.size(1),
                       "apply_coefficient_galois_automorphism",
                       "twice_modulus");
  const int device = residues.device().index();
  fhelium::gpu::set_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{
      input.size(0), input.size(1), input.size(2)};
  const auto config = fhelium::work::tiled(planes);
  AT_DISPATCH_INTEGRAL_TYPES(
      residues.scalar_type(), "apply_coefficient_galois_automorphism", [&] {
        fhelium_launch(
            coefficient_galois_automorphism_kernel<scalar_t>,
            config,
            stream,
            [&](fhelium::describe::Work& work) {
              const fhelium::describe::Operands operands{
                  output, input, source_indices, source_sign};
              work.add(fhelium::work::galois_automorphism(
                           fhelium::work::Galois::coefficient,
                           planes,
                           sizeof(scalar_t),
                           operands.bytes()),
                       operands);
            },
            FHELIUM_CUDA_ACCESSOR32(output, scalar_t, 3),
            FHELIUM_CUDA_ACCESSOR32(input, scalar_t, 3),
            FHELIUM_CUDA_ACCESSOR32(source_indices, int32_t, 1),
            FHELIUM_CUDA_ACCESSOR32(source_sign, int8_t, 1),
            FHELIUM_CUDA_ACCESSOR32(twice_modulus, scalar_t, 1));
      });
}

void apply_ntt_galois_automorphism_cuda(const torch::Tensor residues_ntt,
                                        const torch::Tensor source_indices,
                                        torch::Tensor& out) {
  const auto input = view_rns_batch_3d(residues_ntt, "residues_ntt");
  auto output = view_rns_batch_3d(out, "out");
  validate_automorphism(input, source_indices, "apply_ntt_galois_automorphism");
  TORCH_CHECK(source_indices.scalar_type() == torch::kInt32 &&
                  source_indices.device() == residues_ntt.device(),
              "apply_ntt_galois_automorphism indices must be int32 on the "
              "operand device");
  const int device = residues_ntt.device().index();
  fhelium::gpu::set_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{
      input.size(0), input.size(1), input.size(2)};
  const auto config = fhelium::work::tiled(planes);
  AT_DISPATCH_INTEGRAL_TYPES(
      residues_ntt.scalar_type(), "apply_ntt_galois_automorphism", [&] {
        fhelium_launch(
            ntt_galois_automorphism_kernel<scalar_t>,
            config,
            stream,
            [&](fhelium::describe::Work& work) {
              const fhelium::describe::Operands operands{
                  output, input, source_indices};
              work.add(
                  fhelium::work::galois_automorphism(fhelium::work::Galois::ntt,
                                                     planes,
                                                     sizeof(scalar_t),
                                                     operands.bytes()),
                  operands);
            },
            FHELIUM_CUDA_ACCESSOR32(output, scalar_t, 3),
            FHELIUM_CUDA_ACCESSOR32(input, scalar_t, 3),
            FHELIUM_CUDA_ACCESSOR32(source_indices, int32_t, 1));
      });
}

void add_ntt_galois_automorphism_cuda(torch::Tensor& target,
                                      const torch::Tensor residues_ntt,
                                      const torch::Tensor source_indices,
                                      const torch::Tensor rns_params) {
  const auto input = view_rns_batch_3d(residues_ntt, "residues_ntt");
  auto output = view_rns_batch_3d(target, "target");
  validate_automorphism(input, source_indices, "add_ntt_galois_automorphism_");
  TORCH_CHECK(target.sizes() == residues_ntt.sizes() &&
                  target.scalar_type() == residues_ntt.scalar_type() &&
                  target.device() == residues_ntt.device() &&
                  source_indices.scalar_type() == torch::kInt32 &&
                  source_indices.device() == residues_ntt.device() &&
                  rns_params.device() == residues_ntt.device() &&
                  rns_params.dim() == 2 && rns_params.size(1) == input.size(1),
              "add_ntt_galois_automorphism_ requires matching target and "
              "residues, int32 indices and one parameter column per row");
  const int device = residues_ntt.device().index();
  fhelium::gpu::set_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  const fhelium::work::Planes planes{
      input.size(0), input.size(1), input.size(2)};
  const auto config = fhelium::work::tiled(planes);
  AT_DISPATCH_INTEGRAL_TYPES(
      residues_ntt.scalar_type(), "add_ntt_galois_automorphism_", [&] {
        fhelium_launch(
            add_ntt_galois_automorphism_kernel<scalar_t>,
            config,
            stream,
            [&](fhelium::describe::Work& work) {
              const fhelium::describe::Operands operands{
                  output, input, source_indices};
              work.add(fhelium::work::galois_automorphism(
                           fhelium::work::Galois::add_ntt,
                           planes,
                           sizeof(scalar_t),
                           operands.bytes()),
                       operands);
            },
            FHELIUM_CUDA_ACCESSOR32(output, scalar_t, 3),
            FHELIUM_CUDA_ACCESSOR32(input, scalar_t, 3),
            FHELIUM_CUDA_ACCESSOR32(source_indices, int32_t, 1),
            FHELIUM_CUDA_ACCESSOR32(rns_params, scalar_t, 2));
      });
}

}  // namespace

namespace fhelium::ckks::gpu {

void apply_coefficient_galois_automorphism_out(const at::Tensor& residues,
                                               const at::Tensor& source_indices,
                                               const at::Tensor& source_sign,
                                               const at::Tensor& twice_modulus,
                                               at::Tensor& out) {
  ::apply_coefficient_galois_automorphism_cuda(
      residues, source_indices, source_sign, twice_modulus, out);
}

void apply_ntt_galois_automorphism_out(const at::Tensor& residues_ntt,
                                       const at::Tensor& source_indices,
                                       at::Tensor& out) {
  ::apply_ntt_galois_automorphism_cuda(residues_ntt, source_indices, out);
}

void add_ntt_galois_automorphism_(at::Tensor& target,
                                  const at::Tensor& residues_ntt,
                                  const at::Tensor& source_indices,
                                  const at::Tensor& rns_params) {
  ::add_ntt_galois_automorphism_cuda(
      target, residues_ntt, source_indices, rns_params);
}

}  // namespace fhelium::ckks::gpu

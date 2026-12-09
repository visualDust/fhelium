#pragma once

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/torch.h>
#include "../launch.h"
#include "device_guard.h"

// Shared CUDA launch and tensor-access helpers for native operator kernels.
constexpr int kCudaBlockSize = 256;

template <typename scalar_t, int dimension>
using CudaTensorAccessor32 = torch::
    PackedTensorAccessor32<scalar_t, dimension, torch::RestrictPtrTraits>;

#define FHELIUM_CUDA_ACCESSOR32(tensor, scalar_t, dimension) \
  tensor.packed_accessor32<scalar_t, dimension, torch::RestrictPtrTraits>()

template <typename scalar_t>
inline fhelium::work::Planes planes_of(
    const CudaTensorAccessor32<scalar_t, 3>& values) {
  return {values.size(0), values.size(1), values.size(2)};
}

// Work of `stages` butterfly stages applied in place to the [batch, row,
// coefficient] operand `values`, reading `twiddle_words` twiddle words per
// row (fhelium::work::ntt_stages).
template <typename scalar_t>
inline void describe_ntt_stages(fhelium::describe::Work& work,
                                const CudaTensorAccessor32<scalar_t, 3>& values,
                                int64_t stages,
                                const void* twiddles,
                                int64_t twiddle_words) {
  work.add(fhelium::work::ntt_stages(
               planes_of(values), stages, twiddle_words, sizeof(scalar_t)),
           {values.data(), twiddles});
}

// Work of a coefficient-wise kernel over `values` with `modmuls` modular
// multiplications per coefficient, in place or from `source`
// (fhelium::work::coefficients).
template <typename scalar_t>
inline void describe_coefficients(
    fhelium::describe::Work& work,
    const CudaTensorAccessor32<scalar_t, 3>& values,
    int64_t modmuls,
    const scalar_t* source = nullptr) {
  work.add(fhelium::work::coefficients(
               planes_of(values), modmuls, source != nullptr, sizeof(scalar_t)),
           {values.data(), source});
}

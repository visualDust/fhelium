#pragma once

// Device selection of native CUDA launch code. A recording launch description
// (fhelium/describe.h) runs the launch code on meta Tensors, whose device
// index is -1; it selects no device and launches nothing.

#include <c10/core/Device.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <optional>

namespace fhelium::gpu {

inline cudaError_t set_device(int device) {
  return device >= 0 ? cudaSetDevice(device) : cudaSuccess;
}

// The argument of an OptionalCUDAGuard for the device of a Tensor.
inline std::optional<c10::Device> cuda_device(c10::Device device) {
  return device.is_cuda() ? std::optional<c10::Device>(device) : std::nullopt;
}

}  // namespace fhelium::gpu

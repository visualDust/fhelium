#pragma once

// The device properties that PyTorch caches per device. ATen/cuda headers also
// require the cuBLAS and cuSPARSE development headers, so the accessor is
// declared here.

#include <c10/core/Device.h>
#include <c10/macros/Export.h>
#include <cuda_runtime_api.h>

namespace at::cuda {
TORCH_CUDA_CPP_API cudaDeviceProp* getDeviceProperties(c10::DeviceIndex device);
}  // namespace at::cuda

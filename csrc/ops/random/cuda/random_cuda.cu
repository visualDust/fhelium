#include <ATen/Dispatch.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include "../../common/backend_dispatch.h"
#include "../../common/cuda/device_properties.h"
#include "../../common/launch.h"
#include "../backends.h"
#include "../random_core.h"

#define FHELIUM_RANDOM_GPU_STREAM(device) \
  c10::cuda::getCurrentCUDAStream(device).stream()
namespace fhelium::random::gpu::detail_cuda {
// Grids span the multiprocessors of the executing or described device.
inline int multiprocessor_count(int device) {
  return static_cast<int>(fhelium::describe::multiprocessors(
      at::cuda::getDeviceProperties(static_cast<c10::DeviceIndex>(device))
          ->multiProcessorCount));
}
}  // namespace fhelium::random::gpu::detail_cuda

#define FHELIUM_RANDOM_GPU_SM_COUNT(device) \
  ::fhelium::random::gpu::detail_cuda::multiprocessor_count(device)
#define FHELIUM_RANDOM_GPU_CHECK_LAUNCH() C10_CUDA_KERNEL_LAUNCH_CHECK()

namespace fhelium::random::gpu {
#include "../random_gpu.inl"
}  // namespace fhelium::random::gpu

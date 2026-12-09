#include <c10/cuda/CUDAGuard.h>
#include "../../common/cuda/kernel_support.cuh"

#define FHELIUM_RESCALE_DEVICE_GUARD(device) \
  const c10::cuda::OptionalCUDAGuard guard(fhelium::gpu::cuda_device(device))
#define FHELIUM_RESCALE_STREAM(device) \
  c10::cuda::getCurrentCUDAStream(device).stream()
#define FHELIUM_RESCALE_CHECK_LAUNCH() C10_CUDA_KERNEL_LAUNCH_CHECK()
#include "../rescale_gpu.inl"

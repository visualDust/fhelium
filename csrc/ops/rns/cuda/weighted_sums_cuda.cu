#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "../../common/cuda/device_guard.h"

#include "../backends.h"
#include "../weighted_sums_kernels.hpp"

namespace fhelium::rns::gpu {

void montgomery_weighted_sums_out(const WeightedSumOperands& sums,
                                  const at::Tensor& rns_params,
                                  at::Tensor& out) {
  const c10::cuda::OptionalCUDAGuard guard(
      fhelium::gpu::cuda_device(out.device()));
  const auto stream = at::cuda::getCurrentCUDAStream(out.device().index());
  weighted_sums::launch<480>(sums, rns_params, out, stream.stream(), [] {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

}  // namespace fhelium::rns::gpu

#include <c10/hip/HIPStream.h>

#include "../../common/hip/kernel_support.hpp"
#include "../backends.h"
#include "../weighted_sums_kernels.hpp"

namespace fhelium::rns::gpu {

void montgomery_weighted_sums_out(const WeightedSumOperands& sums,
                                  const at::Tensor& rns_params,
                                  at::Tensor& out) {
  const int device = out.device().index();
  hipSetDevice(device);
  const auto stream = c10::hip::getCurrentHIPStream(device);
  weighted_sums::launch<480>(
      sums, rns_params, out, stream.stream(), check_hip_launch);
}

}  // namespace fhelium::rns::gpu

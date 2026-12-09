// Host storage for pinned values and reusable transfer buffers.
#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/ops/from_blob.h>
#include <torch/library.h>

#ifdef FHELIUM_WITH_CUDA
#include <cuda_runtime_api.h>

namespace {
at::Tensor empty_pinned_like(const at::Tensor& source) {
  TORCH_CHECK(source.layout() == at::kStrided,
              "Pinned storage requires a strided tensor");
  const auto bytes = at::detail::computeStorageNbytes(
      source.sizes(), source.strides(), source.element_size());
  auto options = source.options().device(at::kCPU).requires_grad(false);
  if (bytes == 0) {
    return at::empty_strided(
        source.sizes(), source.strides(), options.pinned_memory(true));
  }
  void* data = nullptr;
  const auto status = cudaHostAlloc(&data, bytes, cudaHostAllocPortable);
  TORCH_CHECK(status == cudaSuccess,
              "Cannot allocate pinned host storage: ",
              cudaGetErrorString(status));
  // Each storage owns its allocation. Views retain that ownership, and the
  // allocation is returned to CUDA when the last storage reference is released.
  return at::from_blob(
      data,
      source.sizes(),
      source.strides(),
      [](void* ptr) { cudaFreeHost(ptr); },
      options);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(fhelium, m) {
  m.def("empty_pinned_like(Tensor source) -> Tensor", &empty_pinned_like);
}
#endif

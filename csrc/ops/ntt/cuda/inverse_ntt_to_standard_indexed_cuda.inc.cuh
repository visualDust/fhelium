#pragma once

// Public indexed radix-2 inverse NTT standard-output entry points.

// ----------------------------------------------------------------------
// Inverse NTT with standard output in [0, q_i)
// -------------------------------------------------------------------

template <typename scalar_t>
void launch_inverse_ntt_to_standard_indexed_cuda(
    torch::Tensor a,
    const torch::Tensor even_indices,
    const torch::Tensor odd_indices,
    const torch::Tensor inverse_twiddles,
    const torch::Tensor rns_params) {
  const auto params_acc = FHELIUM_CUDA_ACCESSOR32(rns_params, scalar_t, 2);
  // Retrieve the device index, then set the corresponding device and stream.
  auto device_id = a.device().index();
  fhelium::gpu::set_device(device_id);

  // Use a preallocated pytorch stream.
  auto stream = at::cuda::getCurrentCUDAStream(device_id);

  // The problem dimension.
  // Be careful. even_indices and odd_indices has half the length of the a.
  const auto C = a.size(1);
  const auto B = a.size(0);
  const auto logN = even_indices.size(0);
  const auto N_half = even_indices.size(1);
  const auto N = a.size(2);

  int dim_block = kCudaBlockSize;
  const int ntt_block = std::min<int64_t>(kCudaBlockSize, N_half);
  dim3 dim_grid_ntt(B, (N_half + kCudaBlockSize - 1) / kCudaBlockSize, C);
  dim3 to_montgomery_grid(B, N / kCudaBlockSize, C);

  // make the packed accessors.
  auto a_acc = FHELIUM_CUDA_ACCESSOR32(a, scalar_t, 3);
  const auto even_acc = FHELIUM_CUDA_ACCESSOR32(even_indices, int, 2);
  const auto odd_acc = FHELIUM_CUDA_ACCESSOR32(odd_indices, int, 2);
  const auto inverse_twiddles_acc =
      FHELIUM_CUDA_ACCESSOR32(inverse_twiddles, scalar_t, 3);

  for (int i = 0; i < logN; ++i) {
    fhelium_launch(
        inverse_ntt_indexed_stage_kernel<scalar_t>,
        dim_grid_ntt,
        ntt_block,
        0,
        stream,
        [&](fhelium::describe::Work& work) {
          describe_ntt_stages(work,
                              a_acc,
                              1,
                              inverse_twiddles_acc.data(),
                              int64_t{a.size(2)} / 2);
        },
        a_acc,
        even_acc,
        odd_acc,
        inverse_twiddles_acc,
        params_acc,
        i);
  }

  // Normalize, Exit and Reduce.
  fhelium_launch(
      inverse_ntt_normalize_to_standard_kernel<scalar_t>,
      to_montgomery_grid,
      dim_block,
      0,
      stream,
      [&](fhelium::describe::Work& work) {
        describe_coefficients(work, a_acc, 2);
      },
      a_acc,
      params_acc);
}

void inverse_ntt_to_standard_indexed_inplace_cuda(
    torch::Tensor a,
    const torch::Tensor even_indices,
    const torch::Tensor odd_indices,
    const torch::Tensor inverse_twiddles,
    const torch::Tensor rns_params) {
  auto batch_rows = view_rns_batch_3d(a, "montgomery_residues");
  // Dispatch to the correct data type.
  AT_DISPATCH_INTEGRAL_TYPES(
      a.scalar_type(), "inverse_ntt_to_standard_indexed_cuda", ([&] {
        launch_inverse_ntt_to_standard_indexed_cuda<scalar_t>(batch_rows,
                                                              even_indices,
                                                              odd_indices,
                                                              inverse_twiddles,
                                                              rns_params);
      }));
}

#pragma once

// Public standard-to-Montgomery conversion plus indexed radix-2 NTT entry
// points.

//------------------------------------------------------------------
// Standard-to-Montgomery forward NTT
//------------------------------------------------------------------

template <typename scalar_t>
void launch_forward_ntt_to_montgomery_indexed_inplace_cuda(
    torch::Tensor a,
    const torch::Tensor even_indices,
    const torch::Tensor odd_indices,
    const torch::Tensor forward_twiddles,
    const torch::Tensor rns_params) {
  const auto params_acc = FHELIUM_CUDA_ACCESSOR32(rns_params, scalar_t, 2);
  // Retrieve device idx and stream.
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

  auto a_acc = FHELIUM_CUDA_ACCESSOR32(a, scalar_t, 3);
  const auto even_acc = FHELIUM_CUDA_ACCESSOR32(even_indices, int, 2);
  const auto odd_acc = FHELIUM_CUDA_ACCESSOR32(odd_indices, int, 2);
  const auto forward_twiddles_acc =
      FHELIUM_CUDA_ACCESSOR32(forward_twiddles, scalar_t, 3);

  // Convert the source residues to Montgomery representation.
  fhelium_launch(
      ntt_to_montgomery_inplace_kernel<scalar_t>,
      to_montgomery_grid,
      dim_block,
      0,
      stream,
      [&](fhelium::describe::Work& work) {
        describe_coefficients(work, a_acc, 1);
      },
      a_acc,
      params_acc);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // ntt.
  for (int i = 0; i < logN; ++i) {
    fhelium_launch(
        forward_ntt_indexed_stage_kernel<scalar_t>,
        dim_grid_ntt,
        ntt_block,
        0,
        stream,
        [&](fhelium::describe::Work& work) {
          describe_ntt_stages(work,
                              a_acc,
                              1,
                              forward_twiddles_acc.data(),
                              int64_t{a.size(2)} / 2);
        },
        a_acc,
        even_acc,
        odd_acc,
        forward_twiddles_acc,
        params_acc,
        i);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

template <typename scalar_t>
void launch_forward_ntt_to_montgomery_indexed_out_cuda(
    const torch::Tensor a,
    torch::Tensor out,
    const torch::Tensor even_indices,
    const torch::Tensor odd_indices,
    const torch::Tensor forward_twiddles,
    const torch::Tensor rns_params) {
  const auto params_acc = FHELIUM_CUDA_ACCESSOR32(rns_params, scalar_t, 2);
  auto device_id = a.device().index();
  fhelium::gpu::set_device(device_id);

  auto stream = at::cuda::getCurrentCUDAStream(device_id);

  const auto C = a.size(1);
  const auto B = a.size(0);
  const auto logN = even_indices.size(0);
  const auto N_half = even_indices.size(1);
  const auto N = a.size(2);

  int dim_block = kCudaBlockSize;
  const int ntt_block = std::min<int64_t>(kCudaBlockSize, N_half);
  dim3 dim_grid_ntt(B, (N_half + kCudaBlockSize - 1) / kCudaBlockSize, C);
  dim3 to_montgomery_grid(B, N / kCudaBlockSize, C);

  const auto a_acc = FHELIUM_CUDA_ACCESSOR32(a, scalar_t, 3);
  auto out_acc = FHELIUM_CUDA_ACCESSOR32(out, scalar_t, 3);
  const auto even_acc = FHELIUM_CUDA_ACCESSOR32(even_indices, int, 2);
  const auto odd_acc = FHELIUM_CUDA_ACCESSOR32(odd_indices, int, 2);
  const auto forward_twiddles_acc =
      FHELIUM_CUDA_ACCESSOR32(forward_twiddles, scalar_t, 3);

  // First stage is src -> out, so functional standard-to-Montgomery NTT avoids
  // cloning the source ciphertext shard before the subsequent in-place NTT
  // stages.
  fhelium_launch(
      ntt_to_montgomery_out_kernel<scalar_t>,
      to_montgomery_grid,
      dim_block,
      0,
      stream,
      [&](fhelium::describe::Work& work) {
        describe_coefficients(work, out_acc, 1, a_acc.data());
      },
      out_acc,
      a_acc,
      params_acc);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  for (int i = 0; i < logN; ++i) {
    fhelium_launch(
        forward_ntt_indexed_stage_kernel<scalar_t>,
        dim_grid_ntt,
        ntt_block,
        0,
        stream,
        [&](fhelium::describe::Work& work) {
          describe_ntt_stages(work,
                              out_acc,
                              1,
                              forward_twiddles_acc.data(),
                              int64_t{a.size(2)} / 2);
        },
        out_acc,
        even_acc,
        odd_acc,
        forward_twiddles_acc,
        params_acc,
        i);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void forward_ntt_to_montgomery_indexed_inplace_cuda(
    torch::Tensor a,
    const torch::Tensor even_indices,
    const torch::Tensor odd_indices,
    const torch::Tensor forward_twiddles,
    const torch::Tensor rns_params) {
  auto batch_rows = view_rns_batch_3d(a, "standard_residues");
  // Dispatch to the correct data type.
  AT_DISPATCH_INTEGRAL_TYPES(
      a.scalar_type(), "forward_ntt_to_montgomery_indexed_inplace_cuda", ([&] {
        launch_forward_ntt_to_montgomery_indexed_inplace_cuda<scalar_t>(
            batch_rows,
            even_indices,
            odd_indices,
            forward_twiddles,
            rns_params);
      }));
}

void forward_ntt_to_montgomery_indexed_out_cuda(
    const torch::Tensor a,
    const torch::Tensor even_indices,
    const torch::Tensor odd_indices,
    const torch::Tensor forward_twiddles,
    const torch::Tensor rns_params,
    torch::Tensor out) {
  const auto batch_rows = view_rns_batch_3d(a, "standard_residues");
  auto out_batch_rows = view_rns_batch_3d(out, "out");
  AT_DISPATCH_INTEGRAL_TYPES(
      a.scalar_type(), "forward_ntt_to_montgomery_indexed_cuda", ([&] {
        launch_forward_ntt_to_montgomery_indexed_out_cuda<scalar_t>(
            batch_rows,
            out_batch_rows,
            even_indices,
            odd_indices,
            forward_twiddles,
            rns_params);
      }));
}

#include <ATen/Dispatch.h>
#include "../common/montgomery.hpp"
#include "../common/rns_batch.h"
#include "../common/rns_parameters.h"
#include "rescale.h"

namespace fhelium::rns::gpu {
namespace {
template <typename T, bool Gather>
__global__ void rescale_rows_kernel(RnsRowsAccessor32<T> out,
                                    const RnsRowsAccessor32<T> source,
                                    const T* parameters,
                                    int64_t param_stride,
                                    int64_t row_stride,
                                    const int64_t* drop_positions,
                                    const int64_t* keep_positions,
                                    const int64_t* target_positions,
                                    int64_t kept,
                                    const T* restore,
                                    const T* inverse,
                                    int64_t inverse_stride,
                                    bool coefficient) {
  const int row = blockIdx.z;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= out.size(2)) return;
  const int selected =
      Gather ? drop_positions[row]
             : rescale_source_row(keep_positions, target_positions, kept, row);
  const T* p = parameters + row * row_stride;
  const T twice = p[RNS_PARAM_TWICE_MODULUS * param_stride];
  const auto mul = [=](T a, T b) {
    return montgomery_mul(a,
                          b,
                          p[RNS_PARAM_MODULUS_LO * param_stride],
                          p[RNS_PARAM_MODULUS_HI * param_stride],
                          p[RNS_PARAM_NEG_INV_MODULUS_LO * param_stride],
                          p[RNS_PARAM_NEG_INV_MODULUS_HI * param_stride]);
  };
  T value = selected < 0 ? T(0) : source[blockIdx.x][selected][c];
  if (restore && selected >= 0)
    value = reduce_lazy_residue(mul(value, restore[selected]), twice);
  if constexpr (!Gather) {
    value = add_lazy_residues(out[blockIdx.x][row][c],
                              mul(value, inverse[row * inverse_stride]),
                              twice);
    if (coefficient) value = reduce_lazy_residue(value, twice);
  }
  out[blockIdx.x][row][c] = value;
}

template <typename T, bool Gather>
void rescale_rows(const at::Tensor& source,
                  const RescaleTables& tables,
                  bool coefficient,
                  at::Tensor& output) {
  const auto src = view_rns_rows(source, "source");
  const auto dst = view_rns_rows(output, "output");
  const auto& params =
      Gather ? tables.dropped_parameters : tables.target_parameters;
  const ::fhelium::work::Planes planes{dst.size(0), dst.size(1), dst.size(2)};
  FHELIUM_RESCALE_DEVICE_GUARD(source.device());
  const auto stream = FHELIUM_RESCALE_STREAM(source.device().index());
  fhelium_launch(
      rescale_rows_kernel<T, Gather>,
      ::fhelium::work::tiled(planes),
      stream,
      [&](fhelium::describe::Work& work) {
        const fhelium::describe::Operands operands{source, output, params};
        work.add(::fhelium::work::rescale_rows(Gather,
                                               tables.restore.defined(),
                                               planes,
                                               tables.keep_positions.numel(),
                                               sizeof(T),
                                               operands.bytes()),
                 operands);
      },
      dst.accessor32<T>(),
      src.accessor32<T>(),
      params.const_data_ptr<T>(),
      params.stride(0),
      params.stride(1),
      tables.drop_positions.const_data_ptr<int64_t>(),
      tables.keep_positions.const_data_ptr<int64_t>(),
      tables.target_keep_positions.defined()
          ? tables.target_keep_positions.const_data_ptr<int64_t>()
          : nullptr,
      tables.keep_positions.numel(),
      tables.restore.defined() ? tables.restore.const_data_ptr<T>() : nullptr,
      tables.product_inverse.const_data_ptr<T>(),
      tables.product_inverse.stride(0),
      coefficient);
  FHELIUM_RESCALE_CHECK_LAUNCH();
}
}  // namespace
void rescale_gather(const at::Tensor& source,
                    const RescaleTables& tables,
                    at::Tensor& dropped) {
  AT_DISPATCH_SWITCH(
      source.scalar_type(), "rescale_gather", AT_DISPATCH_CASE(at::kInt, [&] {
        rescale_rows<scalar_t, true>(source, tables, false, dropped);
      }) AT_DISPATCH_CASE(at::kLong, [&] {
        rescale_rows<scalar_t, true>(source, tables, false, dropped);
      }));
}
void rescale_finish(const at::Tensor& source,
                    const RescaleTables& tables,
                    bool coefficient,
                    at::Tensor& out) {
  AT_DISPATCH_SWITCH(
      source.scalar_type(), "rescale_finish", AT_DISPATCH_CASE(at::kInt, [&] {
        rescale_rows<scalar_t, false>(source, tables, coefficient, out);
      }) AT_DISPATCH_CASE(at::kLong, [&] {
        rescale_rows<scalar_t, false>(source, tables, coefficient, out);
      }));
}
}  // namespace fhelium::rns::gpu

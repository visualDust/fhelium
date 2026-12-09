#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include "../../common/cpu/montgomery.h"
#include "../../common/rns_batch.h"
#include "../rescale.h"

namespace fhelium::rns::cpu {
namespace {
// Both steps traverse output rows; only the gather step has a drop-position
// map, and only the finish step reads and updates the existing correction.
template <typename T, bool Gather>
void rescale_rows(const at::Tensor& source,
                  const RescaleTables& tables,
                  bool coefficient,
                  at::Tensor& output) {
  const auto src = view_rns_rows(source, "source");
  const auto dst = view_rns_rows(output, "output");
  const auto& parameters =
      Gather ? tables.dropped_parameters : tables.target_parameters;
  const auto* params = parameters.const_data_ptr<T>();
  const auto* drop = tables.drop_positions.const_data_ptr<int64_t>();
  const auto* keep = tables.keep_positions.const_data_ptr<int64_t>();
  const auto* target =
      tables.target_keep_positions.defined()
          ? tables.target_keep_positions.const_data_ptr<int64_t>()
          : nullptr;
  const auto* restore =
      tables.restore.defined() ? tables.restore.const_data_ptr<T>() : nullptr;
  const auto* inverse = tables.product_inverse.const_data_ptr<T>();
  const auto inverse_stride = tables.product_inverse.stride(0);
  const auto* input = src.data<T>();
  auto* out = dst.data<T>();
  const int64_t n = dst.size(2), rows = dst.size(1),
                total = dst.size(0) * rows * n;
  at::parallel_for(
      0,
      total,
      fhelium::cpu::adaptive_grain(total),
      [&](int64_t begin, int64_t end) {
        while (begin < end) {
          const int64_t c = begin % n, row = begin / n % rows,
                        batch = begin / n / rows;
          const int64_t stop = std::min(end, begin + n - c);
          const int64_t selected =
              Gather ? drop[row]
                     : rescale_source_row(
                           keep, target, tables.keep_positions.numel(), row);
          const auto m = fhelium::cpu::load_constants(
              params, parameters.stride(0), parameters.stride(1), row);
          for (int64_t i = begin; i < stop; ++i) {
            const auto column = c + i - begin;
            T value =
                selected < 0
                    ? T(0)
                    : input[src.batch_offset(batch) + selected * src.stride(1) +
                            column * src.stride(2)];
            if (restore && selected >= 0)
              value = fhelium::cpu::multiply(value, restore[selected], m);
            const int64_t index = dst.batch_offset(batch) +
                                  row * dst.stride(1) + column * dst.stride(2);
            if constexpr (!Gather) {
              value = fhelium::cpu::add_lazy(
                  out[index],
                  fhelium::cpu::multiply(
                      value, inverse[row * inverse_stride], m),
                  m.twice_modulus);
              if (coefficient)
                value =
                    fhelium::cpu::reduce_to_standard(value, m.twice_modulus);
            }
            out[index] = value;
          }
          begin = stop;
        }
      });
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
}  // namespace fhelium::rns::cpu

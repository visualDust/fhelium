#include <ATen/Dispatch.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/Parallel.h>
#include <torch/torch.h>

#include <algorithm>
#include <optional>

#include "../../common/cpu/montgomery.h"
#include "../../common/rns_batch.h"
#include "../backends.h"
#include "tensor_validation.h"

namespace {

using fhelium::ckks::cpu::check_cpu_peer;

enum class PlaintextLayout : int { kDense, kCyclic, kContiguous, kStrided };

// Ciphertext, plaintext and implicit rows share one batch; repeated batch
// axes have stride zero. Strided plaintexts read implicit [batch, limb, 1]
// values at positions outside their support.
template <typename scalar_t, PlaintextLayout layout>
void plaintext_loop(const RnsRows& out,
                    const RnsRows& ciphertext,
                    const RnsRows& plaintext,
                    const RnsRows* implicit,
                    const torch::Tensor params) {
  scalar_t* output = out.data<scalar_t>();
  const scalar_t* encrypted = ciphertext.data<scalar_t>();
  const scalar_t* prepared = plaintext.data<scalar_t>();
  const scalar_t* parameter_rows = params.data_ptr<scalar_t>();
  const scalar_t* implicit_values = nullptr;
  int64_t implicit_stride1 = 0;
  if constexpr (layout == PlaintextLayout::kStrided) {
    implicit_values = implicit->data<scalar_t>();
    implicit_stride1 = implicit->stride(1);
  }
  const int64_t batch_count = ciphertext.size(0);
  const int64_t limb_count = ciphertext.size(1);
  const int64_t coefficient_count = ciphertext.size(2);
  const int64_t support_count = plaintext.size(2);
  const int64_t repeat = coefficient_count / support_count;
  const int64_t parameter_row_stride = params.stride(0);
  const int64_t parameter_limb_stride = params.stride(1);
  const int64_t ct_stride1 = ciphertext.stride(1);
  const int64_t ct_stride2 = ciphertext.stride(2);
  const int64_t pt_stride1 = plaintext.stride(1);
  const int64_t pt_stride2 = plaintext.stride(2);
  const int64_t out_stride1 = out.stride(1);
  const int64_t out_stride2 = out.stride(2);
  const int64_t elements = batch_count * limb_count * coefficient_count;
  at::parallel_for(
      0,
      elements,
      fhelium::cpu::adaptive_grain(elements),
      [&](int64_t begin, int64_t end) {
        int64_t index = begin;
        while (index < end) {
          const int64_t batch_limb = index / coefficient_count;
          const int64_t limb = batch_limb % limb_count;
          const int64_t batch = batch_limb / limb_count;
          const int64_t coefficient_begin =
              index - batch_limb * coefficient_count;
          const int64_t coefficient_end = std::min<int64_t>(
              coefficient_count, end - batch_limb * coefficient_count);
          const auto constants =
              fhelium::cpu::load_constants(parameter_rows,
                                           parameter_row_stride,
                                           parameter_limb_stride,
                                           limb);
          const scalar_t* encrypted_row =
              encrypted + ciphertext.batch_offset(batch) + limb * ct_stride1;
          const scalar_t* prepared_row =
              prepared + plaintext.batch_offset(batch) + limb * pt_stride1;
          scalar_t* output_row =
              output + out.batch_offset(batch) + limb * out_stride1;
          scalar_t implicit_value{};
          if constexpr (layout == PlaintextLayout::kStrided) {
            implicit_value = implicit_values[implicit->batch_offset(batch) +
                                             limb * implicit_stride1];
          }
          for (int64_t coefficient = coefficient_begin;
               coefficient < coefficient_end;
               ++coefficient) {
            scalar_t plaintext_value;
            if constexpr (layout == PlaintextLayout::kDense) {
              plaintext_value = prepared_row[coefficient * pt_stride2];
            } else if constexpr (layout == PlaintextLayout::kCyclic) {
              plaintext_value =
                  prepared_row[(coefficient % support_count) * pt_stride2];
            } else if constexpr (layout == PlaintextLayout::kContiguous) {
              plaintext_value =
                  prepared_row[(coefficient / repeat) * pt_stride2];
            } else {
              plaintext_value =
                  coefficient % repeat == 0
                      ? prepared_row[(coefficient / repeat) * pt_stride2]
                      : implicit_value;
            }
            scalar_t value =
                fhelium::cpu::multiply(encrypted_row[coefficient * ct_stride2],
                                       constants.r2,
                                       constants);
            value = fhelium::cpu::add_lazy(
                value, plaintext_value, constants.twice_modulus);
            value = fhelium::cpu::reduce(value, constants);
            output_row[coefficient * out_stride2] =
                fhelium::cpu::reduce_to_standard(value,
                                                 constants.twice_modulus);
          }
          index = batch_limb * coefficient_count + coefficient_end;
        }
      });
}

template <PlaintextLayout layout>
void add_plaintext_cpu_out(const torch::Tensor ciphertext_component,
                           const torch::Tensor prepared_plaintext,
                           const torch::Tensor implicit_plaintext,
                           const torch::Tensor rns_params,
                           torch::Tensor out,
                           const char* operation) {
  check_cpu_peer(
      ciphertext_component, prepared_plaintext, operation, "plaintext");
  check_cpu_peer(ciphertext_component, rns_params, operation, "rns_params");
  const auto ciphertext =
      view_rns_rows(ciphertext_component, "ciphertext_component");
  const auto plaintext =
      view_rns_rows(prepared_plaintext, "prepared_plaintext");
  const auto output = view_rns_rows(out, "out");
  check_rns_rows_binary(
      ciphertext, plaintext, operation, layout != PlaintextLayout::kDense);
  check_rns_rows_binary(ciphertext, output, operation);
  check_rns_rows_parameters(ciphertext, rns_params, operation);
  std::optional<RnsRows> implicit;
  if constexpr (layout == PlaintextLayout::kStrided) {
    check_cpu_peer(ciphertext_component,
                   implicit_plaintext,
                   operation,
                   "implicit_plaintext");
    implicit = view_rns_rows(implicit_plaintext, "implicit_plaintext");
    check_rns_rows_binary(ciphertext, *implicit, operation, true);
    at::assert_no_overlap(out, implicit_plaintext);
  }
  at::assert_no_internal_overlap(out);
  at::assert_no_overlap(out, prepared_plaintext);
  at::assert_no_overlap(out, rns_params);
  AT_DISPATCH_INTEGRAL_TYPES(
      ciphertext_component.scalar_type(), "ckks_plaintext_cpu", [&] {
        plaintext_loop<scalar_t, layout>(output,
                                         ciphertext,
                                         plaintext,
                                         implicit ? &*implicit : nullptr,
                                         rns_params);
      });
}

}  // namespace

namespace fhelium::ckks::cpu {

void add_prepared_plaintext_component_out(const at::Tensor& a,
                                          const at::Tensor& b,
                                          const at::Tensor& p,
                                          at::Tensor& out) {
  const torch::Tensor empty;
  add_plaintext_cpu_out<PlaintextLayout::kDense>(
      a, b, empty, p, out, "ckks_add_prepared_plaintext_component");
}

void add_cyclic_compressed_plaintext_component_out(const at::Tensor& a,
                                                   const at::Tensor& b,
                                                   const at::Tensor& p,
                                                   at::Tensor& out) {
  const torch::Tensor empty;
  add_plaintext_cpu_out<PlaintextLayout::kCyclic>(
      a, b, empty, p, out, "ckks_add_cyclic_compressed_plaintext_component");
}

void add_contiguous_compressed_plaintext_component_out(const at::Tensor& a,
                                                       const at::Tensor& b,
                                                       const at::Tensor& p,
                                                       at::Tensor& out) {
  const torch::Tensor empty;
  add_plaintext_cpu_out<PlaintextLayout::kContiguous>(
      a,
      b,
      empty,
      p,
      out,
      "ckks_add_contiguous_compressed_plaintext_component");
}

void add_strided_plaintext_component_out(const at::Tensor& a,
                                         const at::Tensor& b,
                                         const at::Tensor& implicit,
                                         const at::Tensor& p,
                                         at::Tensor& out) {
  add_plaintext_cpu_out<PlaintextLayout::kStrided>(
      a, b, implicit, p, out, "ckks_add_strided_plaintext_component");
}

}  // namespace fhelium::ckks::cpu

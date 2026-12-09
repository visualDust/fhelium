#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <torch/torch.h>
#include <algorithm>

#include "../../common/cpu/montgomery.h"
#include "../../common/rns_batch.h"
#include "../../common/rns_parameters.h"
#include "../backends.h"
#include "rns_standard_arithmetic_cpu.h"

namespace {

// CPU execution shares the CUDA operator schemas and uses PyTorch's intra-op
// pool to partition flattened batch/limb/coefficient work into contiguous
// chunks;
// each inner loop stops at an RNS-row end before selecting the next modulus.
enum class StandardBinaryOperation : int { kAdd, kSubtract, kNegate };

template <typename scalar_t, StandardBinaryOperation operation>
void standard_binary_loop(const RnsRows& out,
                          const RnsRows& lhs,
                          const RnsRows& rhs,
                          const torch::Tensor params) {
  scalar_t* out_values = out.data<scalar_t>();
  const scalar_t* lhs_values = lhs.data<scalar_t>();
  const scalar_t* rhs_values = rhs.data<scalar_t>();
  const scalar_t* parameter_values = params.data_ptr<scalar_t>();
  const int64_t batch_count = lhs.size(0);
  const int64_t limb_count = lhs.size(1);
  const int64_t coefficient_count = lhs.size(2);
  const int64_t parameter_row_stride = params.stride(0);
  const int64_t parameter_limb_stride = params.stride(1);
  const int64_t lhs_stride1 = lhs.stride(1);
  const int64_t lhs_stride2 = lhs.stride(2);
  const int64_t rhs_stride1 = rhs.stride(1);
  const int64_t rhs_stride2 = rhs.stride(2);
  const int64_t out_stride1 = out.stride(1);
  const int64_t out_stride2 = out.stride(2);
  const int64_t element_count = batch_count * limb_count * coefficient_count;

  at::parallel_for(
      0,
      element_count,
      fhelium::cpu::adaptive_grain(element_count),
      [&](int64_t begin, int64_t end) {
        while (begin < end) {
          const int64_t coefficient = begin % coefficient_count;
          const int64_t batch_limb = begin / coefficient_count;
          const int64_t limb = batch_limb % limb_count;
          const int64_t batch = batch_limb / limb_count;
          const int64_t row_end =
              std::min(end, begin + coefficient_count - coefficient);
          const int64_t twice_modulus = static_cast<int64_t>(
              parameter_values[RNS_PARAM_TWICE_MODULUS * parameter_row_stride +
                               limb * parameter_limb_stride]);
          const int64_t modulus = twice_modulus >> 1;
          const scalar_t* lhs_row =
              lhs_values + lhs.batch_offset(batch) + limb * lhs_stride1;
          const scalar_t* rhs_row =
              rhs_values + rhs.batch_offset(batch) + limb * rhs_stride1;
          scalar_t* out_row =
              out_values + out.batch_offset(batch) + limb * out_stride1;

          for (int64_t index = begin; index < row_end; ++index) {
            const int64_t offset = coefficient + index - begin;
            const int64_t a =
                static_cast<int64_t>(lhs_row[offset * lhs_stride2]);
            const int64_t b =
                static_cast<int64_t>(rhs_row[offset * rhs_stride2]);
            int64_t value;
            if constexpr (operation == StandardBinaryOperation::kAdd) {
              value = a + b;
              if (value >= twice_modulus) value -= twice_modulus;
            } else if constexpr (operation ==
                                 StandardBinaryOperation::kNegate) {
              value = a == 0 ? 0 : twice_modulus - a;
            } else {
              value = a - b;
              if (value < 0) {
                value += twice_modulus;
              } else if (value >= twice_modulus) {
                value -= twice_modulus;
              }
            }
            out_row[offset * out_stride2] = static_cast<scalar_t>(
                value < modulus ? value : value - modulus);
          }
          begin = row_end;
        }
      });
}

void check_cpu_standard_binary(const torch::Tensor& out,
                               const torch::Tensor& lhs,
                               const torch::Tensor& rhs,
                               const torch::Tensor& params,
                               const char* operation_name) {
  TORCH_CHECK(lhs.device().is_cpu(), operation_name, " requires CPU lhs");
  TORCH_CHECK(rhs.device() == lhs.device(),
              operation_name,
              " requires operands on the same CPU device");
  TORCH_CHECK(params.device() == lhs.device(),
              operation_name,
              " requires RNS parameters on the same CPU device");
  TORCH_CHECK(lhs.scalar_type() == rhs.scalar_type(),
              operation_name,
              " operand dtypes differ: ",
              lhs.scalar_type(),
              " vs ",
              rhs.scalar_type());
  TORCH_CHECK(lhs.scalar_type() == params.scalar_type(),
              operation_name,
              " requires RNS parameters with the operand dtype");
  TORCH_CHECK(params.size(0) > RNS_PARAM_TWICE_MODULUS,
              operation_name,
              " requires the twice-modulus parameter row");
  TORCH_CHECK(out.sizes() == lhs.sizes(),
              operation_name,
              " output shape must match lhs");
  check_mutable_rns_output(out, rhs, params);
}

template <StandardBinaryOperation operation>
void standard_binary_into(torch::Tensor out,
                          const torch::Tensor lhs,
                          const torch::Tensor rhs,
                          const torch::Tensor params,
                          const char* operation_name) {
  const auto out_rows = view_rns_rows(out, "out");
  const auto lhs_rows = view_rns_rows(lhs, "lhs");
  const auto rhs_rows = view_rns_rows(rhs, "rhs");
  check_rns_rows_binary(lhs_rows, rhs_rows, operation_name);
  check_rns_rows_parameters(lhs_rows, params, operation_name);
  check_cpu_standard_binary(out, lhs, rhs, params, operation_name);
  AT_DISPATCH_INTEGRAL_TYPES(lhs.scalar_type(), "rns_standard_binary_cpu", [&] {
    standard_binary_loop<scalar_t, operation>(
        out_rows, lhs_rows, rhs_rows, params);
  });
}

void rns_montgomery_mul_row_scalars_standard_out_cpu(
    const torch::Tensor residues,
    const torch::Tensor row_scalars,
    const torch::Tensor rns_params,
    torch::Tensor out) {
  constexpr const char* operation = "rns_montgomery_mul_row_scalars_standard";
  TORCH_CHECK(residues.device().is_cpu(), operation, " requires CPU residues");
  TORCH_CHECK(row_scalars.device() == residues.device() &&
                  rns_params.device() == residues.device(),
              operation,
              " requires all tensors on the operand CPU device");
  TORCH_CHECK(row_scalars.scalar_type() == residues.scalar_type() &&
                  rns_params.scalar_type() == residues.scalar_type(),
              operation,
              " requires all tensors with the operand dtype");
  const auto input = view_rns_batch_3d(residues, "residues");
  check_rns_parameter_rows(input, rns_params, operation);
  check_rns_row_vector(row_scalars, input.size(1), operation, "row_scalars");
  auto output = view_rns_batch_3d(out, "out");
  AT_DISPATCH_INTEGRAL_TYPES(residues.scalar_type(), operation, [&] {
    const scalar_t* values = input.data_ptr<scalar_t>();
    scalar_t* result = output.data_ptr<scalar_t>();
    const scalar_t* scalars = row_scalars.data_ptr<scalar_t>();
    const scalar_t* parameters = rns_params.data_ptr<scalar_t>();
    const int64_t limbs = input.size(1);
    const int64_t coefficients = input.size(2);
    const int64_t parameter_row_stride = rns_params.stride(0);
    const int64_t parameter_limb_stride = rns_params.stride(1);
    const int64_t scalar_stride = row_scalars.stride(0);
    const int64_t value_stride0 = input.stride(0);
    const int64_t value_stride1 = input.stride(1);
    const int64_t value_stride2 = input.stride(2);
    const int64_t result_stride0 = output.stride(0);
    const int64_t result_stride1 = output.stride(1);
    const int64_t result_stride2 = output.stride(2);
    const int64_t elements = input.size(0) * limbs * coefficients;
    at::parallel_for(
        0,
        elements,
        fhelium::cpu::adaptive_grain(elements),
        [&](int64_t begin, int64_t end) {
          int64_t index = begin;
          while (index < end) {
            const int64_t batch_limb = index / coefficients;
            const int64_t limb = batch_limb % limbs;
            const int64_t batch = batch_limb / limbs;
            const int64_t coefficient_begin = index - batch_limb * coefficients;
            const int64_t coefficient_end = std::min<int64_t>(
                coefficients, end - batch_limb * coefficients);
            const auto constants = fhelium::cpu::load_constants(
                parameters, parameter_row_stride, parameter_limb_stride, limb);
            const scalar_t row_scalar = scalars[limb * scalar_stride];
            const scalar_t* row_values =
                values + batch * value_stride0 + limb * value_stride1;
            scalar_t* row_result =
                result + batch * result_stride0 + limb * result_stride1;
            for (int64_t coefficient = coefficient_begin;
                 coefficient < coefficient_end;
                 ++coefficient) {
              row_result[coefficient * result_stride2] =
                  fhelium::cpu::reduce_to_standard(
                      fhelium::cpu::multiply(
                          row_values[coefficient * value_stride2],
                          row_scalar,
                          constants),
                      constants.twice_modulus);
            }
            index = batch_limb * coefficients + coefficient_end;
          }
        });
  });
}

void standard_negate_into(torch::Tensor out,
                          const torch::Tensor source,
                          const torch::Tensor params) {
  constexpr const char* operation_name = "rns_negate_standard";
  auto out_rows = view_rns_batch_3d(out, "out");
  const auto source_rows = view_rns_batch_3d(source, "source");
  TORCH_CHECK(source.device().is_cpu(), operation_name, " requires CPU source");
  TORCH_CHECK(params.device() == source.device() &&
                  params.scalar_type() == source.scalar_type(),
              operation_name,
              " requires RNS parameters on the source device and dtype");
  TORCH_CHECK(out_rows.sizes() == source_rows.sizes(),
              operation_name,
              " output shape must match source");
  check_rns_parameter_rows(source_rows, params, operation_name);
  at::assert_no_internal_overlap(out_rows);
  at::assert_no_partial_overlap(out_rows, source_rows);
  at::assert_no_overlap(out_rows, params);
  const auto output = view_rns_rows(out, "out");
  const auto input = view_rns_rows(source, "source");
  AT_DISPATCH_INTEGRAL_TYPES(source.scalar_type(), operation_name, [&] {
    standard_binary_loop<scalar_t, StandardBinaryOperation::kNegate>(
        output, input, input, params);
  });
}

}  // namespace

void rns_sum_standard_batch_cpu(const torch::Tensor source,
                                const int64_t dim,
                                const torch::Tensor rns_params,
                                torch::Tensor out) {
  constexpr const char* operation = "rns_sum_standard_batch";
  TORCH_CHECK(source.device().is_cpu(), operation, " requires a CPU source");
  TORCH_CHECK(rns_params.device() == source.device(),
              operation,
              " requires RNS parameters on the source CPU device");
  TORCH_CHECK(source.scalar_type() == rns_params.scalar_type(),
              operation,
              " requires RNS parameters with the source dtype");
  TORCH_CHECK(dim >= 0 && dim <= source.dim() - 3,
              operation,
              " dim must select a leading batch axis");
  TORCH_CHECK(
      source.size(dim) > 0, operation, " cannot reduce an empty batch axis");
  const auto input = view_rns_batch_3d(source, "source");
  check_rns_parameter_rows(input, rns_params, operation);
  const auto output = view_rns_batch_3d(out, "out");
  const int64_t count = source.size(dim);
  int64_t inner = 1;
  for (int64_t axis = dim + 1; axis < source.dim() - 2; ++axis) {
    inner *= source.size(axis);
  }
  const int64_t limb_count = source.size(-2);
  const int64_t coefficient_count = source.size(-1);
  const int64_t plane_count = output.size(0);
  AT_DISPATCH_INTEGRAL_TYPES(source.scalar_type(), operation, [&] {
    const scalar_t* values = input.data_ptr<scalar_t>();
    scalar_t* result = output.data_ptr<scalar_t>();
    const scalar_t* parameters = rns_params.data_ptr<scalar_t>();
    const int64_t parameter_row_stride = rns_params.stride(0);
    const int64_t parameter_limb_stride = rns_params.stride(1);
    const int64_t value_stride0 = input.stride(0);
    const int64_t value_stride1 = input.stride(1);
    const int64_t value_stride2 = input.stride(2);
    const int64_t result_stride0 = output.stride(0);
    const int64_t result_stride1 = output.stride(1);
    const int64_t result_stride2 = output.stride(2);
    const int64_t row_count = plane_count * limb_count;
    // Parallel units are (row, coefficient block) pairs. Splitting the
    // coefficient axis keeps every task's reads contiguous and guarantees at
    // least two tasks per thread when the row count alone is small.
    const int64_t threads = std::max<int64_t>(at::get_num_threads(), 1);
    constexpr int64_t preferred_block = 512;
    int64_t coefficient_block = preferred_block;
    if (row_count *
            ((coefficient_count + coefficient_block - 1) / coefficient_block) <
        threads * 2) {
      const int64_t blocks = (threads * 2 + row_count - 1) / row_count;
      coefficient_block =
          std::max<int64_t>(64, (coefficient_count + blocks - 1) / blocks);
      coefficient_block = ((coefficient_block + 63) / 64) * 64;
    }
    const int64_t block_count =
        (coefficient_count + coefficient_block - 1) / coefficient_block;
    at::parallel_for(
        0, row_count * block_count, 1, [&](int64_t begin, int64_t end) {
          for (int64_t task = begin; task < end; ++task) {
            const int64_t row_index = task / block_count;
            const int64_t block_index = task % block_count;
            const int64_t limb = row_index % limb_count;
            const int64_t plane = row_index / limb_count;
            const int64_t outer = plane / inner;
            const int64_t inner_index = plane - outer * inner;
            const int64_t twice_modulus = static_cast<int64_t>(
                parameters[RNS_PARAM_TWICE_MODULUS * parameter_row_stride +
                           limb * parameter_limb_stride]);
            const scalar_t* source_row =
                values + (outer * count * inner + inner_index) * value_stride0 +
                limb * value_stride1;
            scalar_t* result_row =
                result + plane * result_stride0 + limb * result_stride1;
            const int64_t step = inner * value_stride0;
            const int64_t coefficient_begin = block_index * coefficient_block;
            const int64_t coefficient_end = std::min(
                coefficient_count, coefficient_begin + coefficient_block);
            for (int64_t coefficient = coefficient_begin;
                 coefficient < coefficient_end;
                 ++coefficient) {
              const int64_t offset = coefficient * value_stride2;
              int64_t value = static_cast<int64_t>(source_row[offset]);
              for (int64_t index = 1; index < count; ++index) {
                value +=
                    static_cast<int64_t>(source_row[offset + index * step]);
                if (value >= twice_modulus) value -= twice_modulus;
              }
              const int64_t modulus = twice_modulus >> 1;
              result_row[coefficient * result_stride2] = static_cast<scalar_t>(
                  value < modulus ? value : value - modulus);
            }
          }
        });
  });
}

torch::Tensor rns_add_standard_cpu(const torch::Tensor lhs,
                                   const torch::Tensor rhs,
                                   const torch::Tensor rns_params) {
  auto out = torch::empty_like(lhs);
  standard_binary_into<StandardBinaryOperation::kAdd>(
      out, lhs, rhs, rns_params, "rns_add_standard");
  return out;
}

namespace fhelium::rns::cpu {

void add_standard_out(const at::Tensor& lhs,
                      const at::Tensor& rhs,
                      const at::Tensor& rns_params,
                      at::Tensor& out) {
  ::standard_binary_into<::StandardBinaryOperation::kAdd>(
      out, lhs, rhs, rns_params, "rns_add_standard");
}

void sub_standard_out(const at::Tensor& lhs,
                      const at::Tensor& rhs,
                      const at::Tensor& rns_params,
                      at::Tensor& out) {
  ::standard_binary_into<::StandardBinaryOperation::kSubtract>(
      out, lhs, rhs, rns_params, "rns_sub_standard");
}

void negate_standard_out(const at::Tensor& source,
                         const at::Tensor& rns_params,
                         at::Tensor& out) {
  ::standard_negate_into(out, source, rns_params);
}

void montgomery_mul_row_scalars_standard_out(const at::Tensor& residues,
                                             const at::Tensor& row_scalars,
                                             const at::Tensor& rns_params,
                                             at::Tensor& out) {
  ::rns_montgomery_mul_row_scalars_standard_out_cpu(
      residues, row_scalars, rns_params, out);
}

void sum_standard_batch_out(const at::Tensor& source,
                            int64_t dim,
                            const at::Tensor& rns_params,
                            at::Tensor& out) {
  ::rns_sum_standard_batch_cpu(source, dim, rns_params, out);
}

void moddown_rescale_numerator_out(const at::Tensor& base,
                                   const at::Tensor& products,
                                   const at::Tensor& p_times_base,
                                   const at::Tensor& q_parameters,
                                   int64_t drop_count,
                                   at::Tensor& numerator,
                                   at::Tensor& dropped) {
  const auto q_rows = base.size(-2);
  auto value = at::empty_like(base);
  ::rns_montgomery_mul_row_scalars_standard_out_cpu(
      base, p_times_base, q_parameters, value);
  ::standard_binary_into<::StandardBinaryOperation::kAdd>(
      value,
      value,
      products.narrow(-2, 0, q_rows),
      q_parameters,
      "moddown_rescale_numerator");
  dropped.narrow(-2, 0, drop_count).copy_(value.narrow(-2, 0, drop_count));
  numerator.narrow(-2, drop_count, q_rows - drop_count)
      .copy_(value.narrow(-2, drop_count, q_rows - drop_count));
  dropped.narrow(-2, drop_count, dropped.size(-2) - drop_count)
      .copy_(products.narrow(-2, q_rows, products.size(-2) - q_rows));
}

}  // namespace fhelium::rns::cpu

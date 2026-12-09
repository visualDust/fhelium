#include <ATen/Dispatch.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/Parallel.h>
#include <torch/torch.h>

#include <algorithm>
#include <optional>
#include <vector>

#include "../../common/cpu/montgomery.h"
#include "../../common/integer_lift.h"
#include "../../common/rns_batch.h"
#include "../../common/rns_parameters.h"
#include "../backends.h"
#include "rns_standard_arithmetic_cpu.h"

namespace {

enum class BinaryOperation : int { kMontgomeryMul, kAddLazy, kSubLazy };
enum class UnaryOperation : int {
  kToMontgomery,
  kFromMontgomery,
  kReduceToStandard,
  kCenter,
  kShiftPositive,
};
enum class RepetitionLayout : int { kCyclic, kContiguous };

void check_cpu_peer(const torch::Tensor& reference,
                    const torch::Tensor& peer,
                    const char* operation,
                    const char* peer_name) {
  TORCH_CHECK(reference.device().is_cpu(), operation, " requires CPU tensors");
  TORCH_CHECK(peer.device() == reference.device(),
              operation,
              " requires ",
              peer_name,
              " on the operand CPU device");
  TORCH_CHECK(peer.scalar_type() == reference.scalar_type(),
              operation,
              " requires ",
              peer_name,
              " with the operand dtype");
}

template <typename scalar_t, BinaryOperation operation>
void binary_loop(const RnsRows& out,
                 const RnsRows& lhs,
                 const RnsRows& rhs,
                 const torch::Tensor params) {
  scalar_t* output = out.data<scalar_t>();
  const scalar_t* left = lhs.data<scalar_t>();
  const scalar_t* right = rhs.data<scalar_t>();
  const scalar_t* parameters = params.data_ptr<scalar_t>();
  const int64_t batch_count = lhs.size(0);
  const int64_t limbs = lhs.size(1);
  const int64_t coefficients = lhs.size(2);
  const int64_t parameter_row_stride = params.stride(0);
  const int64_t parameter_limb_stride = params.stride(1);
  const int64_t lhs_stride1 = lhs.stride(1);
  const int64_t lhs_stride2 = lhs.stride(2);
  const int64_t rhs_stride1 = rhs.stride(1);
  const int64_t rhs_stride2 = rhs.stride(2);
  const int64_t out_stride1 = out.stride(1);
  const int64_t out_stride2 = out.stride(2);
  const int64_t elements = batch_count * limbs * coefficients;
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
          const int64_t coefficient_end =
              std::min<int64_t>(coefficients, end - batch_limb * coefficients);
          const auto constants = fhelium::cpu::load_constants(
              parameters, parameter_row_stride, parameter_limb_stride, limb);
          const scalar_t* left_row =
              left + lhs.batch_offset(batch) + limb * lhs_stride1;
          const scalar_t* right_row =
              right + rhs.batch_offset(batch) + limb * rhs_stride1;
          scalar_t* output_row =
              output + out.batch_offset(batch) + limb * out_stride1;
          for (int64_t coefficient = coefficient_begin;
               coefficient < coefficient_end;
               ++coefficient) {
            const scalar_t a = left_row[coefficient * lhs_stride2];
            const scalar_t b = right_row[coefficient * rhs_stride2];
            if constexpr (operation == BinaryOperation::kMontgomeryMul) {
              output_row[coefficient * out_stride2] =
                  fhelium::cpu::multiply(a, b, constants);
            } else if constexpr (operation == BinaryOperation::kAddLazy) {
              output_row[coefficient * out_stride2] =
                  fhelium::cpu::add_lazy(a, b, constants.twice_modulus);
            } else {
              output_row[coefficient * out_stride2] =
                  fhelium::cpu::subtract_lazy(a, b, constants.twice_modulus);
            }
          }
          index = batch_limb * coefficients + coefficient_end;
        }
      });
}

// Operands share one batch shape; repeated batch axes have stride zero.
// `out` may coincide with an operand element by element.
template <BinaryOperation operation>
void binary_cpu_into(torch::Tensor out,
                     const torch::Tensor lhs,
                     const torch::Tensor rhs,
                     const torch::Tensor params,
                     const char* operation_name) {
  check_cpu_peer(lhs, rhs, operation_name, "rhs");
  check_cpu_peer(lhs, params, operation_name, "rns_params");
  const auto left = view_rns_rows(lhs, "lhs");
  const auto right = view_rns_rows(rhs, "rhs");
  const auto output = view_rns_rows(out, "out");
  check_rns_rows_binary(left, right, operation_name);
  check_rns_rows_binary(left, output, operation_name);
  check_rns_rows_parameters(left, params, operation_name);
  at::assert_no_internal_overlap(out);
  at::assert_no_partial_overlap(out, lhs);
  at::assert_no_partial_overlap(out, rhs);
  at::assert_no_overlap(out, params);
  AT_DISPATCH_INTEGRAL_TYPES(lhs.scalar_type(), "rns_binary_cpu", [&] {
    binary_loop<scalar_t, operation>(output, left, right, params);
  });
}

template <BinaryOperation operation>
torch::Tensor binary_cpu(const torch::Tensor lhs,
                         const torch::Tensor rhs,
                         const torch::Tensor params,
                         const char* operation_name) {
  auto out = torch::empty(lhs.sizes(), lhs.options());
  binary_cpu_into<operation>(out, lhs, rhs, params, operation_name);
  return out;
}

// Reference evaluation of y_g = sum_t c_t p~_{g,t} R^{-1}: each term is one
// Montgomery product added in the lazy range, and the sum is reduced once.
template <typename scalar_t>
void weighted_sums_loop(const fhelium::rns::WeightedSumOperands& sums,
                        const torch::Tensor& params,
                        torch::Tensor& out) {
  using fhelium::rns::WeightedSumLayout;
  const auto& reference = sums.ciphertexts[0];
  const int64_t terms = sums.ciphertexts.size();
  const int64_t groups = sums.group_count;
  const int64_t batches = reference.size(0);
  const int64_t limbs = reference.size(1);
  const int64_t ring = reference.size(2);
  const int64_t batch_per_component = batches / sums.component_count;
  const auto parameters = params.accessor<scalar_t, 2>();
  scalar_t* output = out.data_ptr<scalar_t>();
  const int64_t tasks = batches * limbs * groups;
  at::parallel_for(0, tasks, 1, [&](int64_t begin, int64_t end) {
    std::vector<scalar_t> total(ring);
    for (int64_t task = begin; task < end; ++task) {
      const int64_t group = task % groups;
      const int64_t limb = (task / groups) % limbs;
      const int64_t batch = task / (groups * limbs);
      const int64_t plaintext_row =
          (batch % sums.plaintext_batch) * limbs + limb;
      const auto constants = fhelium::cpu::load_constants(parameters, limb);
      std::fill(total.begin(), total.end(), scalar_t{0});
      for (int64_t term = 0; term < terms; ++term) {
        const int64_t index = group * terms + term;
        const auto& plaintext = sums.plaintexts[index];
        const int64_t extent = plaintext.size(2);
        const int64_t repeat = ring / extent;
        const scalar_t* row =
            plaintext.data_ptr<scalar_t>() + plaintext_row * extent;
        const auto& source = sums.ciphertexts[term];
        const int64_t stride2 = source.stride(2);
        const scalar_t* ciphertext = source.data_ptr<scalar_t>() +
                                     batch * source.stride(0) +
                                     limb * source.stride(1);
        const auto layout = sums.layouts[index];
        const scalar_t implicit =
            layout == WeightedSumLayout::kStridedSparse
                ? sums.implicit[index].data_ptr<scalar_t>()[plaintext_row]
                : scalar_t{0};
        for (int64_t i = 0; i < ring; ++i) {
          scalar_t value;
          if (layout == WeightedSumLayout::kCyclic) {
            value = row[i % extent];
          } else if (layout == WeightedSumLayout::kContiguous) {
            value = row[i / repeat];
          } else {
            value = i % repeat == 0 ? row[i / repeat] : implicit;
          }
          total[i] = fhelium::cpu::add_lazy(
              total[i],
              fhelium::cpu::multiply(ciphertext[i * stride2], value, constants),
              constants.twice_modulus);
        }
      }
      const int64_t component = batch / batch_per_component;
      scalar_t* target =
          output + (((component * groups + group) * batch_per_component +
                     batch % batch_per_component) *
                        limbs +
                    limb) *
                       ring;
      for (int64_t i = 0; i < ring; ++i) {
        target[i] =
            fhelium::cpu::reduce_to_standard(total[i], constants.twice_modulus);
      }
    }
  });
}

template <typename scalar_t, UnaryOperation operation>
void unary_loop(torch::Tensor residues, const torch::Tensor params) {
  scalar_t* values = residues.data_ptr<scalar_t>();
  const scalar_t* parameters = params.data_ptr<scalar_t>();
  const int64_t batch_count = residues.size(0);
  const int64_t limbs = residues.size(1);
  const int64_t coefficients = residues.size(2);
  const int64_t parameter_row_stride = params.stride(0);
  const int64_t parameter_limb_stride = params.stride(1);
  const int64_t stride0 = residues.stride(0);
  const int64_t stride1 = residues.stride(1);
  const int64_t stride2 = residues.stride(2);
  const int64_t elements = batch_count * limbs * coefficients;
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
          const int64_t coefficient_end =
              std::min<int64_t>(coefficients, end - batch_limb * coefficients);
          const auto constants = fhelium::cpu::load_constants(
              parameters, parameter_row_stride, parameter_limb_stride, limb);
          scalar_t* row_values = values + batch * stride0 + limb * stride1;
          for (int64_t coefficient = coefficient_begin;
               coefficient < coefficient_end;
               ++coefficient) {
            scalar_t value = row_values[coefficient * stride2];
            if constexpr (operation == UnaryOperation::kToMontgomery) {
              value = fhelium::cpu::multiply(value, constants.r2, constants);
            } else if constexpr (operation == UnaryOperation::kFromMontgomery) {
              value = fhelium::cpu::reduce(value, constants);
            } else if constexpr (operation ==
                                 UnaryOperation::kReduceToStandard) {
              value = fhelium::cpu::reduce_to_standard(value,
                                                       constants.twice_modulus);
            } else if constexpr (operation == UnaryOperation::kCenter) {
              value = fhelium::cpu::center(value, constants.twice_modulus);
            } else {
              value =
                  fhelium::cpu::shift_positive(value, constants.twice_modulus);
            }
            row_values[coefficient * stride2] = value;
          }
          index = batch_limb * coefficients + coefficient_end;
        }
      });
}

template <UnaryOperation operation>
void unary_cpu(torch::Tensor residues,
               const torch::Tensor params,
               const char* operation_name) {
  check_cpu_peer(residues, params, operation_name, "rns_params");
  auto rows = view_rns_batch_3d(residues, "residues");
  check_rns_parameter_rows(rows, params, operation_name);
  at::assert_no_internal_overlap(rows);
  at::assert_no_overlap(rows, params);
  AT_DISPATCH_INTEGRAL_TYPES(residues.scalar_type(), "rns_unary_cpu", [&] {
    unary_loop<scalar_t, operation>(rows, params);
  });
}

template <typename scalar_t, RepetitionLayout layout>
void compressed_loop(const RnsRows& out,
                     const RnsRows& lhs,
                     const RnsRows& rhs,
                     const torch::Tensor params) {
  scalar_t* output = out.data<scalar_t>();
  const scalar_t* left = lhs.data<scalar_t>();
  const scalar_t* right = rhs.data<scalar_t>();
  const scalar_t* parameters = params.data_ptr<scalar_t>();
  const int64_t batch_count = lhs.size(0);
  const int64_t limbs = lhs.size(1);
  const int64_t coefficients = lhs.size(2);
  const int64_t unique = rhs.size(2);
  const int64_t repeat = coefficients / unique;
  const int64_t parameter_row_stride = params.stride(0);
  const int64_t parameter_limb_stride = params.stride(1);
  const int64_t lhs_stride1 = lhs.stride(1);
  const int64_t lhs_stride2 = lhs.stride(2);
  const int64_t rhs_stride1 = rhs.stride(1);
  const int64_t rhs_stride2 = rhs.stride(2);
  const int64_t out_stride1 = out.stride(1);
  const int64_t out_stride2 = out.stride(2);
  const int64_t elements = batch_count * limbs * coefficients;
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
          const int64_t coefficient_end =
              std::min<int64_t>(coefficients, end - batch_limb * coefficients);
          const auto constants = fhelium::cpu::load_constants(
              parameters, parameter_row_stride, parameter_limb_stride, limb);
          const scalar_t* left_row =
              left + lhs.batch_offset(batch) + limb * lhs_stride1;
          const scalar_t* right_row =
              right + rhs.batch_offset(batch) + limb * rhs_stride1;
          scalar_t* output_row =
              output + out.batch_offset(batch) + limb * out_stride1;
          for (int64_t coefficient = coefficient_begin;
               coefficient < coefficient_end;
               ++coefficient) {
            const int64_t rhs_index = layout == RepetitionLayout::kCyclic
                                          ? coefficient % unique
                                          : coefficient / repeat;
            output_row[coefficient * out_stride2] =
                fhelium::cpu::multiply(left_row[coefficient * lhs_stride2],
                                       right_row[rhs_index * rhs_stride2],
                                       constants);
          }
          index = batch_limb * coefficients + coefficient_end;
        }
      });
}

template <RepetitionLayout layout>
void compressed_cpu(const torch::Tensor lhs,
                    const torch::Tensor rhs,
                    const torch::Tensor params,
                    torch::Tensor out,
                    const char* operation_name) {
  check_cpu_peer(lhs, rhs, operation_name, "compressed_rhs");
  check_cpu_peer(lhs, params, operation_name, "rns_params");
  const auto left = view_rns_rows(lhs, "lhs");
  const auto right = view_rns_rows(rhs, "compressed_rhs");
  const auto output = view_rns_rows(out, "out");
  check_rns_rows_binary(left, right, operation_name, true);
  check_rns_rows_binary(left, output, operation_name);
  check_rns_rows_parameters(left, params, operation_name);
  at::assert_no_internal_overlap(out);
  AT_DISPATCH_INTEGRAL_TYPES(lhs.scalar_type(), "rns_compressed_cpu", [&] {
    compressed_loop<scalar_t, layout>(output, left, right, params);
  });
}

void row_scalars_cpu_(torch::Tensor residues,
                      const torch::Tensor scalars,
                      const torch::Tensor params) {
  constexpr const char* operation = "rns_montgomery_mul_row_scalars";
  check_cpu_peer(residues, scalars, operation, "row_scalars");
  check_cpu_peer(residues, params, operation, "rns_params");
  auto rows = view_rns_batch_3d(residues, "residues");
  check_rns_parameter_rows(rows, params, operation);
  check_rns_row_vector(scalars, rows.size(1), operation, "row_scalars");
  at::assert_no_internal_overlap(rows);
  at::assert_no_overlap(rows, scalars);
  at::assert_no_overlap(rows, params);
  AT_DISPATCH_INTEGRAL_TYPES(residues.scalar_type(), operation, [&] {
    scalar_t* values = rows.data_ptr<scalar_t>();
    const scalar_t* row_scalars = scalars.data_ptr<scalar_t>();
    const scalar_t* parameters = params.data_ptr<scalar_t>();
    const int64_t batch_count = rows.size(0);
    const int64_t limbs = rows.size(1);
    const int64_t coefficients = rows.size(2);
    const int64_t parameter_row_stride = params.stride(0);
    const int64_t parameter_limb_stride = params.stride(1);
    const int64_t scalar_stride = scalars.stride(0);
    const int64_t stride0 = rows.stride(0);
    const int64_t stride1 = rows.stride(1);
    const int64_t stride2 = rows.stride(2);
    const int64_t elements = batch_count * limbs * coefficients;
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
            const scalar_t row_scalar = row_scalars[limb * scalar_stride];
            scalar_t* row_values = values + batch * stride0 + limb * stride1;
            for (int64_t coefficient = coefficient_begin;
                 coefficient < coefficient_end;
                 ++coefficient) {
              row_values[coefficient * stride2] = fhelium::cpu::multiply(
                  row_values[coefficient * stride2], row_scalar, constants);
            }
            index = batch_limb * coefficients + coefficient_end;
          }
        });
  });
}

void add_lazy_twice_modulus_cpu(torch::Tensor out,
                                const torch::Tensor lhs,
                                const torch::Tensor rhs,
                                const torch::Tensor twice_modulus) {
  constexpr const char* operation = "rns_add_lazy_with_twice_modulus";
  check_cpu_peer(lhs, rhs, operation, "rhs");
  check_cpu_peer(lhs, twice_modulus, operation, "twice_modulus");
  const auto left = view_rns_rows(lhs, "lhs");
  const auto right = view_rns_rows(rhs, "rhs");
  const auto output = view_rns_rows(out, "out");
  check_rns_rows_binary(left, right, operation);
  check_rns_rows_binary(left, output, operation);
  check_rns_row_vector(twice_modulus, left.size(1), operation, "twice_modulus");
  at::assert_no_internal_overlap(out);
  at::assert_no_partial_overlap(out, rhs);
  AT_DISPATCH_INTEGRAL_TYPES(lhs.scalar_type(), operation, [&] {
    scalar_t* values = output.data<scalar_t>();
    const scalar_t* a = left.data<scalar_t>();
    const scalar_t* b = right.data<scalar_t>();
    const scalar_t* twice = twice_modulus.data_ptr<scalar_t>();
    const int64_t twice_stride = twice_modulus.stride(0);
    const int64_t batch_count = left.size(0);
    const int64_t limbs = left.size(1);
    const int64_t coefficients = left.size(2);
    const int64_t a_stride1 = left.stride(1);
    const int64_t a_stride2 = left.stride(2);
    const int64_t b_stride1 = right.stride(1);
    const int64_t b_stride2 = right.stride(2);
    const int64_t out_stride1 = output.stride(1);
    const int64_t out_stride2 = output.stride(2);
    const int64_t elements = batch_count * limbs * coefficients;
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
            const scalar_t twice_modulus_value = twice[limb * twice_stride];
            const scalar_t* a_row =
                a + left.batch_offset(batch) + limb * a_stride1;
            const scalar_t* b_row =
                b + right.batch_offset(batch) + limb * b_stride1;
            scalar_t* output_row =
                values + output.batch_offset(batch) + limb * out_stride1;
            for (int64_t coefficient = coefficient_begin;
                 coefficient < coefficient_end;
                 ++coefficient) {
              output_row[coefficient * out_stride2] =
                  fhelium::cpu::add_lazy(a_row[coefficient * a_stride2],
                                         b_row[coefficient * b_stride2],
                                         twice_modulus_value);
            }
            index = batch_limb * coefficients + coefficient_end;
          }
        });
  });
}

template <typename residue_t, typename integer_t>
void lift_integer_rows_typed(const torch::Tensor& input,
                             const torch::Tensor& twice_modulus,
                             torch::Tensor& output) {
  residue_t* values = output.data_ptr<residue_t>();
  const integer_t* source = input.data_ptr<integer_t>();
  const residue_t* twice = twice_modulus.data_ptr<residue_t>();
  const int64_t twice_stride = twice_modulus.stride(0);
  const int64_t batch_count = output.size(0);
  const int64_t limbs = output.size(1);
  const int64_t coefficient_count = output.size(2);
  const int64_t source_stride0 = input.stride(0);
  const int64_t source_stride1 = input.stride(1);
  const int64_t out_stride0 = output.stride(0);
  const int64_t out_stride1 = output.stride(1);
  const int64_t out_stride2 = output.stride(2);
  const int64_t elements = batch_count * limbs * coefficient_count;
  at::parallel_for(
      0,
      elements,
      fhelium::cpu::adaptive_grain(elements),
      [&](int64_t begin, int64_t end) {
        int64_t index = begin;
        while (index < end) {
          const int64_t batch_limb = index / coefficient_count;
          const int64_t limb = batch_limb % limbs;
          const int64_t batch = batch_limb / limbs;
          const int64_t coefficient_begin =
              index - batch_limb * coefficient_count;
          const int64_t coefficient_end = std::min<int64_t>(
              coefficient_count, end - batch_limb * coefficient_count);
          const residue_t twice_modulus_value = twice[limb * twice_stride];
          const integer_t* source_row = source + batch * source_stride0;
          residue_t* output_row =
              values + batch * out_stride0 + limb * out_stride1;
          for (int64_t coefficient = coefficient_begin;
               coefficient < coefficient_end;
               ++coefficient) {
            output_row[coefficient * out_stride2] =
                fhelium::lift_integer_residue(
                    source_row[coefficient * source_stride1],
                    twice_modulus_value);
          }
          index = batch_limb * coefficient_count + coefficient_end;
        }
      });
}

template <typename residue_t>
void lift_integer_rows(const torch::Tensor& input,
                       const torch::Tensor& twice_modulus,
                       torch::Tensor& output) {
  AT_DISPATCH_SWITCH(input.scalar_type(),
                     "rns_lift_integer_coefficients",
                     AT_DISPATCH_CASE(at::kInt, [&] {
                       lift_integer_rows_typed<residue_t, scalar_t>(
                           input, twice_modulus, output);
                     }) AT_DISPATCH_CASE(at::kLong, [&] {
                       lift_integer_rows_typed<residue_t, scalar_t>(
                           input, twice_modulus, output);
                     }) AT_DISPATCH_CASE(at::kDouble, [&] {
                       lift_integer_rows_typed<residue_t, scalar_t>(
                           input, twice_modulus, output);
                     }));
}

torch::Tensor lift_integer_cpu(const torch::Tensor coefficients,
                               const torch::Tensor twice_modulus) {
  constexpr const char* operation = "rns_lift_integer_coefficients";
  TORCH_CHECK(
      coefficients.device().is_cpu(), operation, " requires CPU tensors");
  TORCH_CHECK(twice_modulus.device() == coefficients.device(),
              operation,
              " requires twice_modulus on the operand CPU device");
  const auto input = view_coefficient_batch_2d(coefficients, "coefficients");
  check_rns_row_vector(
      twice_modulus, twice_modulus.size(0), operation, "twice_modulus");
  auto shape = coefficients.sizes().vec();
  shape.insert(shape.end() - 1, twice_modulus.size(0));
  auto out = twice_modulus.new_empty(shape);
  auto output = view_rns_batch_3d(out, "out");
  AT_DISPATCH_SWITCH(
      twice_modulus.scalar_type(), operation, AT_DISPATCH_CASE(at::kInt, [&] {
        lift_integer_rows<scalar_t>(input, twice_modulus, output);
      }) AT_DISPATCH_CASE(at::kLong, [&] {
        lift_integer_rows<scalar_t>(input, twice_modulus, output);
      }));
  return out;
}

using fhelium::cpu::MontgomeryConstants;

torch::Tensor mixed_radix_decompose_cpu_impl(
    const torch::Tensor source_residues,
    const torch::Tensor normalizers,
    const torch::Tensor propagation,
    const torch::Tensor modulus_lo,
    const torch::Tensor modulus_hi,
    const torch::Tensor neg_inv_modulus_lo,
    const torch::Tensor neg_inv_modulus_hi,
    const std::optional<torch::Tensor>& output_buffer) {
  constexpr const char* operation = "mixed_radix_decompose";
  const auto source = view_rns_batch_3d(source_residues, "source_residues");
  TORCH_CHECK(source.device().is_cpu(), operation, " requires CPU tensors");
  check_rns_row_vector(
      normalizers, source.size(1) - 1, operation, "normalizers");
  check_rns_row_vector(modulus_lo, source.size(1), operation, "modulus_lo");
  check_rns_row_vector(modulus_hi, source.size(1), operation, "modulus_hi");
  check_rns_row_vector(
      neg_inv_modulus_lo, source.size(1), operation, "neg_inv_modulus_lo");
  check_rns_row_vector(
      neg_inv_modulus_hi, source.size(1), operation, "neg_inv_modulus_hi");
  TORCH_CHECK(propagation.dim() == 2 &&
                  propagation.size(0) == source.size(1) - 1 &&
                  propagation.size(1) == source.size(1),
              operation,
              " propagation table shape mismatch");
  for (const auto& table : {normalizers,
                            propagation,
                            modulus_lo,
                            modulus_hi,
                            neg_inv_modulus_lo,
                            neg_inv_modulus_hi}) {
    check_cpu_peer(source_residues, table, operation, "table");
  }
  auto out =
      output_buffer ? *output_buffer : torch::empty_like(source_residues);
  auto output = output_buffer ? view_rns_output_3d(out,
                                                   source_residues,
                                                   source.size(1),
                                                   {source_residues,
                                                    normalizers,
                                                    propagation,
                                                    modulus_lo,
                                                    modulus_hi,
                                                    neg_inv_modulus_lo,
                                                    neg_inv_modulus_hi},
                                                   operation)
                              : view_rns_batch_3d(out, "out");
  AT_DISPATCH_INTEGRAL_TYPES(source_residues.scalar_type(), operation, [&] {
    const scalar_t* values = source.data_ptr<scalar_t>();
    scalar_t* digits_out = output.data_ptr<scalar_t>();
    const scalar_t* norm = normalizers.data_ptr<scalar_t>();
    const scalar_t* prop = propagation.data_ptr<scalar_t>();
    const scalar_t* lo = modulus_lo.data_ptr<scalar_t>();
    const scalar_t* hi = modulus_hi.data_ptr<scalar_t>();
    const scalar_t* inv_lo = neg_inv_modulus_lo.data_ptr<scalar_t>();
    const scalar_t* inv_hi = neg_inv_modulus_hi.data_ptr<scalar_t>();
    const int64_t normalizer_stride = normalizers.stride(0);
    const int64_t propagation_row_stride = propagation.stride(0);
    const int64_t propagation_limb_stride = propagation.stride(1);
    const int64_t modulus_lo_stride = modulus_lo.stride(0);
    const int64_t modulus_hi_stride = modulus_hi.stride(0);
    const int64_t neg_inv_modulus_lo_stride = neg_inv_modulus_lo.stride(0);
    const int64_t neg_inv_modulus_hi_stride = neg_inv_modulus_hi.stride(0);
    const int64_t row_count = source.size(1);
    const int64_t coefficient_count = source.size(2);
    const int64_t source_stride0 = source.stride(0);
    const int64_t source_stride1 = source.stride(1);
    const int64_t source_stride2 = source.stride(2);
    const int64_t out_stride0 = output.stride(0);
    const int64_t out_stride1 = output.stride(1);
    const int64_t out_stride2 = output.stride(2);
    const int64_t elements = source.size(0) * coefficient_count;
    const auto first_constants =
        fhelium::cpu::load_constants(lo,
                                     modulus_lo_stride,
                                     hi,
                                     modulus_hi_stride,
                                     inv_lo,
                                     neg_inv_modulus_lo_stride,
                                     inv_hi,
                                     neg_inv_modulus_hi_stride,
                                     0);
    at::parallel_for(
        0,
        elements,
        fhelium::cpu::adaptive_grain(elements),
        [&](int64_t begin, int64_t end) {
          std::vector<scalar_t> digits(static_cast<size_t>(row_count));
          int64_t index = begin;
          while (index < end) {
            const int64_t batch = index / coefficient_count;
            const int64_t coefficient_begin = index - batch * coefficient_count;
            const int64_t coefficient_end = std::min<int64_t>(
                coefficient_count, end - batch * coefficient_count);
            const scalar_t* source_rows = values + batch * source_stride0;
            scalar_t* output_rows = digits_out + batch * out_stride0;
            for (int64_t coefficient = coefficient_begin;
                 coefficient < coefficient_end;
                 ++coefficient) {
              const scalar_t first_residue = fhelium::cpu::reduce_lazy_operand(
                  source_rows[coefficient * source_stride2], first_constants);
              std::fill(digits.begin(), digits.end(), first_residue);
              for (int64_t step = 0; step < row_count - 1; ++step) {
                const int64_t row = step + 1;
                const auto constants =
                    fhelium::cpu::load_constants(lo,
                                                 modulus_lo_stride,
                                                 hi,
                                                 modulus_hi_stride,
                                                 inv_lo,
                                                 neg_inv_modulus_lo_stride,
                                                 inv_hi,
                                                 neg_inv_modulus_hi_stride,
                                                 row);
                const scalar_t digit = fhelium::cpu::multiply_split(
                    static_cast<scalar_t>(
                        source_rows[row * source_stride1 +
                                    coefficient * source_stride2] -
                        digits[row]),
                    norm[step * normalizer_stride],
                    constants);
                digits[row] = digit;
                for (int64_t target = row + 1; target < row_count; ++target) {
                  const auto target_constants =
                      fhelium::cpu::load_constants(lo,
                                                   modulus_lo_stride,
                                                   hi,
                                                   modulus_hi_stride,
                                                   inv_lo,
                                                   neg_inv_modulus_lo_stride,
                                                   inv_hi,
                                                   neg_inv_modulus_hi_stride,
                                                   target);
                  const scalar_t term = fhelium::cpu::multiply_split(
                      digit,
                      prop[step * propagation_row_stride +
                           target * propagation_limb_stride],
                      target_constants);
                  // Keep each partial sum below its target prime; an
                  // unreduced digit-width sum can overflow the scalar word.
                  digits[target] = fhelium::cpu::reduce_operand_mod_q(
                      digits[target], target_constants);
                  digits[target] = fhelium::cpu::reduce_lazy_operand(
                      static_cast<scalar_t>(digits[target] + term),
                      target_constants);
                }
              }
              for (int64_t row = 0; row < row_count; ++row) {
                output_rows[row * out_stride1 + coefficient * out_stride2] =
                    digits[row];
              }
            }
            index = batch * coefficient_count + coefficient_end;
          }
        });
  });
  return out;
}

torch::Tensor mixed_radix_extend_cpu_impl(
    const torch::Tensor components,
    const torch::Tensor coefficients,
    const torch::Tensor params,
    int64_t destination_rows,
    const std::optional<torch::Tensor>& output_buffer) {
  constexpr const char* operation = "mixed_radix_basis_extend_to_montgomery";
  TORCH_CHECK(destination_rows > 0, "destination_row_count must be positive");
  check_cpu_peer(components, coefficients, operation, "coefficients");
  check_cpu_peer(components, params, operation, "rns_params");
  const auto digits = view_rns_batch_3d(components, "components");
  TORCH_CHECK(
      coefficients.dim() == 2 && coefficients.size(0) == digits.size(1) - 1 &&
          (digits.size(1) == 1 || coefficients.size(1) == destination_rows),
      operation,
      " coefficient table shape mismatch");
  torch::Tensor out;
  if (output_buffer) {
    out = *output_buffer;
  } else {
    auto shape = components.sizes().vec();
    shape[shape.size() - 2] = destination_rows;
    out = torch::empty(shape, components.options());
  }
  auto output = output_buffer
                    ? view_rns_output_3d(out,
                                         components,
                                         destination_rows,
                                         {components, coefficients, params},
                                         operation)
                    : view_rns_batch_3d(out, "out");
  check_rns_parameter_rows(output, params, operation);
  TORCH_CHECK(params.size(0) >= RNS_PARAMETER_COUNT,
              operation,
              " requires at least ",
              RNS_PARAMETER_COUNT,
              " parameter rows");
  AT_DISPATCH_INTEGRAL_TYPES(components.scalar_type(), operation, [&] {
    const scalar_t* source = digits.data_ptr<scalar_t>();
    const scalar_t* table = coefficients.data_ptr<scalar_t>();
    const scalar_t* parameters = params.data_ptr<scalar_t>();
    scalar_t* values = output.data_ptr<scalar_t>();
    const int64_t digit_count = digits.size(1);
    const int64_t coefficient_count = digits.size(2);
    const int64_t parameter_row_stride = params.stride(0);
    const int64_t parameter_limb_stride = params.stride(1);
    const int64_t coefficient_digit_stride = coefficients.stride(0);
    const int64_t coefficient_row_stride = coefficients.stride(1);
    const int64_t source_stride0 = digits.stride(0);
    const int64_t source_stride1 = digits.stride(1);
    const int64_t source_stride2 = digits.stride(2);
    const int64_t out_stride0 = output.stride(0);
    const int64_t out_stride1 = output.stride(1);
    const int64_t out_stride2 = output.stride(2);
    const int64_t elements =
        digits.size(0) * destination_rows * coefficient_count;
    at::parallel_for(
        0,
        elements,
        fhelium::cpu::adaptive_grain(elements),
        [&](int64_t begin, int64_t end) {
          int64_t index = begin;
          while (index < end) {
            const int64_t batch_row = index / coefficient_count;
            const int64_t row = batch_row % destination_rows;
            const int64_t batch = batch_row / destination_rows;
            const int64_t coefficient_begin =
                index - batch_row * coefficient_count;
            const int64_t coefficient_end = std::min<int64_t>(
                coefficient_count, end - batch_row * coefficient_count);
            const auto constants = fhelium::cpu::load_constants(
                parameters, parameter_row_stride, parameter_limb_stride, row);
            const scalar_t* source_rows = source + batch * source_stride0;
            scalar_t* output_row =
                values + batch * out_stride0 + row * out_stride1;
            for (int64_t coefficient = coefficient_begin;
                 coefficient < coefficient_end;
                 ++coefficient) {
              scalar_t value = fhelium::cpu::multiply(
                  source_rows[coefficient * source_stride2],
                  constants.r2,
                  constants);
              for (int64_t digit = 1; digit < digit_count; ++digit) {
                value = fhelium::cpu::add_lazy(
                    value,
                    fhelium::cpu::multiply(
                        source_rows[digit * source_stride1 +
                                    coefficient * source_stride2],
                        table[(digit - 1) * coefficient_digit_stride +
                              row * coefficient_row_stride],
                        constants),
                    constants.twice_modulus);
              }
              output_row[coefficient * out_stride2] = value;
            }
            index = batch_row * coefficient_count + coefficient_end;
          }
        });
  });
  return out;
}

torch::Tensor mixed_radix_decompose_cpu(
    const torch::Tensor source_residues,
    const torch::Tensor normalizers,
    const torch::Tensor propagation,
    const torch::Tensor modulus_lo,
    const torch::Tensor modulus_hi,
    const torch::Tensor neg_inv_modulus_lo,
    const torch::Tensor neg_inv_modulus_hi) {
  return mixed_radix_decompose_cpu_impl(source_residues,
                                        normalizers,
                                        propagation,
                                        modulus_lo,
                                        modulus_hi,
                                        neg_inv_modulus_lo,
                                        neg_inv_modulus_hi,
                                        std::nullopt);
}

void mixed_radix_decompose_out_cpu(const torch::Tensor source_residues,
                                   const torch::Tensor normalizers,
                                   const torch::Tensor propagation,
                                   const torch::Tensor modulus_lo,
                                   const torch::Tensor modulus_hi,
                                   const torch::Tensor neg_inv_modulus_lo,
                                   const torch::Tensor neg_inv_modulus_hi,
                                   torch::Tensor out) {
  mixed_radix_decompose_cpu_impl(source_residues,
                                 normalizers,
                                 propagation,
                                 modulus_lo,
                                 modulus_hi,
                                 neg_inv_modulus_lo,
                                 neg_inv_modulus_hi,
                                 out);
}

torch::Tensor mixed_radix_extend_cpu(const torch::Tensor components,
                                     const torch::Tensor coefficients,
                                     const torch::Tensor params,
                                     int64_t destination_rows) {
  return mixed_radix_extend_cpu_impl(
      components, coefficients, params, destination_rows, std::nullopt);
}

void mixed_radix_extend_out_cpu(const torch::Tensor components,
                                const torch::Tensor coefficients,
                                const torch::Tensor params,
                                int64_t destination_rows,
                                torch::Tensor out) {
  mixed_radix_extend_cpu_impl(
      components, coefficients, params, destination_rows, out);
}

}  // namespace

namespace fhelium::rns::cpu {

at::Tensor montgomery_mul(const at::Tensor& a,
                          const at::Tensor& b,
                          const at::Tensor& p) {
  return binary_cpu<BinaryOperation::kMontgomeryMul>(
      a, b, p, "rns_montgomery_mul");
}

void montgomery_weighted_sums_out(const WeightedSumOperands& sums,
                                  const at::Tensor& rns_params,
                                  at::Tensor& out) {
  check_cpu_peer(sums.ciphertexts[0],
                 rns_params,
                 "montgomery_weighted_sums",
                 "rns_params");
  AT_DISPATCH_INTEGRAL_TYPES(
      rns_params.scalar_type(), "montgomery_weighted_sums_cpu", [&] {
        weighted_sums_loop<scalar_t>(sums, rns_params, out);
      });
}

void montgomery_mul_cyclic_compressed_out(const at::Tensor& a,
                                          const at::Tensor& b,
                                          const at::Tensor& p,
                                          at::Tensor& out) {
  compressed_cpu<RepetitionLayout::kCyclic>(
      a, b, p, out, "rns_montgomery_mul_cyclic_compressed");
}

void montgomery_mul_contiguous_compressed_out(const at::Tensor& a,
                                              const at::Tensor& b,
                                              const at::Tensor& p,
                                              at::Tensor& out) {
  compressed_cpu<RepetitionLayout::kContiguous>(
      a, b, p, out, "rns_montgomery_mul_contiguous_compressed");
}

void montgomery_mul_row_scalars_(at::Tensor& residues,
                                 const at::Tensor& row_scalars,
                                 const at::Tensor& rns_params) {
  ::row_scalars_cpu_(residues, row_scalars, rns_params);
}

void to_montgomery_(at::Tensor& a, const at::Tensor& p) {
  unary_cpu<UnaryOperation::kToMontgomery>(a, p, "rns_to_montgomery");
}

void from_montgomery_(at::Tensor& a, const at::Tensor& p) {
  unary_cpu<UnaryOperation::kFromMontgomery>(a, p, "rns_from_montgomery");
}

void montgomery_mul_out(const at::Tensor& a,
                        const at::Tensor& b,
                        const at::Tensor& p,
                        at::Tensor& out) {
  binary_cpu_into<BinaryOperation::kMontgomeryMul>(
      out, a, b, p, "rns_montgomery_mul_out");
}

void add_lazy_out(const at::Tensor& a,
                  const at::Tensor& b,
                  const at::Tensor& p,
                  at::Tensor& out) {
  binary_cpu_into<BinaryOperation::kAddLazy>(out, a, b, p, "rns_add_lazy_out");
}

void add_lazy_with_twice_modulus_out(const at::Tensor& lhs,
                                     const at::Tensor& rhs,
                                     const at::Tensor& twice_modulus,
                                     at::Tensor& out) {
  ::add_lazy_twice_modulus_cpu(out, lhs, rhs, twice_modulus);
}

void sub_lazy_out(const at::Tensor& a,
                  const at::Tensor& b,
                  const at::Tensor& p,
                  at::Tensor& out) {
  binary_cpu_into<BinaryOperation::kSubLazy>(out, a, b, p, "rns_sub_lazy_out");
}

void reduce_to_standard_(at::Tensor& a, const at::Tensor& p) {
  unary_cpu<UnaryOperation::kReduceToStandard>(a, p, "rns_reduce_to_standard");
}

void center_residues_(at::Tensor& a, const at::Tensor& p) {
  unary_cpu<UnaryOperation::kCenter>(a, p, "rns_center_residues");
}

void shift_residues_positive_(at::Tensor& a, const at::Tensor& p) {
  unary_cpu<UnaryOperation::kShiftPositive>(a, p, "rns_shift_positive");
}

at::Tensor lift_integer_coefficients(const at::Tensor& coefficients,
                                     const at::Tensor& twice_modulus) {
  return ::lift_integer_cpu(coefficients, twice_modulus);
}

at::Tensor mixed_radix_decompose(
    const at::Tensor& source_residues,
    const at::Tensor& mixed_radix_normalizers,
    const at::Tensor& mixed_radix_propagation_coefficients,
    const at::Tensor& modulus_lo,
    const at::Tensor& modulus_hi,
    const at::Tensor& neg_inv_modulus_lo,
    const at::Tensor& neg_inv_modulus_hi) {
  return ::mixed_radix_decompose_cpu(source_residues,
                                     mixed_radix_normalizers,
                                     mixed_radix_propagation_coefficients,
                                     modulus_lo,
                                     modulus_hi,
                                     neg_inv_modulus_lo,
                                     neg_inv_modulus_hi);
}

void mixed_radix_decompose_out(
    const at::Tensor& source_residues,
    const at::Tensor& mixed_radix_normalizers,
    const at::Tensor& mixed_radix_propagation_coefficients,
    const at::Tensor& modulus_lo,
    const at::Tensor& modulus_hi,
    const at::Tensor& neg_inv_modulus_lo,
    const at::Tensor& neg_inv_modulus_hi,
    at::Tensor& out) {
  ::mixed_radix_decompose_out_cpu(source_residues,
                                  mixed_radix_normalizers,
                                  mixed_radix_propagation_coefficients,
                                  modulus_lo,
                                  modulus_hi,
                                  neg_inv_modulus_lo,
                                  neg_inv_modulus_hi,
                                  out);
}

at::Tensor mixed_radix_basis_extend_to_montgomery(
    const at::Tensor& mixed_radix_components,
    const at::Tensor& basis_extension_coefficients,
    const at::Tensor& rns_params,
    int64_t destination_row_count) {
  return ::mixed_radix_extend_cpu(mixed_radix_components,
                                  basis_extension_coefficients,
                                  rns_params,
                                  destination_row_count);
}

void mixed_radix_basis_extend_to_montgomery_out(
    const at::Tensor& mixed_radix_components,
    const at::Tensor& basis_extension_coefficients,
    const at::Tensor& rns_params,
    int64_t destination_row_count,
    at::Tensor& out) {
  ::mixed_radix_extend_out_cpu(mixed_radix_components,
                               basis_extension_coefficients,
                               rns_params,
                               destination_row_count,
                               out);
}

}  // namespace fhelium::rns::cpu

#include <fhelium/ckks_tables.h>

#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <c10/util/Exception.h>
#include <c10/util/complex.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "host_modular.h"

namespace fhelium::ckks {
namespace {

namespace host = ::fhelium::detail_host;

constexpr double kPi = 3.141592653589793;

void check_log_n(int64_t log_n, const char* operation) {
  TORCH_CHECK_VALUE(log_n >= 1 && log_n <= 30,
                    operation,
                    " requires 1 <= log_n <= 30, got ",
                    log_n);
}

at::Tensor long_tensor(const std::vector<int64_t>& values) {
  auto out = at::empty({static_cast<int64_t>(values.size())},
                       at::TensorOptions().dtype(at::kLong));
  std::copy(
      values.begin(), values.end(), static_cast<int64_t*>(out.data_ptr()));
  return out;
}

}  // namespace

int64_t rotation_galois_element(int64_t log_n, int64_t step) {
  check_log_n(log_n, "rotation_galois_element");
  const int64_t n = int64_t{1} << log_n;
  const int64_t reduced = ((-step % n) + n) % n;
  return static_cast<int64_t>(host::pow_mod(
      5, static_cast<uint64_t>(reduced), static_cast<uint64_t>(2 * n)));
}

std::tuple<at::Tensor, at::Tensor> coefficient_galois_indices(
    int64_t log_n, int64_t galois_element) {
  check_log_n(log_n, "coefficient_galois_indices");
  const int64_t n = int64_t{1} << log_n;
  const int64_t order = 2 * n;
  const int64_t g = ((galois_element % order) + order) % order;
  TORCH_CHECK_VALUE((g & 1) != 0, "galois_element must be odd");
  auto indices = at::empty({n}, at::TensorOptions().dtype(at::kInt));
  auto signs = at::empty({n}, at::TensorOptions().dtype(at::kChar));
  auto* index_data = static_cast<int32_t*>(indices.data_ptr());
  auto* sign_data = static_cast<int8_t*>(signs.data_ptr());
  for (int64_t source = 0; source < n; ++source) {
    const int64_t mapped = g * source % order;
    const int64_t destination = mapped % n;
    index_data[destination] = static_cast<int32_t>(source);
    sign_data[destination] = ((mapped / n) & 1) != 0 ? -1 : 1;
  }
  return {indices, signs};
}

std::tuple<at::Tensor, at::Tensor> slot_permutations(int64_t log_n) {
  check_log_n(log_n, "slot_permutations");
  const int64_t n = int64_t{1} << log_n;
  const int64_t half = n / 2;
  std::vector<int64_t> pre(half);
  std::vector<int64_t> post(n);
  uint64_t value = 1;
  for (int64_t i = 0; i < half; ++i) {
    pre[i] = static_cast<int64_t>((value - 1) / 2);
    value = value * 5 % static_cast<uint64_t>(2 * n);
  }
  for (int64_t i = 0; i < half; ++i) {
    post[pre[i]] = i;
    post[n - 1 - pre[i]] = n - 1 - i;
  }
  return {long_tensor(pre), long_tensor(post)};
}

int64_t periodic_extent(int64_t period, int64_t log_n) {
  check_log_n(log_n, "periodic_extent");
  const int64_t n = int64_t{1} << log_n;
  TORCH_CHECK_VALUE(
      period >= 1 && (period & (period - 1)) == 0 && (n / 2) % period == 0,
      "Periodic slot count must be a power of two dividing N/2");
  const int64_t extent = 2 * period;
  TORCH_CHECK_VALUE(extent < n,
                    "The periodic message must admit a shorter encoded axis");
  return extent;
}

at::Tensor periodic_slot_positions(int64_t extent) {
  TORCH_CHECK_VALUE(extent >= 2 && (extent & (extent - 1)) == 0,
                    "extent must be a power of two of at least two");
  const auto order = static_cast<uint64_t>(2 * extent);
  std::vector<int64_t> positions(extent / 2);
  uint64_t value = 1 % order;
  for (int64_t i = 0; i < extent / 2; ++i) {
    positions[i] = (static_cast<int64_t>(value) - 1) / 2;
    value = host::mul_mod(value, 5 % order, order);
  }
  return long_tensor(positions);
}

at::Tensor slot_twist(int64_t length, bool inverse, c10::Device device) {
  TORCH_CHECK_VALUE(length >= 1, "slot_twist requires a positive length");
  const auto indices =
      at::arange(length, at::TensorOptions().dtype(at::kDouble).device(device));
  const c10::complex<double> unit(inverse ? 0.0 : -0.0, inverse ? kPi : -kPi);
  return indices.mul(unit).div(length).exp();
}

}  // namespace fhelium::ckks

#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>

#include <cstdint>
#include <vector>

namespace fhelium::rns {

// Expansion of a stored plaintext row $u$ of extent $U$ to coefficient or NTT
// index $j$ of a ring of dimension $N$. A dense row is the cyclic layout with
// $U = N$.
//   kCyclic:        $u_{j \bmod U}$
//   kContiguous:    $u_{\lfloor j U / N \rfloor}$
//   kStridedSparse: $u_{j U / N}$ when $N/U$ divides $j$, otherwise the
//                   implicit value of the row.
enum class WeightedSumLayout : int64_t {
  kCyclic = 0,
  kContiguous = 1,
  kStridedSparse = 2,
};

// Operands of `montgomery_weighted_sums` in backend form.
//
// `ciphertexts` are [batch, limb, N] views with one shape and per-term strides,
// where batch flattens [component, *batch]. The plaintexts have one of three
// forms:
//
// - `plaintexts`: row-major over [group, term], each contiguous
//   [plaintext_batch, limb, U]; `implicit[i]` is a contiguous
//   [plaintext_batch, limb] Tensor for a strided-sparse plaintext `i` and
//   undefined otherwise, and `layouts` holds one layout per plaintext.
// - `table`: a contiguous int64 Tensor on the ciphertext device holding the
//   plaintext words (see weighted_sums_kernels.hpp) in (term, group) order,
//   followed with `sparse` by the implicit-row addresses in the same order.
// - `stacked`: one [group, term, plaintext_batch, limb, U] Tensor whose items
//   are contiguous and whose group and term strides are `group_stride` and
//   `term_stride` elements; `stacked_implicit` is the matching
//   [group, term, plaintext_batch, limb] Tensor of a strided-sparse layout.
//
// In the table and stacked forms `layouts` holds the one shared layout and
// `extent` the shared U. Plaintext batch index `b mod plaintext_batch` serves
// ciphertext batch index `b`.
struct WeightedSumOperands {
  std::vector<at::Tensor> ciphertexts;
  std::vector<at::Tensor> plaintexts;
  std::vector<at::Tensor> implicit;
  std::vector<WeightedSumLayout> layouts;
  at::Tensor table;
  at::Tensor stacked;
  at::Tensor stacked_implicit;
  int64_t term_stride = 0;
  int64_t group_stride = 0;
  int64_t implicit_term_stride = 0;
  int64_t implicit_group_stride = 0;
  int64_t extent = 0;
  int64_t group_count = 0;
  int64_t component_count = 0;
  int64_t plaintext_batch = 0;
  bool sparse = false;
  bool common_ciphertext_strides = true;
};

namespace weighted_sums {

// Table word of one plaintext: device address in bits 0-55, log2 of the stored
// extent U in bits 56-61 and the WeightedSumLayout in bits 62-63.
constexpr int kAddressBits = 56;
constexpr uint64_t kAddressMask = (uint64_t{1} << kAddressBits) - 1;

inline int log2_extent(int64_t extent) {
  int bits = 0;
  while ((int64_t{1} << bits) < extent) ++bits;
  return bits;
}

// Table word of a plaintext item stored at `address`.
inline int64_t plaintext_word(const void* address,
                              int64_t extent,
                              WeightedSumLayout layout) {
  const auto value =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(address));
  TORCH_CHECK(value >> kAddressBits == 0,
              "montgomery_weighted_sums requires device addresses below 2^56");
  return static_cast<int64_t>(
      value | (static_cast<uint64_t>(log2_extent(extent)) << kAddressBits) |
      (static_cast<uint64_t>(layout) << 62));
}

}  // namespace weighted_sums

}  // namespace fhelium::rns

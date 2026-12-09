#pragma once

// Grouped plaintext weighted-sum kernels shared by the CUDA and HIP backends.
//
// One launch evaluates y_g = sum_t c_t p~_{g,t} R^{-1} mod q for every group g,
// term t, row and coefficient. A thread owns kCoefficients adjacent
// coefficients of one row in kShared batch entries that read the same
// plaintext row, and kGroups consecutive groups; it reads each ciphertext
// coefficient once per term and accumulates the integer
// products c_t p~_{g,t} without per-term reduction. Group tiles are the
// fastest grid axis, so blocks that share a ciphertext tile run together and
// reuse it from L2. Plaintext rows are read in their stored layout.
//
// Overflow-free accumulation:
//   - q < 2^30 (every int32 prime and narrow int64 primes): residues below
//     2^32 give 64-bit products, summed in a 96-bit integer S. Two word-level
//     Montgomery steps give S 2^{-64} mod q; the result is S R^{-1} after the
//     factor 2^{64} R^{-1} mod q (4 for R = 2^62, 2^32 for R = 2^32).
//   - int64 primes q >= 2^30: residues in [0, 2q) give products below
//     q 2^64; S is kept in two words whose high word stays below q by
//     subtracting q 2^64. One Montgomery reduction with R = 2^62 gives
//     S R^{-1} mod q.
// Neither sum overflows for fewer than 2^32 terms.

#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "../common/launch.h"
#include "../common/rns_parameters.h"
#include "weighted_sums.h"

namespace fhelium::rns::weighted_sums {

constexpr int kBlockSize = fhelium::work::kBlockSize;
constexpr int kTableTerms = 64;

// Plaintext words of a launch are read from `plaintext_words` and
// `implicit_words` in (term, group) order or, when `plaintext_words` is null,
// formed from the word of item (0, 0) of a stacked Tensor and the byte
// strides of its term and group axes.
template <typename scalar_t>
struct Launch {
  scalar_t* out;
  // Ciphertext addresses by term.
  const int64_t* table;
  const int64_t* ciphertext_strides;
  int64_t stride0;
  int64_t stride1;
  const int64_t* plaintext_words;
  const int64_t* implicit_words;
  int64_t stacked_word;
  int64_t term_bytes;
  int64_t group_bytes;
  int64_t implicit_base;
  int64_t implicit_term_bytes;
  int64_t implicit_group_bytes;
  const scalar_t* params;
  int64_t param_stride0;
  int64_t param_stride1;
  int terms;
  int groups;
  int limbs;
  int log_ring;
  int log_extent;
  int plaintext_batch;
  int batch_per_component;
  // Batch distance between the kShared entries of one thread.
  int shared_step;
  // Row index, over (batch, limb), of the launch's first grid z index.
  int64_t first_row;
};

// Kernel specialization for plaintexts that share one layout and extent;
// kMixedLayouts decodes the layout and extent of every table word.
constexpr int kMixedLayouts = 3;

// kCount adjacent residues accessed with one vector load or store.
template <typename scalar_t, int kCount>
struct alignas(sizeof(scalar_t) * kCount) Vector {
  scalar_t values[kCount];
};

struct NarrowSum {
  uint32_t w0 = 0;
  uint32_t w1 = 0;
  uint32_t w2 = 0;
};

struct WideSum {
  uint64_t lo = 0;
  uint64_t hi = 0;
};

// S += a b for a, b < 2^32.
__device__ __forceinline__ void accumulate(NarrowSum& sum,
                                           uint64_t a,
                                           uint64_t b,
                                           uint64_t) {
  const auto x = static_cast<uint32_t>(a);
  const auto y = static_cast<uint32_t>(b);
#if defined(__CUDA_ARCH__)
  asm("mad.lo.cc.u32 %0, %3, %4, %0;\n\t"
      "madc.hi.cc.u32 %1, %3, %4, %1;\n\t"
      "addc.u32 %2, %2, 0;"
      : "+r"(sum.w0), "+r"(sum.w1), "+r"(sum.w2)
      : "r"(x), "r"(y));
#else
  const uint64_t product = static_cast<uint64_t>(x) * y;
  const uint64_t low =
      ((static_cast<uint64_t>(sum.w1) << 32) | sum.w0) + product;
  sum.w2 += low < product;
  sum.w0 = static_cast<uint32_t>(low);
  sum.w1 = static_cast<uint32_t>(low >> 32);
#endif
}

// S += a b - j q 2^64 for a, b < 2q, keeping the high word below q.
__device__ __forceinline__ void accumulate(WideSum& sum,
                                           uint64_t a,
                                           uint64_t b,
                                           uint64_t q) {
  const uint64_t low = a * b;
  const uint64_t high = __umul64hi(a, b);
  sum.lo += low;
  const uint64_t next = sum.hi + high + (sum.lo < low ? 1 : 0);
  sum.hi = next >= q ? next - q : next;
}

template <typename scalar_t>
struct RowConstants {
  uint64_t q;
  uint64_t neg_inverse;
};

// S R^{-1} mod q in [0, q).
template <typename scalar_t>
__device__ __forceinline__ uint64_t finish(const NarrowSum& sum,
                                           const RowConstants<scalar_t>& row) {
  const auto k = static_cast<uint32_t>(row.neg_inverse);
  const uint64_t low = (static_cast<uint64_t>(sum.w1) << 32) | sum.w0;
  const uint64_t first = static_cast<uint64_t>(sum.w0 * k) * row.q;
  const uint64_t added = low + first;
  const uint64_t shifted = (static_cast<uint64_t>(sum.w2) << 32) +
                           (added >> 32) +
                           (static_cast<uint64_t>(added < first) << 32);
  const uint64_t second =
      static_cast<uint64_t>(static_cast<uint32_t>(shifted) * k) * row.q;
  uint64_t value = (shifted + second) >> 32;  // S 2^{-64} mod q, below 2q
  value = value >= row.q ? value - row.q : value;
  if constexpr (sizeof(scalar_t) == sizeof(int32_t)) {
    return (value << 32) % row.q;
  } else {
    value <<= 2;
    value = value >= 2 * row.q ? value - 2 * row.q : value;
    return value >= row.q ? value - row.q : value;
  }
}

template <typename scalar_t>
__device__ __forceinline__ uint64_t finish(const WideSum& sum,
                                           const RowConstants<scalar_t>& row) {
  constexpr uint64_t mask = (uint64_t{1} << 62) - 1;
  const uint64_t m = (sum.lo * row.neg_inverse) & mask;
  const uint64_t low = m * row.q;
  const uint64_t added = sum.lo + low;
  const uint64_t high = sum.hi + __umul64hi(m, row.q) + (added < low ? 1 : 0);
  uint64_t value = (high << 2) | (added >> 62);  // below 5q
  value = value >= 4 * row.q ? value - 4 * row.q : value;
  value = value >= 2 * row.q ? value - 2 * row.q : value;
  return value >= row.q ? value - row.q : value;
}

// Plaintext value of one table word at ring index `index`.
template <typename scalar_t>
__device__ __forceinline__ uint64_t plaintext_value(uint64_t word,
                                                    int64_t implicit_word,
                                                    int64_t plaintext_row,
                                                    int index,
                                                    int log_ring) {
  const int log_extent = static_cast<int>((word >> kAddressBits) & 63);
  const auto layout = static_cast<WeightedSumLayout>(word >> 62);
  const int shift = log_ring - log_extent;
  const auto* values = reinterpret_cast<const scalar_t*>(
                           static_cast<uintptr_t>(word & kAddressMask)) +
                       (plaintext_row << log_extent);
  scalar_t value;
  if (layout == WeightedSumLayout::kCyclic) {
    value = values[index & ((1 << log_extent) - 1)];
  } else if (layout == WeightedSumLayout::kContiguous ||
             (index & ((1 << shift) - 1)) == 0) {
    value = values[index >> shift];
  } else {
    value = reinterpret_cast<const scalar_t*>(
        static_cast<intptr_t>(implicit_word))[plaintext_row];
  }
  return static_cast<std::make_unsigned_t<scalar_t>>(value);
}

template <typename scalar_t,
          typename Sum,
          int kLayout,
          int kGroups,
          int kCoefficients,
          int kTerms,
          int kShared,
          bool kStrided>
__device__ __forceinline__ void weighted_sums_block(
    const Launch<scalar_t>& args,
    const RowConstants<scalar_t>& constants,
    int row,
    int batch,
    int coefficient,
    bool writes) {
  const int first_group = blockIdx.x * kGroups;
  const int64_t plaintext_row =
      static_cast<int64_t>(batch % args.plaintext_batch) * args.limbs + row;
  int64_t ciphertext_offset[kShared];
  if constexpr (!kStrided) {
#pragma unroll
    for (int s = 0; s < kShared; ++s)
      ciphertext_offset[s] =
          static_cast<int64_t>(batch + s * args.shared_step) * args.stride0 +
          row * args.stride1 + coefficient;
  }
  // Groups past the last one repeat it; their sums are not written.
  int groups[kGroups];
#pragma unroll
  for (int g = 0; g < kGroups; ++g)
    groups[g] = min(first_group + g, args.groups - 1);
  __shared__ int64_t chunk_ciphertexts[kTableTerms][kStrided ? kShared : 1];
  __shared__ int64_t chunk_words[kTableTerms][kGroups];
  __shared__ int64_t chunk_implicit[kTableTerms][kGroups];
  // With one shared layout and extent U, a thread's kCoefficients adjacent
  // ring indices map to one stored value (contiguous and strided_sparse with
  // N/U >= kCoefficients) or to adjacent stored values (cyclic with
  // U >= kCoefficients); other extents read each value separately.
  const int64_t row_offset = plaintext_row << args.log_extent;
  const int shift = args.log_ring - args.log_extent;
  constexpr int kLogCoefficients =
      kCoefficients == 1 ? 0 : (kCoefficients == 2 ? 1 : 2);
  const bool packed = kLayout == static_cast<int>(WeightedSumLayout::kCyclic)
                          ? args.log_extent >= kLogCoefficients
                          : shift >= kLogCoefficients;
  const int first_offset =
      kLayout == static_cast<int>(WeightedSumLayout::kCyclic)
          ? coefficient & ((1 << args.log_extent) - 1)
          : coefficient >> shift;
  const bool first_sampled = (coefficient & ((1 << shift) - 1)) == 0;
  Sum sums[kShared][kGroups][kCoefficients];
  using unsigned_t = std::make_unsigned_t<scalar_t>;
  // All loads of `count` terms are issued before their products accumulate.
  const auto step = [&](int term, auto count) {
    constexpr int kCount = decltype(count)::value;
    Vector<scalar_t, kCoefficients> a[kCount][kShared];
    uint64_t b[kCount][kGroups][kCoefficients];
#pragma unroll
    for (int u = 0; u < kCount; ++u) {
#pragma unroll
      for (int s = 0; s < kShared; ++s)
        a[u][s] = *reinterpret_cast<const Vector<scalar_t, kCoefficients>*>(
            reinterpret_cast<const scalar_t*>(static_cast<intptr_t>(
                chunk_ciphertexts[term + u][kStrided ? s : 0])) +
            (kStrided ? coefficient : ciphertext_offset[s]));
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        const auto word = static_cast<uint64_t>(chunk_words[term + u][g]);
        if constexpr (kLayout == kMixedLayouts) {
          const int64_t implicit_word =
              (word >> 62) ==
                      static_cast<uint64_t>(WeightedSumLayout::kStridedSparse)
                  ? chunk_implicit[term + u][g]
                  : 0;
#pragma unroll
          for (int v = 0; v < kCoefficients; ++v)
            b[u][g][v] = plaintext_value<scalar_t>(word,
                                                   implicit_word,
                                                   plaintext_row,
                                                   coefficient + v,
                                                   args.log_ring);
          continue;
        }
        const auto* values = reinterpret_cast<const scalar_t*>(
                                 static_cast<uintptr_t>(word & kAddressMask)) +
                             row_offset;
        unsigned_t fill = 0;
        if constexpr (kLayout ==
                      static_cast<int>(WeightedSumLayout::kStridedSparse))
          fill = static_cast<unsigned_t>(
              reinterpret_cast<const scalar_t*>(static_cast<intptr_t>(
                  chunk_implicit[term + u][g]))[plaintext_row]);
        if (packed) {
          if constexpr (kLayout ==
                        static_cast<int>(WeightedSumLayout::kCyclic)) {
            const auto row =
                *reinterpret_cast<const Vector<scalar_t, kCoefficients>*>(
                    values + first_offset);
#pragma unroll
            for (int v = 0; v < kCoefficients; ++v)
              b[u][g][v] = static_cast<unsigned_t>(row.values[v]);
          } else {
            const auto value =
                kLayout == static_cast<int>(WeightedSumLayout::kContiguous) ||
                        first_sampled
                    ? static_cast<unsigned_t>(values[first_offset])
                    : fill;
            b[u][g][0] = value;
#pragma unroll
            for (int v = 1; v < kCoefficients; ++v)
              b[u][g][v] =
                  kLayout == static_cast<int>(WeightedSumLayout::kContiguous)
                      ? value
                      : fill;
          }
        } else {
#pragma unroll
          for (int v = 0; v < kCoefficients; ++v) {
            const int index = coefficient + v;
            const int offset =
                kLayout == static_cast<int>(WeightedSumLayout::kCyclic)
                    ? index & ((1 << args.log_extent) - 1)
                    : index >> shift;
            b[u][g][v] = kLayout == static_cast<int>(
                                        WeightedSumLayout::kStridedSparse) &&
                                 (index & ((1 << shift) - 1)) != 0
                             ? fill
                             : static_cast<unsigned_t>(values[offset]);
          }
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kCount; ++u)
#pragma unroll
      for (int s = 0; s < kShared; ++s)
#pragma unroll
        for (int g = 0; g < kGroups; ++g)
#pragma unroll
          for (int v = 0; v < kCoefficients; ++v)
            accumulate(sums[s][g][v],
                       static_cast<unsigned_t>(a[u][s].values[v]),
                       b[u][g][v],
                       constants.q);
  };
  // The table words of kTableTerms terms are staged in shared memory.
  for (int start = 0; start < args.terms; start += kTableTerms) {
    const int count = min(kTableTerms, args.terms - start);
    __syncthreads();
    for (int i = threadIdx.x; i < count * (2 * kGroups + 1); i += kBlockSize) {
      const int term = i % count;
      const int slot = i / count;
      if (slot == 0) {
        if constexpr (kStrided) {
          const auto* address = reinterpret_cast<const scalar_t*>(
              static_cast<intptr_t>(args.table[start + term]));
          const int64_t stride0 = args.ciphertext_strides[2 * (start + term)];
          const int64_t stride1 =
              args.ciphertext_strides[2 * (start + term) + 1];
#pragma unroll
          for (int s = 0; s < kShared; ++s) {
            const int64_t offset =
                static_cast<int64_t>(batch + s * args.shared_step) * stride0 +
                row * stride1;
            chunk_ciphertexts[term][s] = static_cast<int64_t>(
                reinterpret_cast<intptr_t>(address + offset));
          }
        } else {
          chunk_ciphertexts[term][0] = args.table[start + term];
        }
      } else {
        const int g = (slot - 1) % kGroups;
        const int group = min(first_group + g, args.groups - 1);
        const int64_t word_index =
            static_cast<int64_t>(start + term) * args.groups + group;
        const bool sparse =
            kLayout == kMixedLayouts ||
            kLayout == static_cast<int>(WeightedSumLayout::kStridedSparse);
        if (slot <= kGroups)
          chunk_words[term][g] = args.plaintext_words != nullptr
                                     ? args.plaintext_words[word_index]
                                     : args.stacked_word +
                                           (start + term) * args.term_bytes +
                                           group * args.group_bytes;
        else if (sparse)
          chunk_implicit[term][g] =
              args.implicit_words != nullptr
                  ? args.implicit_words[word_index]
                  : args.implicit_base +
                        (start + term) * args.implicit_term_bytes +
                        group * args.implicit_group_bytes;
      }
    }
    __syncthreads();
    int term = 0;
    for (; term + kTerms <= count; term += kTerms)
      step(term, std::integral_constant<int, kTerms>{});
    for (; term < count; ++term) step(term, std::integral_constant<int, 1>{});
  }
#pragma unroll
  for (int s = 0; s < kShared; ++s) {
    const int entry = batch + s * args.shared_step;
    const int component = entry / args.batch_per_component;
    const int component_batch = entry % args.batch_per_component;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const int group = first_group + g;
      if (group >= args.groups || !writes) break;
      scalar_t* target =
          args.out +
          ((static_cast<int64_t>(component * args.groups + group) *
                args.batch_per_component +
            component_batch) *
               args.limbs +
           row) *
              (int64_t{1} << args.log_ring) +
          coefficient;
      Vector<scalar_t, kCoefficients> result;
#pragma unroll
      for (int v = 0; v < kCoefficients; ++v)
        result.values[v] =
            static_cast<scalar_t>(finish(sums[s][g][v], constants));
      *reinterpret_cast<Vector<scalar_t, kCoefficients>*>(target) = result;
    }
  }
}

template <typename scalar_t,
          int kLayout,
          int kGroups,
          int kCoefficients,
          int kTerms,
          int kShared,
          bool kStrided>
__global__ void __launch_bounds__(kBlockSize)
    weighted_sums_kernel(const Launch<scalar_t> args) {
  // Threads past the ring read its last coefficients and write nothing; every
  // thread takes part in staging the table.
  const int first = (blockIdx.y * kBlockSize + threadIdx.x) * kCoefficients;
  const int coefficient = min(first, (1 << args.log_ring) - kCoefficients);
  const bool writes = first < (1 << args.log_ring);
  const int64_t z = args.first_row + blockIdx.z;
  const int row = static_cast<int>(z % args.limbs);
  const int batch = static_cast<int>(z / args.limbs);
  constexpr int half = sizeof(scalar_t) == sizeof(int32_t) ? 16 : 31;
  const auto parameter = [&](int index) {
    return static_cast<uint64_t>(
        args.params[index * args.param_stride0 + row * args.param_stride1]);
  };
  const RowConstants<scalar_t> constants{
      parameter(RNS_PARAM_MODULUS_LO) |
          (parameter(RNS_PARAM_MODULUS_HI) << half),
      parameter(RNS_PARAM_NEG_INV_MODULUS_LO) |
          (parameter(RNS_PARAM_NEG_INV_MODULUS_HI) << half)};
  if (sizeof(scalar_t) == sizeof(int32_t) ||
      constants.q < (uint64_t{1} << 30)) {
    weighted_sums_block<scalar_t,
                        NarrowSum,
                        kLayout,
                        kGroups,
                        kCoefficients,
                        kTerms,
                        kShared,
                        kStrided>(
        args, constants, row, batch, coefficient, writes);
  } else if constexpr (sizeof(scalar_t) == sizeof(int64_t)) {
    weighted_sums_block<scalar_t,
                        WideSum,
                        kLayout,
                        kGroups,
                        kCoefficients,
                        kTerms,
                        kShared,
                        kStrided>(
        args, constants, row, batch, coefficient, writes);
  }
}

template <int kWords>
struct TableWords {
  int64_t values[kWords];
};

template <int kWords>
__global__ void write_table_kernel(int64_t* table,
                                   const TableWords<kWords> words,
                                   int count) {
  for (int index = threadIdx.x; index < count; index += blockDim.x)
    table[index] = words.values[index];
}

// Ciphertext addresses by term, followed by per-term outer strides when they
// differ. For Tensor-list plaintexts, the remaining entries hold
// plaintext words by (term, group) followed, with a strided-sparse
// plaintext, by implicit-row addresses by (term, group).
inline std::vector<int64_t> table_words(const WeightedSumOperands& sums) {
  const auto terms = static_cast<int64_t>(sums.ciphertexts.size());
  const int64_t groups = sums.group_count;
  const bool listed = !sums.table.defined() && !sums.stacked.defined();
  std::vector<int64_t> words;
  const int64_t ciphertext_words =
      terms * (sums.common_ciphertext_strides ? 1 : 3);
  words.reserve(ciphertext_words +
                (listed ? groups * terms * (sums.sparse ? 2 : 1) : 0));
  for (const auto& ciphertext : sums.ciphertexts)
    words.push_back(static_cast<int64_t>(
        reinterpret_cast<intptr_t>(ciphertext.data_ptr())));
  if (!sums.common_ciphertext_strides) {
    for (const auto& ciphertext : sums.ciphertexts) {
      words.push_back(ciphertext.stride(0));
      words.push_back(ciphertext.stride(1));
    }
  }
  if (!listed) return words;
  for (int64_t term = 0; term < terms; ++term)
    for (int64_t group = 0; group < groups; ++group) {
      const auto& plaintext = sums.plaintexts[group * terms + term];
      words.push_back(plaintext_word(plaintext.data_ptr(),
                                     plaintext.size(2),
                                     sums.layouts[group * terms + term]));
    }
  if (sums.sparse) {
    for (int64_t term = 0; term < terms; ++term)
      for (int64_t group = 0; group < groups; ++group) {
        const auto& implicit = sums.implicit[group * terms + term];
        words.push_back(implicit.defined()
                            ? static_cast<int64_t>(reinterpret_cast<intptr_t>(
                                  implicit.data_ptr()))
                            : 0);
      }
  }
  return words;
}

// Writes the table with kernels whose arguments carry the words, so that the
// upload is ordered on `stream` and recorded by stream capture.
template <int kWords, typename Stream, typename Check>
at::Tensor upload_table(const std::vector<int64_t>& words,
                        const at::TensorOptions& options,
                        Stream stream,
                        Check check) {
  auto table =
      at::empty({static_cast<int64_t>(words.size())}, options.dtype(at::kLong));
  auto* const data = static_cast<int64_t*>(table.data_ptr());
  for (size_t offset = 0; offset < words.size(); offset += kWords) {
    const int count =
        static_cast<int>(std::min<size_t>(kWords, words.size() - offset));
    TableWords<kWords> chunk;
    std::memcpy(chunk.values, words.data() + offset, count * sizeof(int64_t));
    fhelium_launch(
        write_table_kernel<kWords>,
        fhelium::work::write_table(count).config,
        stream,
        [&](fhelium::describe::Work& work) {
          work.add(fhelium::work::write_table(count), {data + offset});
        },
        data + offset,
        chunk,
        count);
    check();
  }
  return table;
}

// Launches of the tile `kTile` (fhelium::work::WeightedSumTile) with
// `coefficients` coefficients per thread, kTile.coefficients or 1.
template <typename scalar_t,
          int kLayout,
          const fhelium::work::WeightedSumTile& kTile,
          typename Stream>
void dispatch_tile(const Launch<scalar_t>& args,
                   const WeightedSumOperands& sums,
                   int64_t batches,
                   int64_t coefficients,
                   Stream stream) {
  constexpr int kGroups = kTile.groups;
  constexpr int kTerms = kTile.terms;
  constexpr int kShared = kTile.shared;
  using fhelium::work::kMaximumGridZ;
  const int64_t ring = int64_t{1} << args.log_ring;
  // Grid z enumerates (batch, limb) rows in launches of at most
  // kMaximumGridZ.
  const int64_t rows = batches / kShared * args.limbs;
  const auto run = [&](auto coefficients, auto strided) {
    constexpr int kCount = decltype(coefficients)::value;
    constexpr bool kStrided = decltype(strided)::value;
    for (int64_t first = 0; first < rows; first += kMaximumGridZ) {
      auto part = args;
      part.first_row = first;
      part.shared_step = static_cast<int>(batches / kShared);
      const fhelium::work::WeightedSumTile tile{
          kGroups, kCount, kTerms, kShared};
      const auto tile_rows = std::min(kMaximumGridZ, rows - first);
      fhelium_launch(
          weighted_sums_kernel<scalar_t,
                               kLayout,
                               kGroups,
                               kCount,
                               kTerms,
                               kShared,
                               kStrided>,
          fhelium::work::weighted_sums_config(
              tile, args.groups, ring, tile_rows),
          stream,
          [&](fhelium::describe::Work& work) {
            fhelium::describe::Operands operands;
            for (const auto& ciphertext : sums.ciphertexts)
              operands.push_back(ciphertext.data_ptr());
            int64_t plaintexts = 0;
            if (sums.stacked.defined()) {
              operands.push_back(sums.stacked.data_ptr());
            } else if (!sums.plaintexts.empty()) {
              for (const auto& plaintext : sums.plaintexts)
                operands.push_back(plaintext.data_ptr());
              plaintexts = static_cast<int64_t>(sums.plaintexts.size());
            } else {
              operands.push_back(sums.table.data_ptr());
            }
            operands.push_back(args.out + first * ring);
            const auto plaintext_bytes = int64_t{args.limbs} *
                                         args.plaintext_batch *
                                         (int64_t{1} << args.log_extent) *
                                         static_cast<int64_t>(sizeof(scalar_t));
            work.add(fhelium::work::weighted_sums(
                         tile,
                         args.groups,
                         args.terms,
                         ring,
                         tile_rows,
                         static_cast<int64_t>(sums.ciphertexts.size()),
                         plaintexts,
                         plaintext_bytes,
                         sizeof(scalar_t)),
                     operands);
          },
          part);
    }
  };
  const auto select_width = [&](auto strided) {
    if (coefficients == kTile.coefficients)
      run(std::integral_constant<int, kTile.coefficients>{}, strided);
    else
      run(std::integral_constant<int, 1>{}, strided);
  };
  if (args.ciphertext_strides != nullptr)
    select_width(std::true_type{});
  else
    select_width(std::false_type{});
}

// Launches of the tile that fhelium::work::weighted_sums_tile selects.
template <typename scalar_t, int kLayout, typename Stream>
void dispatch_pairs(const Launch<scalar_t>& args,
                    const WeightedSumOperands& sums,
                    int64_t batches,
                    Stream stream) {
  const auto tile = fhelium::work::weighted_sums_tile(
      kLayout == static_cast<int>(WeightedSumLayout::kCyclic),
      batches,
      args.plaintext_batch,
      int64_t{1} << args.log_ring);
  if (tile.shared == fhelium::work::kPairedTile.shared)
    dispatch_tile<scalar_t, kLayout, fhelium::work::kPairedTile>(
        args, sums, batches, tile.coefficients, stream);
  else
    dispatch_tile<scalar_t, kLayout, fhelium::work::kSingleTile>(
        args, sums, batches, tile.coefficients, stream);
}

template <typename scalar_t, typename Stream>
void dispatch_shape(const Launch<scalar_t>& args,
                    const WeightedSumOperands& sums,
                    int layout,
                    int64_t batches,
                    Stream stream) {
  switch (layout) {
    case static_cast<int>(WeightedSumLayout::kCyclic):
      return dispatch_pairs<scalar_t, 0>(args, sums, batches, stream);
    case static_cast<int>(WeightedSumLayout::kContiguous):
      return dispatch_pairs<scalar_t, 1>(args, sums, batches, stream);
    case static_cast<int>(WeightedSumLayout::kStridedSparse):
      return dispatch_pairs<scalar_t, 2>(args, sums, batches, stream);
    default:
      return dispatch_pairs<scalar_t, kMixedLayouts>(
          args, sums, batches, stream);
  }
}

template <typename scalar_t>
Launch<scalar_t> arguments(const WeightedSumOperands& sums,
                           const at::Tensor& table,
                           const at::Tensor& params,
                           at::Tensor& out,
                           int log_ring,
                           int log_extent) {
  const auto& reference = sums.ciphertexts[0];
  const auto terms = static_cast<int64_t>(sums.ciphertexts.size());
  const int64_t* words = table.data_ptr<int64_t>();
  Launch<scalar_t> args{};
  args.out = out.data_ptr<scalar_t>();
  args.table = words;
  args.stride0 = reference.stride(0);
  args.stride1 = reference.stride(1);
  const int64_t ciphertext_words =
      terms * (sums.common_ciphertext_strides ? 1 : 3);
  args.ciphertext_strides =
      sums.common_ciphertext_strides ? nullptr : words + terms;
  if (sums.stacked.defined()) {
    const int64_t size = sums.stacked.element_size();
    args.stacked_word =
        plaintext_word(sums.stacked.data_ptr(), sums.extent, sums.layouts[0]);
    args.term_bytes = sums.term_stride * size;
    args.group_bytes = sums.group_stride * size;
    if (sums.stacked_implicit.defined()) {
      args.implicit_base = static_cast<int64_t>(
          reinterpret_cast<intptr_t>(sums.stacked_implicit.data_ptr()));
      args.implicit_term_bytes = sums.implicit_term_stride * size;
      args.implicit_group_bytes = sums.implicit_group_stride * size;
    }
  } else {
    args.plaintext_words = sums.table.defined() ? sums.table.data_ptr<int64_t>()
                                                : words + ciphertext_words;
    args.implicit_words =
        sums.sparse ? args.plaintext_words + sums.group_count * terms : nullptr;
  }
  args.params = params.data_ptr<scalar_t>();
  args.param_stride0 = params.stride(0);
  args.param_stride1 = params.stride(1);
  args.terms = static_cast<int>(terms);
  args.groups = static_cast<int>(sums.group_count);
  args.limbs = static_cast<int>(reference.size(1));
  args.log_ring = log_ring;
  args.log_extent = log_extent;
  args.plaintext_batch = static_cast<int>(sums.plaintext_batch);
  args.batch_per_component =
      static_cast<int>(reference.size(0) / sums.component_count);
  args.first_row = 0;
  return args;
}

template <int kWords, typename Stream, typename Check>
void launch(const WeightedSumOperands& sums,
            const at::Tensor& params,
            at::Tensor& out,
            Stream stream,
            Check check) {
  const auto& reference = sums.ciphertexts[0];
  const int64_t batches = reference.size(0);
  const auto table =
      upload_table<kWords>(table_words(sums), out.options(), stream, check);
  const int log_ring = log2_extent(reference.size(2));
  // One layout and extent for every plaintext selects a specialized kernel.
  int layout = static_cast<int>(sums.layouts[0]);
  int64_t extent = sums.extent;
  if (sums.plaintexts.empty()) {
    TORCH_CHECK(sums.layouts.size() == 1,
                "montgomery_weighted_sums requires one layout for a plaintext "
                "table or stacked plaintexts");
  } else {
    extent = sums.plaintexts[0].size(2);
    for (size_t index = 1; index < sums.plaintexts.size(); ++index) {
      if (static_cast<int>(sums.layouts[index]) != layout ||
          sums.plaintexts[index].size(2) != extent)
        layout = kMixedLayouts;
    }
  }
  const int log_extent = log2_extent(extent);
  if (reference.scalar_type() == at::kInt) {
    dispatch_shape(
        arguments<int32_t>(sums, table, params, out, log_ring, log_extent),
        sums,
        layout,
        batches,
        stream);
  } else {
    TORCH_CHECK(reference.scalar_type() == at::kLong,
                "montgomery_weighted_sums requires int32 or int64 residues");
    dispatch_shape(
        arguments<int64_t>(sums, table, params, out, log_ring, log_extent),
        sums,
        layout,
        batches,
        stream);
  }
  check();
}

}  // namespace fhelium::rns::weighted_sums

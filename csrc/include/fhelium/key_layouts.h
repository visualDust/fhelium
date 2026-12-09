#pragma once

// Hybrid key-switch layouts and the P-dependent noise of a key switch.
//
// Prime ids index the configured moduli: Q primes, then P primes. A layout
// holds the active Q rows, the auxiliary rows P and the Q rows of each digit.
// FHElium parameter planning and compiler key-layout selection share these
// functions; they depend only on the C++ standard library (C++17).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace fhelium::key_layouts {

// Little-endian base-2^32 digits of a nonnegative integer without leading
// zero digits; zero is {0}.
using Limbs = std::vector<uint64_t>;

inline void trim(Limbs& value) {
  while (value.size() > 1 && value.back() == 0) value.pop_back();
}

inline Limbs multiply(const Limbs& a, const Limbs& b) {
  Limbs result(a.size() + b.size(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t carry = 0;
    for (size_t j = 0; j < b.size(); ++j) {
      const uint64_t product = a[i] * b[j] + result[i + j] + carry;
      result[i + j] = product & 0xffffffffu;
      carry = product >> 32;
    }
    for (size_t k = i + b.size(); carry != 0; ++k) {
      const uint64_t sum = result[k] + carry;
      result[k] = sum & 0xffffffffu;
      carry = sum >> 32;
    }
  }
  trim(result);
  return result;
}

inline Limbs number(uint64_t value) {
  Limbs result{value & 0xffffffffu, value >> 32};
  trim(result);
  return result;
}

inline Limbs add(const Limbs& a, const Limbs& b) {
  Limbs result(std::max(a.size(), b.size()) + 1, 0);
  uint64_t carry = 0;
  for (size_t i = 0; i + 1 < result.size(); ++i) {
    const uint64_t sum =
        (i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0) + carry;
    result[i] = sum & 0xffffffffu;
    carry = sum >> 32;
  }
  result.back() = carry;
  trim(result);
  return result;
}

// a - b for a >= b.
inline Limbs subtract(const Limbs& a, const Limbs& b) {
  Limbs result(a.size(), 0);
  int64_t borrow = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    int64_t difference = static_cast<int64_t>(a[i]) - borrow -
                         static_cast<int64_t>(i < b.size() ? b[i] : 0);
    borrow = difference < 0;
    result[i] = static_cast<uint64_t>(difference + (borrow << 32));
  }
  trim(result);
  return result;
}

inline bool less(const Limbs& a, const Limbs& b) {
  if (a.size() != b.size()) return a.size() < b.size();
  return std::lexicographical_compare(
      a.rbegin(), a.rend(), b.rbegin(), b.rend());
}

inline int64_t bits(const Limbs& value) {
  int64_t count = static_cast<int64_t>(value.size() - 1) * 32;
  for (uint64_t top = value.back(); top != 0; top >>= 1) ++count;
  return count;
}

inline Limbs shift_left(const Limbs& value, int64_t shift) {
  Limbs result(value.size() + shift / 32 + 1, 0);
  const int64_t whole = shift / 32, part = shift % 32;
  for (size_t i = 0; i < value.size(); ++i) {
    const uint64_t moved = value[i] << part;
    result[i + whole] |= moved & 0xffffffffu;
    result[i + whole + 1] |= moved >> 32;
  }
  trim(result);
  return result;
}

// a / b rounded to the nearest binary64 value, ties to even, for b > 0.
inline double ratio(Limbs a, Limbs b) {
  if (a.size() == 1 && a[0] == 0) return 0.0;
  // The quotient of a 2^shift by b has 54 or 55 bits.
  const int64_t shift = 54 - (bits(a) - bits(b));
  if (shift >= 0)
    a = shift_left(a, shift);
  else
    b = shift_left(b, -shift);
  Limbs remainder{0};
  uint64_t quotient = 0;
  for (int64_t bit = bits(a) - 1; bit >= 0; --bit) {
    remainder = shift_left(remainder, 1);
    remainder[0] |= (a[bit / 32] >> (bit % 32)) & 1;
    quotient <<= 1;
    if (!less(remainder, b)) {
      remainder = subtract(remainder, b);
      quotient |= 1;
    }
  }
  const bool sticky = !(remainder.size() == 1 && remainder[0] == 0);
  int extra = 0;
  while ((quotient >> (53 + extra)) != 0) ++extra;
  uint64_t mantissa = quotient >> extra;
  const uint64_t rest = quotient & ((uint64_t{1} << extra) - 1);
  const uint64_t half = extra ? uint64_t{1} << (extra - 1) : 0;
  if (extra && (rest > half || (rest == half && (sticky || (mantissa & 1)))))
    ++mantissa;
  return std::ldexp(static_cast<double>(mantissa),
                    static_cast<int>(extra - shift));
}

// Product of `moduli[id]` over `ids`.
inline Limbs product(const std::vector<int64_t>& moduli,
                     const std::vector<int64_t>& ids) {
  Limbs result{1};
  for (const int64_t id : ids)
    result = multiply(result, number(static_cast<uint64_t>(moduli[id])));
  return result;
}

inline std::vector<int64_t> span(const std::vector<int64_t>& ids,
                                 size_t start,
                                 size_t stop) {
  return {ids.begin() + start, ids.begin() + stop};
}

// Sizes of the hybrid key-switching digits of the Q rows `q_ids` for the
// auxiliary rows `p_ids`: consecutive runs of `q_ids`, each the longest run
// whose product is below P. A modulus at or above P forms a digit by itself.
inline std::vector<int64_t> digit_sizes(const std::vector<int64_t>& moduli,
                                        const std::vector<int64_t>& q_ids,
                                        const std::vector<int64_t>& p_ids) {
  const Limbs p = product(moduli, p_ids);
  std::vector<int64_t> sizes;
  size_t start = 0;
  while (start < q_ids.size()) {
    size_t stop = start + 1;
    while (stop < q_ids.size() &&
           less(product(moduli, span(q_ids, start, stop + 1)), p))
      ++stop;
    sizes.push_back(static_cast<int64_t>(stop - start));
    start = stop;
  }
  return sizes;
}

struct Layout {
  std::vector<int64_t> q_prime_ids;
  std::vector<int64_t> p_prime_ids;
  std::vector<std::vector<int64_t>> digit_prime_ids;
};

namespace detail {

// Number of greedy runs of `ids` whose products are below `limit`, or zero
// when one modulus reaches the limit.
inline size_t greedy_digit_count(const std::vector<int64_t>& moduli,
                                 const std::vector<int64_t>& ids,
                                 const Limbs& limit) {
  size_t count = 0, start = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (!less(product(moduli, {ids[i]}), limit)) return 0;
    if (i > start && !less(product(moduli, span(ids, start, i + 1)), limit)) {
      ++count;
      start = i;
    }
  }
  return ids.empty() ? 0 : count + 1;
}

// Splits `ids` into `count` runs that minimize the largest run product.
inline std::vector<std::vector<int64_t>> minimax_digits(
    const std::vector<int64_t>& moduli,
    const std::vector<int64_t>& ids,
    size_t count) {
  const size_t n = ids.size();
  struct Entry {
    bool set = false;
    Limbs largest;
    size_t start = 0;
  };
  // best[k][stop]: the smallest largest product of k runs covering ids[:stop]
  // and the start of the last run; ties keep the smaller start.
  std::vector<std::vector<Entry>> best(count + 1, std::vector<Entry>(n + 1));
  best[0][0] = {true, {1}, 0};
  for (size_t k = 1; k <= count; ++k) {
    for (size_t stop = k; stop <= n - count + k; ++stop) {
      Entry& entry = best[k][stop];
      for (size_t start = k - 1; start < stop; ++start) {
        const Entry& previous = best[k - 1][start];
        if (!previous.set) continue;
        Limbs run = product(moduli, span(ids, start, stop));
        Limbs largest = less(previous.largest, run) ? run : previous.largest;
        if (!entry.set || less(largest, entry.largest))
          entry = {true, std::move(largest), start};
      }
    }
  }
  std::vector<std::vector<int64_t>> digits(count);
  size_t stop = n;
  for (size_t k = count; k > 0; --k) {
    const size_t start = best[k][stop].start;
    digits[k - 1] = span(ids, start, stop);
    stop = start;
  }
  return digits;
}

}  // namespace detail

// The default layout for the active Q rows `q_ids` of configured `moduli`.
//
// The auxiliary primes P are the largest configured primes outside `q_ids`
// and `excluded`, ties to the lower id. With q active rows, p auxiliary
// primes and k digits, one key switch lifts and multiplies k(q + p) rows and
// divides q + p rows by P; the layout minimizes the row work (k + 1)(q + p),
// then the key rows k(q + p), then p, where k is the number of greedy runs
// below P. The digits are k consecutive runs of the active rows that
// minimize the largest run product. None when no P bounds a digit.
inline std::optional<Layout> plan(const std::vector<int64_t>& moduli,
                                  const std::vector<int64_t>& q_ids,
                                  const std::vector<int64_t>& excluded) {
  std::vector<int64_t> eligible;
  for (int64_t id = 0; id < static_cast<int64_t>(moduli.size()); ++id)
    if (std::find(q_ids.begin(), q_ids.end(), id) == q_ids.end() &&
        std::find(excluded.begin(), excluded.end(), id) == excluded.end())
      eligible.push_back(id);
  std::stable_sort(eligible.begin(), eligible.end(), [&](int64_t a, int64_t b) {
    return moduli[a] > moduli[b];
  });
  const auto q = static_cast<int64_t>(q_ids.size());
  bool found = false;
  std::tuple<int64_t, int64_t, int64_t> best_cost;
  size_t best_count = 0, best_width = 0;
  for (size_t width = 1; width <= eligible.size(); ++width) {
    const Limbs limit = product(moduli, span(eligible, 0, width));
    const auto k =
        static_cast<int64_t>(detail::greedy_digit_count(moduli, q_ids, limit));
    if (k == 0) continue;
    const auto w = static_cast<int64_t>(width);
    const std::tuple<int64_t, int64_t, int64_t> cost{
        (k + 1) * (q + w), k * (q + w), w};
    if (!found || cost < best_cost) {
      found = true;
      best_cost = cost;
      best_count = static_cast<size_t>(k);
      best_width = width;
    }
  }
  if (!found) return std::nullopt;
  Layout layout;
  layout.q_prime_ids = q_ids;
  layout.p_prime_ids = span(eligible, 0, best_width);
  std::sort(layout.p_prime_ids.begin(), layout.p_prime_ids.end());
  layout.digit_prime_ids = detail::minimax_digits(moduli, q_ids, best_count);
  return layout;
}

// A candidate layout of a key use: `prime_ids` holds the stored Q rows (the
// digit rows in order) followed by P.
struct Candidate {
  std::string name;
  std::vector<int64_t> prime_ids;
  std::vector<std::vector<int64_t>> digit_prime_ids;
};

// Candidate layouts of a key use on the basis whose active Q rows are
// `q_ids` and whose next basis has the rows `following`: the supplied
// layout (`prime_ids`, `digits`) as "default", then, without repeating a
// layout, the default layout of `plan` and layouts whose P are the largest
// p - 1, p + 1 and `p_count` primes outside both bases (p the size of the
// planned P), with greedy digits (`digit_sizes`).
inline std::vector<Candidate> candidates(
    const std::vector<int64_t>& moduli,
    int64_t p_count,
    const std::vector<int64_t>& q_ids,
    const std::vector<int64_t>& following,
    const std::vector<int64_t>& prime_ids,
    const std::vector<std::vector<int64_t>>& digits) {
  std::vector<Candidate> result{{"default", prime_ids, digits}};
  std::vector<int64_t> excluded = q_ids;
  excluded.insert(excluded.end(), following.begin(), following.end());
  std::optional<Layout> compact = plan(moduli, q_ids, following);
  if (!compact) return result;
  const auto planned = static_cast<int64_t>(compact->p_prime_ids.size());
  std::vector<int64_t> counts{
      std::max<int64_t>(1, planned - 1), planned + 1, p_count};
  std::sort(counts.begin(), counts.end());
  counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
  std::vector<int64_t> pool;
  for (int64_t id = 0; id < static_cast<int64_t>(moduli.size()); ++id)
    if (std::find(excluded.begin(), excluded.end(), id) == excluded.end())
      pool.push_back(id);
  std::stable_sort(pool.begin(), pool.end(), [&](int64_t a, int64_t b) {
    return moduli[a] > moduli[b];
  });
  std::vector<
      std::pair<std::vector<int64_t>, std::vector<std::vector<int64_t>>>>
      alternatives{{compact->p_prime_ids, compact->digit_prime_ids}};
  for (const int64_t count : counts) {
    if (count > static_cast<int64_t>(pool.size())) continue;
    std::vector<int64_t> p = span(pool, 0, count);
    std::sort(p.begin(), p.end());
    std::vector<std::vector<int64_t>> split;
    size_t start = 0;
    for (const int64_t size : digit_sizes(moduli, q_ids, p)) {
      split.push_back(span(q_ids, start, start + size));
      start += size;
    }
    alternatives.emplace_back(std::move(p), std::move(split));
  }
  for (auto& [p, split] : alternatives) {
    std::vector<int64_t> rows = q_ids;
    rows.insert(rows.end(), p.begin(), p.end());
    const bool seen = std::any_of(
        result.begin(), result.end(), [&](const Candidate& candidate) {
          return candidate.prime_ids == rows &&
                 candidate.digit_prime_ids == split;
        });
    if (seen) continue;
    result.push_back(
        {"layout" + std::to_string(result.size()), std::move(rows), split});
  }
  return result;
}

enum class Conversion { exact, crt, normalized_crt };

// The P-dependent coefficient bound T of one switched component as the
// fraction numerator / denominator. Its canonical-embedding bound at actual
// scale s is N T / s; the nearest-rounding bound of a rescale is
// N (1 + N) / (2 s).
struct Noise {
  Limbs numerator;
  Limbs denominator;
  int64_t ring_dimension = 0;

  // N T / scale.
  double error(double scale) const {
    return ratio(multiply(numerator,
                          number(static_cast<uint64_t>(ring_dimension))),
                 denominator) /
           scale;
  }
};

// Coefficient support E = ceil(sigma sqrt(256 log 2)) + 1 of the
// discrete-Gaussian error sampler of standard deviation `sigma`.
inline int64_t support(double sigma) {
  return static_cast<int64_t>(
             std::ceil(sigma * std::sqrt(256 * std::log(2.0)))) +
         1;
}

// The P-dependent noise of an Engine-generated hybrid key switch whose
// digits are `digits` (restricted to the active rows `q_ids`) and whose
// auxiliary rows are `p_ids`.
//
// For digit products D_j, coefficient convolution contributes N E sum(D_j)/P
// for the error support E (`support`). A normalized CRT digit with w_j rows
// uses w_j D_j / 2 instead of D_j, and its P quotient adds p (1 + N) / 2 for
// p auxiliary rows; uncentered CRT uses w_j D_j and p (1 + N). The
// destination secret has ternary coefficients.
inline Noise noise(const std::vector<int64_t>& moduli,
                   int64_t ring_dimension,
                   int64_t error_support,
                   const std::vector<std::vector<int64_t>>& digits,
                   const std::vector<int64_t>& p_ids,
                   Conversion conversion,
                   const std::vector<int64_t>& q_ids) {
  const bool crt = conversion != Conversion::exact;
  const uint64_t divisor = conversion == Conversion::normalized_crt ? 2 : 1;
  const Limbs p = product(moduli, p_ids);
  Limbs sum{0};
  for (const auto& digit : digits) {
    std::vector<int64_t> rows;
    for (const int64_t id : digit)
      if (std::find(q_ids.begin(), q_ids.end(), id) != q_ids.end())
        rows.push_back(id);
    if (rows.empty()) continue;
    Limbs term = product(moduli, rows);
    if (crt) term = multiply(term, number(rows.size()));
    sum = add(sum, term);
  }
  const auto n = static_cast<uint64_t>(ring_dimension);
  Limbs numerator =
      multiply(sum, number(n * static_cast<uint64_t>(error_support)));
  if (crt)
    numerator = add(numerator, multiply(p, number(p_ids.size() * (1 + n))));
  return {numerator, multiply(p, number(divisor)), ring_dimension};
}

// Whether candidate noise exceeds the reference noise by at most one
// nearest-rescale rounding term at a shared use point: 2 T_c / (1 + N) <=
// 2 T_r / (1 + N) + 1.
inline bool admissible(const Noise& candidate, const Noise& reference) {
  const uint64_t n = static_cast<uint64_t>(candidate.ring_dimension);
  // 2 a_c b_r <= 2 a_r b_c + (1 + N) b_c b_r
  const Limbs left =
      multiply(multiply(candidate.numerator, reference.denominator), number(2));
  const Limbs right = add(
      multiply(multiply(reference.numerator, candidate.denominator), number(2)),
      multiply(multiply(candidate.denominator, reference.denominator),
               number(1 + n)));
  return !less(right, left);
}

}  // namespace fhelium::key_layouts

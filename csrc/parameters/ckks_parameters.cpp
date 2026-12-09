#include <fhelium/ckks_parameters.h>
#include <fhelium/key_layouts.h>

#include <c10/util/Exception.h>

#include "../tables/host_modular.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace fhelium::ckks {
namespace {

// Deterministic Miller-Rabin test for 64-bit integers.
bool is_prime(uint64_t n) {
  if (n < 2) return false;
  for (const uint64_t p : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) {
    if (n == p) return true;
    if (n % p == 0) return false;
  }
  uint64_t odd = n - 1;
  int twos = 0;
  while (odd % 2 == 0) {
    odd /= 2;
    ++twos;
  }
  const auto mul = [n](uint64_t a, uint64_t b) {
    return detail_host::mul_mod(a, b, n);
  };
  for (const uint64_t base : {2ull,
                              325ull,
                              9375ull,
                              28178ull,
                              450775ull,
                              9780504ull,
                              1795265022ull}) {
    if (base % n == 0) continue;
    uint64_t x = 1, b = base % n;
    for (uint64_t e = odd; e != 0; e >>= 1) {
      if (e & 1) x = mul(x, b);
      b = mul(b, b);
    }
    if (x == 1 || x == n - 1) continue;
    bool composite = true;
    for (int i = 1; i < twos && composite; ++i) {
      x = mul(x, x);
      composite = x != n - 1;
    }
    if (composite) return false;
  }
  return true;
}

// The nearest NTT prime from `start` in the residue class 1 mod `order`.
int64_t next_prime(int64_t start, int64_t order, bool upward) {
  const int64_t remainder = ((start - 1) % order + order) % order;
  int64_t candidate =
      upward && remainder ? start + order - remainder : start - remainder;
  for (; candidate > 2; candidate += upward ? order : -order) {
    if (is_prime(static_cast<uint64_t>(candidate))) return candidate;
  }
  TORCH_CHECK_VALUE(false, "no NTT prime remains below ", start);
  return 0;
}

// Little-endian base-2^32 digits of the product of `moduli`.
std::vector<uint64_t> product_limbs(c10::ArrayRef<int64_t> moduli) {
  std::vector<uint64_t> limbs{1};
  for (const int64_t value : moduli) {
    TORCH_CHECK_VALUE(value >= 2, "every entry in moduli must be at least 2");
    const auto factor = static_cast<uint64_t>(value);
    const uint64_t lo = factor & 0xffffffffu;
    const uint64_t hi = factor >> 32;
    std::vector<uint64_t> next(limbs.size() + 2, 0);
    for (size_t i = 0; i < limbs.size(); ++i) {
      uint64_t carry = 0;
      for (size_t j = 0; j < 2; ++j) {
        const uint64_t digit = j == 0 ? lo : hi;
        uint64_t& slot = next[i + j];
        const uint64_t product = limbs[i] * digit + slot + carry;
        slot = product & 0xffffffffu;
        carry = product >> 32;
      }
      size_t k = i + 2;
      while (carry != 0) {
        const uint64_t sum = next[k] + carry;
        next[k] = sum & 0xffffffffu;
        carry = sum >> 32;
        ++k;
      }
    }
    while (next.size() > 1 && next.back() == 0) {
      next.pop_back();
    }
    limbs = std::move(next);
  }
  return limbs;
}

#include "ckks_preset_data.inc"

struct SecurityRow {
  bool ternary;
  int64_t target_bits;
  int64_t ring_dimension;
  int64_t maximum_bits;
};

constexpr SecurityRow kSecurityRows[] = {
    {true, 128, 1024, 26},      {true, 128, 2048, 53},
    {true, 128, 4096, 106},     {true, 128, 8192, 214},
    {true, 128, 16384, 430},    {true, 128, 32768, 868},
    {true, 128, 65536, 1747},   {true, 128, 131072, 3523},
    {true, 192, 2048, 36},      {true, 192, 4096, 73},
    {true, 192, 8192, 147},     {true, 192, 16384, 297},
    {true, 192, 32768, 597},    {true, 192, 65536, 1199},
    {true, 192, 131072, 2411},  {true, 256, 2048, 27},
    {true, 256, 4096, 56},      {true, 256, 8192, 114},
    {true, 256, 16384, 230},    {true, 256, 32768, 462},
    {true, 256, 65536, 929},    {true, 256, 131072, 1866},
    {false, 128, 1024, 28},     {false, 128, 2048, 55},
    {false, 128, 4096, 108},    {false, 128, 8192, 216},
    {false, 128, 16384, 432},   {false, 128, 32768, 870},
    {false, 128, 65536, 1749},  {false, 128, 131072, 3525},
    {false, 192, 2048, 38},     {false, 192, 4096, 75},
    {false, 192, 8192, 149},    {false, 192, 16384, 299},
    {false, 192, 32768, 599},   {false, 192, 65536, 1201},
    {false, 192, 131072, 2413}, {false, 256, 2048, 30},
    {false, 256, 4096, 58},     {false, 256, 8192, 116},
    {false, 256, 16384, 232},   {false, 256, 32768, 464},
    {false, 256, 65536, 931},   {false, 256, 131072, 1868},
};

constexpr double kTableErrorStddev = 3.19;

}  // namespace

std::vector<int64_t> ntt_primes(double bits,
                                int64_t ring_dimension,
                                int64_t count,
                                std::string_view direction,
                                c10::ArrayRef<int64_t> exclude) {
  TORCH_CHECK_VALUE(
      bits >= 2.0 && bits <= 62.0, "bits must lie in [2, 62], got ", bits);
  const int64_t order = 2 * ring_dimension;
  const std::set<int64_t> excluded(exclude.begin(), exclude.end());
  std::vector<int64_t> result;
  const auto take = [&](int64_t candidate) {
    if (static_cast<int64_t>(result.size()) < count &&
        !excluded.count(candidate) &&
        std::find(result.begin(), result.end(), candidate) == result.end() &&
        is_prime(static_cast<uint64_t>(candidate))) {
      result.push_back(candidate);
    }
  };
  const auto target = static_cast<int64_t>(std::floor(std::exp2(bits)));
  if (direction == "down") {
    for (int64_t c = (target - 1) / order * order + 1;
         static_cast<int64_t>(result.size()) < count;
         c -= order) {
      TORCH_CHECK_VALUE(c > order, "too few NTT primes below 2^", bits);
      take(c);
    }
  } else if (direction == "up") {
    for (int64_t c = target / order * order + 1;
         static_cast<int64_t>(result.size()) < count;
         c += order) {
      if (c > target) take(c);
    }
  } else if (direction == "nearest") {
    int64_t up = target / order * order + 1;
    int64_t down = up - order;
    while (static_cast<int64_t>(result.size()) < count) {
      TORCH_CHECK_VALUE(down > order || up < (int64_t{1} << 62),
                        "too few NTT primes near 2^",
                        bits);
      if (down > order) take(down);
      take(up);
      up += order;
      down -= order;
    }
  } else if (direction == "balanced") {
    TORCH_CHECK_VALUE(bits == std::floor(bits),
                      "balanced NTT primes require integer bits");
    // Start opposite the nearer prime, then alternate; each search bound
    // keeps the running product of 2^bits / q near one.
    const double scale = static_cast<double>(target);
    int64_t up_start = target + 1, down_start = target - 1;
    const int64_t nearest_up = next_prime(up_start, order, true);
    const int64_t nearest_down = next_prime(down_start, order, false);
    bool upward = !(nearest_up - target < target - nearest_down);
    double cumulative = 1.0;
    // The sequence squares its running product, so it must round exactly as
    // libm pow does; a volatile exponent keeps the compiler from replacing
    // pow(x, 2) by x * x.
    volatile double two = 2.0;
    while (static_cast<int64_t>(result.size()) < count) {
      int64_t prime = next_prime(upward ? up_start : down_start, order, upward);
      const double deviation = scale / static_cast<double>(prime);
      cumulative = std::pow(cumulative, two) * std::pow(deviation, two);
      const double searched = std::floor(cumulative * scale / 2.0) * 2.0;
      if (upward) {
        up_start = prime + 2;
        down_start = std::min(down_start, static_cast<int64_t>(searched - 1.0));
      } else {
        down_start = prime - 2;
        up_start = std::max(up_start, static_cast<int64_t>(searched + 1.0));
      }
      upward = !upward;
      if (!excluded.count(prime)) result.push_back(prime);
    }
  } else {
    TORCH_CHECK_VALUE(false,
                      "direction must be 'down', 'up', 'nearest' or "
                      "'balanced', got ",
                      std::string(direction));
  }
  return result;
}

std::vector<std::string> preset_names() {
  std::vector<std::string> names;
  for (const auto& preset : kPresets) {
    names.emplace_back(preset.name);
  }
  return names;
}

CkksParameters preset_parameters(std::string_view name) {
  const PresetData* preset = nullptr;
  for (const auto& candidate : kPresets) {
    if (name == candidate.name) {
      preset = &candidate;
    }
  }
  TORCH_CHECK_VALUE(
      preset != nullptr, "Unknown CKKS preset ", std::string(name));
  CkksParameters parameters;
  parameters.log_n = preset->log_n;
  parameters.primes.assign(
      kPresetPrimes + preset->prime_first,
      kPresetPrimes + preset->prime_first + preset->prime_count);
  int64_t row = preset->row_first;
  for (int64_t i = 0; i < preset->base_count; ++i) {
    const int64_t size = kPresetBasisSizes[preset->base_first + i];
    parameters.bases.emplace_back(kPresetBasisRows + row,
                                  kPresetBasisRows + row + size);
    parameters.scales.push_back(kPresetScales[preset->base_first + i]);
    row += size;
  }
  return parameters;
}

void validate_moduli(int64_t log_n, c10::ArrayRef<int64_t> moduli) {
  TORCH_CHECK_VALUE(log_n >= 1 && log_n <= 30,
                    "logN must be a positive integer of at most 30");
  const std::set<int64_t> distinct(moduli.begin(), moduli.end());
  TORCH_CHECK_VALUE(distinct.size() == moduli.size(),
                    "the prime pool must contain distinct primes");
  const int64_t order = int64_t{2} << log_n;
  for (const int64_t q : moduli) {
    TORCH_CHECK_VALUE(q > 2 && q % 2 != 0,
                      "every pool prime must be an odd integer above two");
  }
  for (const int64_t q : moduli) {
    TORCH_CHECK_VALUE(
        (q - 1) % order == 0,
        "every pool prime must support the configured negacyclic NTT");
  }
}

int64_t modulus_bits(c10::ArrayRef<int64_t> moduli) {
  TORCH_CHECK_VALUE(!moduli.empty(),
                    "moduli must contain at least one modulus");
  auto limbs = product_limbs(moduli);
  // Subtract one, then take the bit length.
  for (auto& limb : limbs) {
    if (limb != 0) {
      --limb;
      break;
    }
    limb = 0xffffffffu;
  }
  while (limbs.size() > 1 && limbs.back() == 0) {
    limbs.pop_back();
  }
  int64_t bits = static_cast<int64_t>(limbs.size() - 1) * 32;
  for (uint64_t top = limbs.back(); top != 0; top >>= 1) {
    ++bits;
  }
  return bits;
}

std::vector<int64_t> key_digit_sizes(c10::ArrayRef<int64_t> q_moduli,
                                     c10::ArrayRef<int64_t> p_moduli) {
  TORCH_CHECK_VALUE(!p_moduli.empty(),
                    "p_moduli must contain at least one modulus");
  std::vector<int64_t> moduli = q_moduli.vec();
  moduli.insert(moduli.end(), p_moduli.begin(), p_moduli.end());
  std::vector<int64_t> q_ids(q_moduli.size()), p_ids(p_moduli.size());
  std::iota(q_ids.begin(), q_ids.end(), 0);
  std::iota(p_ids.begin(), p_ids.end(), static_cast<int64_t>(q_ids.size()));
  return key_layouts::digit_sizes(moduli, q_ids, p_ids);
}

KeyLayout plan_key_layout(c10::ArrayRef<int64_t> moduli,
                          c10::ArrayRef<int64_t> source_prime_ids,
                          c10::ArrayRef<int64_t> excluded_prime_ids) {
  auto planned = key_layouts::plan(
      moduli.vec(), source_prime_ids.vec(), excluded_prime_ids.vec());
  TORCH_CHECK_VALUE(planned.has_value(),
                    "the pool primes outside the source basis cannot bound "
                    "a key digit");
  return {std::move(planned->q_prime_ids),
          std::move(planned->p_prime_ids),
          std::move(planned->digit_prime_ids)};
}

std::vector<int64_t> plan_key_digits(
    c10::ArrayRef<int64_t> moduli,
    c10::ArrayRef<int64_t> source_prime_ids,
    c10::ArrayRef<int64_t> auxiliary_prime_ids) {
  const std::vector<int64_t> all = moduli.vec();
  const std::vector<int64_t> source = source_prime_ids.vec();
  const auto count = key_layouts::detail::greedy_digit_count(
      all, source, key_layouts::product(all, auxiliary_prime_ids.vec()));
  TORCH_CHECK_VALUE(count != 0,
                    "the auxiliary primes cannot bound a key digit");
  std::vector<int64_t> sizes;
  for (const auto& digit :
       key_layouts::detail::minimax_digits(all, source, count)) {
    sizes.push_back(static_cast<int64_t>(digit.size()));
  }
  return sizes;
}

std::optional<int64_t> maximum_modulus_bits(
    int64_t ring_dimension,
    int64_t target_bits,
    std::string_view secret_distribution,
    double error_stddev) {
  if (error_stddev != kTableErrorStddev) {
    return std::nullopt;
  }
  const bool ternary = secret_distribution == "ternary";
  if (!ternary && secret_distribution != "gaussian") {
    return std::nullopt;
  }
  for (const auto& row : kSecurityRows) {
    if (row.ternary == ternary && row.target_bits == target_bits &&
        row.ring_dimension == ring_dimension) {
      return row.maximum_bits;
    }
  }
  return std::nullopt;
}

}  // namespace fhelium::ckks

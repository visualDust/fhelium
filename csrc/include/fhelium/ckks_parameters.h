#pragma once

//! CKKS parameter presets, NTT prime search, and the security budget table.
//!
//! A parameter set defines CKKS over $\mathbb{Z}[X]/(X^N + 1)$ with
//! $N = 2^{\mathtt{log\_n}}$, an ordered prime pool whose prime id is the
//! position in the pool, and a modulus chain: an ordered sequence of bases,
//! each an increasing list of prime ids, with a default scale per basis. A
//! rescale from basis $B$ to $B'$ divides by the dropped primes
//! $B \setminus B'$ and restores the primes $B' \setminus B$. Every prime is
//! odd and satisfies $q \equiv 1 \pmod{2N}$.

#include <c10/util/ArrayRef.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fhelium/export.h>

namespace fhelium::ckks {

/// A resolved CKKS parameter set.
struct CkksParameters {
  /// $\log_2 N$.
  int64_t log_n = 0;
  /// Ordered prime pool.
  std::vector<int64_t> primes;
  /// Increasing prime ids of each chain basis.
  std::vector<std::vector<int64_t>> bases;
  /// Default scale of each chain basis.
  std::vector<double> scales;
};

/// Returns `count` NTT primes $q \equiv 1 \pmod{2N}$ for ring dimension
/// `ring_dimension`, skipping `exclude`.
///
/// With $t = 2^{\mathtt{bits}}$, `direction` selects the search order:
/// `"down"` returns the largest primes below $t$ in decreasing order, `"up"`
/// the smallest primes above $t$ in increasing order, and `"nearest"` the
/// primes in increasing distance from $t$, testing the candidate below
/// before the one above at each distance. `"balanced"` requires an integer
/// `bits` and alternates between primes above and below $t$, starting
/// opposite the nearer one, so that the running product of $t/q$ stays near
/// one. `bits` may be fractional for the other directions.
FHELIUM_API std::vector<int64_t> ntt_primes(double bits,
                                            int64_t ring_dimension,
                                            int64_t count,
                                            std::string_view direction,
                                            c10::ArrayRef<int64_t> exclude);

/// Returns the names of the built-in presets.
FHELIUM_API std::vector<std::string> preset_names();

/// Resolves the built-in preset `name` to its prime pool and chain.
///
/// Every preset uses NTT primes below $2^{30}$: main primes near $2^{30}$
/// and terminal primes near $2^{25}$. Adjacent bases differ by a rescale
/// ratio $D/R$ near the scale, and the last basis holds about $s + 10$ bits
/// for scale $2^s$. The pool lists the chain primes followed by the primes
/// reserved for key-switch auxiliary moduli.
FHELIUM_API CkksParameters preset_parameters(std::string_view name);

/// Checks that `moduli` are distinct odd integers above two with
/// $q \equiv 1 \pmod{2N}$.
FHELIUM_API void validate_moduli(int64_t log_n, c10::ArrayRef<int64_t> moduli);

/// Returns $\lceil \log_2 \prod q \rceil$ for the product of `moduli`.
FHELIUM_API int64_t modulus_bits(c10::ArrayRef<int64_t> moduli);

/// Returns the sizes of the hybrid key-switching digits of `q_moduli`.
///
/// Digits are consecutive groups of `q_moduli`, taken in order, each the
/// longest group whose product is below $P = \prod$ `p_moduli`. A modulus at
/// or above $P$ forms a digit by itself.
FHELIUM_API std::vector<int64_t> key_digit_sizes(
    c10::ArrayRef<int64_t> q_moduli, c10::ArrayRef<int64_t> p_moduli);

/// Prime rows of a hybrid key-switch layout: the source basis rows, the
/// auxiliary rows, and the source rows of each digit.
struct KeyLayout {
  std::vector<int64_t> source_prime_ids;
  std::vector<int64_t> auxiliary_prime_ids;
  std::vector<std::vector<int64_t>> digit_prime_ids;
};

/// Hybrid key-switch layout of the source basis `source_prime_ids` over the
/// prime pool `moduli` (indexed by prime id).
///
/// The auxiliary primes P are the largest pool primes outside the source
/// basis and `excluded_prime_ids`, ties to the lower id. With q source rows,
/// p auxiliary primes, and k digits, one key switch lifts and multiplies
/// k(q + p) rows and divides q + p rows by P; the layout minimizes the row
/// work (k + 1)(q + p), then the key rows k(q + p), then p, where k is the
/// number of greedy runs below P. The digits are k consecutive runs of the
/// source rows that minimize the largest run product. A key whose P avoids
/// the basis that a rescale reaches supports a key switch fused with that
/// rescale.
FHELIUM_API KeyLayout
plan_key_layout(c10::ArrayRef<int64_t> moduli,
                c10::ArrayRef<int64_t> source_prime_ids,
                c10::ArrayRef<int64_t> excluded_prime_ids);

/// Digit sizes of the source basis `source_prime_ids` for the auxiliary
/// primes `auxiliary_prime_ids`: the greedy number k of runs below
/// $P=\prod$ auxiliary primes, split into k consecutive runs that minimize the
/// largest run product, as in `plan_key_layout`.
FHELIUM_API std::vector<int64_t> plan_key_digits(
    c10::ArrayRef<int64_t> moduli,
    c10::ArrayRef<int64_t> source_prime_ids,
    c10::ArrayRef<int64_t> auxiliary_prime_ids);

/// Returns the maximum bit width of the complete modulus in the built-in
/// security table, or no value when no row matches.
///
/// The table reproduces the limits of *Security Guidelines for Implementing
/// Homomorphic Encryption* (IACR Communications in Cryptology 2025),
/// computed with lattice-estimator under the classical RC.MATZOV cost model.
/// Rows exist for `secret_distribution` `"ternary"` and `"gaussian"`,
/// `target_bits` 128, 192, and 256, $N = 2^{10}, \dots, 2^{17}$ (from
/// $2^{11}$ above 128 bits), and `error_stddev` exactly 3.19.
FHELIUM_API std::optional<int64_t> maximum_modulus_bits(
    int64_t ring_dimension,
    int64_t target_bits,
    std::string_view secret_distribution,
    double error_stddev);

}  // namespace fhelium::ckks

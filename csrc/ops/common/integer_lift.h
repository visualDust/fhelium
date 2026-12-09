#pragma once

#include <c10/macros/Macros.h>

#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace fhelium {

// Residue of a signed integer modulo q = twice_modulus / 2 in the lazy range
// [0, 2q): x + q for -q <= x < q, otherwise x mod q in [0, q).
template <typename residue_t, typename integer_t>
C10_HOST_DEVICE C10_ALWAYS_INLINE residue_t
lift_integer_residue(const integer_t value, const residue_t twice_modulus) {
  using wide_t = std::conditional_t<(sizeof(integer_t) > sizeof(residue_t)),
                                    integer_t,
                                    residue_t>;
  const wide_t q = static_cast<wide_t>(twice_modulus >> 1);
  const wide_t x = static_cast<wide_t>(value);
  if (x >= -q && x < q) {
    return static_cast<residue_t>(x + q);
  }
  const wide_t remainder = x % q;
  return static_cast<residue_t>(remainder < 0 ? remainder + q : remainder);
}

// a * b mod q for a, b < q < 2^63; residues below 2^31 multiply in 64 bits.
// Wider residues reduce the 128-bit product h * 2^64 + l, where h < q because
// a * b < q^2.
template <typename residue_t>
C10_HOST_DEVICE C10_ALWAYS_INLINE uint64_t multiply_modulo(const uint64_t a,
                                                           const uint64_t b,
                                                           const uint64_t q) {
  if constexpr (sizeof(residue_t) <= 4) {
    return a * b % q;
  } else {
#if defined(_MSC_VER) && defined(__CUDA_ARCH__)
    // MSVC-hosted device code has no 128-bit integer type. Starting from
    // r = h, each step r <- (2r + bit) mod q appends one bit of l; 2r + 1 <
    // 2q fits in 64 bits.
    const uint64_t low = a * b;
    uint64_t remainder = __umul64hi(a, b);
    for (int bit = 63; bit >= 0; --bit) {
      remainder = (remainder << 1) | ((low >> bit) & 1);
      if (remainder >= q) {
        remainder -= q;
      }
    }
    return remainder;
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t high = 0;
    const uint64_t low = _umul128(a, b, &high);
    uint64_t remainder = 0;
    _udiv128(high, low, q, &remainder);
    return remainder;
#else
    return static_cast<uint64_t>(static_cast<unsigned __int128>(a) * b % q);
#endif
  }
}

// Residue of an integer-valued binary64 x in the lazy range [0, 2q), read from
// its bit pattern x = (-1)^s * mu * 2^e with a 53-bit integer mu. For e <= 10
// (|x| < 2^63), x is the int64 value mu * 2^e or mu / 2^-e and the residue is
// that of the signed-integer overload. Otherwise the residue is
// (-1)^s * (mu mod q) * (2^e mod q) mod q in [0, q), with 2^e mod q computed by
// square-and-multiply.
template <typename residue_t>
C10_HOST_DEVICE C10_ALWAYS_INLINE residue_t
lift_integer_residue(const double value, const residue_t twice_modulus) {
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const int biased = static_cast<int>((bits >> 52) & 0x7ff);
  const bool negative = (bits >> 63) != 0;
  const uint64_t mantissa =
      biased == 0 ? 0
                  : (bits & ((uint64_t{1} << 52) - 1)) | (uint64_t{1} << 52);
  const int exponent = biased - 1075;
  if (exponent <= 10) {
    const uint64_t magnitude = exponent >= 0    ? mantissa << exponent
                               : exponent < -52 ? 0
                                                : mantissa >> -exponent;
    const auto integer = static_cast<int64_t>(magnitude);
    return lift_integer_residue(negative ? -integer : integer, twice_modulus);
  }
  const auto q = static_cast<uint64_t>(twice_modulus >> 1);
  uint64_t power = 1;
  uint64_t base = 2 % q;
  for (int e = exponent; e != 0; e >>= 1) {
    if (e & 1) {
      power = multiply_modulo<residue_t>(power, base, q);
    }
    base = multiply_modulo<residue_t>(base, base, q);
  }
  const uint64_t residue = multiply_modulo<residue_t>(mantissa % q, power, q);
  return static_cast<residue_t>(negative && residue != 0 ? q - residue
                                                         : residue);
}

}  // namespace fhelium

// Python constructors of the fhelium_ckks attributes and types, and a
// single-call accessor of a type's value state.

#include "fhelium-compiler-c/Dialect/CKKS.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <tuple>
#include <vector>

namespace nb = nanobind;
using Integers = std::vector<int64_t>;

NB_MODULE(_fhelium_ckks_types, m) {
  m.def(
      "primes",
      [](MlirContext context, const Integers& moduli, int64_t ringDimension) {
        return fheliumPrimesGet(
            context, moduli.size(), moduli.data(), ringDimension);
      },
      nb::arg("context"),
      nb::arg("moduli"),
      nb::arg("ring_dimension"));
  m.def(
      "chain",
      [](MlirContext context,
         const Integers& basisOffsets,
         const Integers& basisIds,
         const std::vector<double>& scales,
         const std::vector<double>& divisors,
         const std::optional<Integers>& auxiliaryOffsets,
         const Integers& auxiliaryIds) {
        return fheliumChainGet(
            context,
            scales.size(),
            basisOffsets.data(),
            basisIds.size(),
            basisIds.data(),
            scales.data(),
            divisors.data(),
            auxiliaryOffsets ? auxiliaryOffsets->data() : nullptr,
            auxiliaryIds.size(),
            auxiliaryIds.data());
      },
      nb::arg("context"),
      nb::arg("basis_offsets"),
      nb::arg("basis_ids"),
      nb::arg("scales"),
      nb::arg("rescale_divisors"),
      nb::arg("auxiliary_offsets") = nb::none(),
      nb::arg("auxiliary_ids") = Integers{});
  m.def(
      "ciphertext_type",
      [](MlirContext context,
         const Integers& primeIds,
         double scale,
         int32_t domain,
         int32_t residues,
         int64_t components,
         int32_t basis,
         const Integers& batch) {
        return fheliumCiphertextTypeGet(context,
                                        primeIds.size(),
                                        primeIds.data(),
                                        scale,
                                        domain,
                                        residues,
                                        components,
                                        basis,
                                        batch.size(),
                                        batch.data());
      },
      nb::arg("context"),
      nb::arg("prime_ids"),
      nb::arg("scale"),
      nb::arg("domain"),
      nb::arg("residues"),
      nb::arg("components"),
      nb::arg("modulus_basis"),
      nb::arg("batch_shape"));
  m.def(
      "plaintext_type",
      [](MlirContext context,
         const Integers& primeIds,
         double scale,
         int32_t encoding,
         int32_t domain,
         int32_t residues,
         int32_t basis,
         const Integers& batch) {
        return fheliumPlaintextTypeGet(context,
                                       primeIds.size(),
                                       primeIds.data(),
                                       scale,
                                       encoding,
                                       domain,
                                       residues,
                                       basis,
                                       batch.size(),
                                       batch.data());
      },
      nb::arg("context"),
      nb::arg("prime_ids"),
      nb::arg("scale"),
      nb::arg("encoding"),
      nb::arg("domain"),
      nb::arg("residues"),
      nb::arg("modulus_basis"),
      nb::arg("batch_shape"));
  m.def(
      "compressed_plaintext_type",
      [](MlirContext context,
         const Integers& primeIds,
         double scale,
         int32_t domain,
         int32_t residues,
         int32_t layout,
         int64_t uniqueCount,
         int32_t basis,
         const Integers& batch) {
        return fheliumCompressedPlaintextTypeGet(context,
                                                 primeIds.size(),
                                                 primeIds.data(),
                                                 scale,
                                                 domain,
                                                 residues,
                                                 layout,
                                                 uniqueCount,
                                                 basis,
                                                 batch.size(),
                                                 batch.data());
      },
      nb::arg("context"),
      nb::arg("prime_ids"),
      nb::arg("scale"),
      nb::arg("domain"),
      nb::arg("residues"),
      nb::arg("layout"),
      nb::arg("unique_count"),
      nb::arg("modulus_basis"),
      nb::arg("batch_shape"));
  m.def(
      "key_type",
      [](MlirContext context,
         const std::string& role,
         const Integers& primeIds,
         const Integers& digitOffsets,
         const Integers& digitIds) {
        return fheliumKeyTypeGet(context,
                                 mlirStringRefCreate(role.data(), role.size()),
                                 primeIds.size(),
                                 primeIds.data(),
                                 digitOffsets.size(),
                                 digitOffsets.data(),
                                 digitIds.size(),
                                 digitIds.data());
      },
      nb::arg("context"),
      nb::arg("role"),
      nb::arg("prime_ids") = Integers{},
      nb::arg("digit_offsets") = Integers{},
      nb::arg("digit_ids") = Integers{});
  m.def(
      "value_state",
      [](MlirType type) {
        FheliumValueState s = fheliumValueState(type);
        return std::make_tuple(
            s.kind,
            Integers(s.primeIds, s.primeIds + s.primeCount),
            s.scale,
            s.domain,
            s.residues,
            s.encoding,
            s.components,
            s.modulusBasis,
            Integers(s.batchShape, s.batchShape + s.batchRank),
            s.layout,
            s.uniqueCount);
      },
      nb::arg("type"),
      "(kind, prime_ids, scale, domain, residues, encoding, components, "
      "modulus_basis, batch_shape, layout, unique_count); kind 1 is a "
      "ciphertext, 2 a plaintext, 3 a compressed plaintext and 0 any other "
      "type.");
}

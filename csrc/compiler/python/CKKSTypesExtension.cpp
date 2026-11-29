// Python constructors of the fhelium_ckks attributes and types, and a
// single-call accessor of a type's value state.

#include "fhelium-compiler-c/Dialect/CKKS.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <tuple>
#include <vector>

namespace nb = nanobind;
using Integers = std::vector<int64_t>;

NB_MODULE(_fhelium_ckks_types, m) {
  m.def(
      "chain",
      [](MlirContext context,
         const Integers& qModuli,
         const Integers& pModuli,
         const Integers& basisOffsets,
         const Integers& basisIds,
         const std::vector<double>& scales,
         const std::vector<double>& divisors,
         int64_t ringDimension,
         int64_t galoisGenerator) {
        return fheliumChainGet(context,
                               qModuli.size(),
                               qModuli.data(),
                               pModuli.size(),
                               pModuli.data(),
                               scales.size(),
                               basisOffsets.data(),
                               basisIds.size(),
                               basisIds.data(),
                               scales.data(),
                               divisors.data(),
                               ringDimension,
                               galoisGenerator);
      },
      nb::arg("context"),
      nb::arg("q_moduli"),
      nb::arg("p_moduli"),
      nb::arg("basis_offsets"),
      nb::arg("basis_ids"),
      nb::arg("scales"),
      nb::arg("rescale_divisors"),
      nb::arg("ring_dimension"),
      nb::arg("galois_generator"));
  m.def(
      "ciphertext_type",
      [](MlirAttribute chain,
         int64_t depth,
         double scale,
         int32_t domain,
         int32_t residues,
         int64_t components,
         int32_t basis,
         const Integers& batch) {
        return fheliumCiphertextTypeGet(chain,
                                        depth,
                                        scale,
                                        domain,
                                        residues,
                                        components,
                                        basis,
                                        batch.size(),
                                        batch.data());
      },
      nb::arg("chain"),
      nb::arg("depth"),
      nb::arg("scale"),
      nb::arg("domain"),
      nb::arg("residues"),
      nb::arg("components"),
      nb::arg("modulus_basis"),
      nb::arg("batch_shape"));
  m.def(
      "plaintext_type",
      [](MlirAttribute chain,
         int64_t depth,
         double scale,
         int32_t encoding,
         int32_t domain,
         int32_t residues,
         int32_t basis,
         const Integers& batch) {
        return fheliumPlaintextTypeGet(chain,
                                       depth,
                                       scale,
                                       encoding,
                                       domain,
                                       residues,
                                       basis,
                                       batch.size(),
                                       batch.data());
      },
      nb::arg("chain"),
      nb::arg("depth"),
      nb::arg("scale"),
      nb::arg("encoding"),
      nb::arg("domain"),
      nb::arg("residues"),
      nb::arg("modulus_basis"),
      nb::arg("batch_shape"));
  m.def(
      "compressed_plaintext_type",
      [](MlirAttribute chain,
         int64_t depth,
         double scale,
         int32_t domain,
         int32_t residues,
         int32_t layout,
         int64_t uniqueCount,
         int32_t basis,
         const Integers& batch) {
        return fheliumCompressedPlaintextTypeGet(chain,
                                                 depth,
                                                 scale,
                                                 domain,
                                                 residues,
                                                 layout,
                                                 uniqueCount,
                                                 basis,
                                                 batch.size(),
                                                 batch.data());
      },
      nb::arg("chain"),
      nb::arg("depth"),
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
            s.depth,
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
      "(kind, depth, scale, domain, residues, encoding, components, "
      "modulus_basis, batch_shape, layout, unique_count); kind 1 is a "
      "ciphertext, 2 a plaintext, 3 a compressed plaintext and 0 any other "
      "type.");
}

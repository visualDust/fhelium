#include "fhelium-compiler-c/Dialect/CKKS.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/CAPI/Support.h"

using namespace mlir;
using namespace fhelium::ckks;

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(FHEliumCKKS, fhelium_ckks, CKKSDialect)

MlirAttribute fheliumPrimesGet(MlirContext context,
                               intptr_t count,
                               const int64_t* moduli,
                               int64_t ringDimension) {
  MLIRContext* ctx = unwrap(context);
  return wrap(
      PrimesAttr::get(ctx,
                      DenseI64ArrayAttr::get(ctx, {moduli, size_t(count)}),
                      ringDimension));
}

MlirAttribute fheliumChainGet(MlirContext context,
                              intptr_t size,
                              const int64_t* basisOffsets,
                              intptr_t idCount,
                              const int64_t* basisIds,
                              const double* scales,
                              const double* rescaleDivisors,
                              const int64_t* auxiliaryOffsets,
                              intptr_t auxiliaryCount,
                              const int64_t* auxiliaryIds) {
  MLIRContext* ctx = unwrap(context);
  DenseI64ArrayAttr offsets, auxiliary;
  if (auxiliaryOffsets) {
    offsets = DenseI64ArrayAttr::get(ctx, {auxiliaryOffsets, size_t(size + 1)});
    auxiliary =
        DenseI64ArrayAttr::get(ctx, {auxiliaryIds, size_t(auxiliaryCount)});
  }
  return wrap(ChainAttr::get(
      ctx,
      DenseI64ArrayAttr::get(ctx, {basisOffsets, size_t(size + 1)}),
      DenseI64ArrayAttr::get(ctx, {basisIds, size_t(idCount)}),
      DenseF64ArrayAttr::get(ctx, {scales, size_t(size)}),
      DenseF64ArrayAttr::get(ctx, {rescaleDivisors, size_t(size)}),
      offsets,
      auxiliary));
}

static FloatAttr f64(MLIRContext* context, double value) {
  return FloatAttr::get(Float64Type::get(context), value);
}

MlirType fheliumCiphertextTypeGet(MlirContext context,
                                  intptr_t primeCount,
                                  const int64_t* primeIds,
                                  double scale,
                                  int32_t domain,
                                  int32_t residues,
                                  int64_t components,
                                  int32_t modulusBasis,
                                  intptr_t batchRank,
                                  const int64_t* batchShape) {
  return wrap(CiphertextType::get(ArrayRef<int64_t>(primeIds, primeCount),
                                  f64(unwrap(context), scale),
                                  Domain(domain),
                                  Residues(residues),
                                  components,
                                  ModulusBasis(modulusBasis),
                                  ArrayRef<int64_t>(batchShape, batchRank)));
}

MlirType fheliumPlaintextTypeGet(MlirContext context,
                                 intptr_t primeCount,
                                 const int64_t* primeIds,
                                 double scale,
                                 int32_t encoding,
                                 int32_t domain,
                                 int32_t residues,
                                 int32_t modulusBasis,
                                 intptr_t batchRank,
                                 const int64_t* batchShape) {
  return wrap(PlaintextType::get(ArrayRef<int64_t>(primeIds, primeCount),
                                 f64(unwrap(context), scale),
                                 Encoding(encoding),
                                 Domain(domain),
                                 Residues(residues),
                                 ModulusBasis(modulusBasis),
                                 ArrayRef<int64_t>(batchShape, batchRank)));
}

MlirType fheliumCompressedPlaintextTypeGet(MlirContext context,
                                           intptr_t primeCount,
                                           const int64_t* primeIds,
                                           double scale,
                                           int32_t domain,
                                           int32_t residues,
                                           int32_t layout,
                                           int64_t uniqueCount,
                                           int32_t modulusBasis,
                                           intptr_t batchRank,
                                           const int64_t* batchShape) {
  MLIRContext* ctx = unwrap(context);
  return wrap(
      CompressedPlaintextType::get(ctx,
                                   ArrayRef<int64_t>(primeIds, primeCount),
                                   f64(ctx, scale),
                                   Domain(domain),
                                   Residues(residues),
                                   CompressionLayout(layout),
                                   uniqueCount,
                                   ModulusBasis(modulusBasis),
                                   ArrayRef<int64_t>(batchShape, batchRank)));
}

MlirType fheliumKeyTypeGet(MlirContext context,
                           MlirStringRef role,
                           intptr_t primeCount,
                           const int64_t* primeIds,
                           intptr_t offsetCount,
                           const int64_t* digitOffsets,
                           intptr_t digitIdCount,
                           const int64_t* digitIds) {
  return wrap(KeyType::get(unwrap(context),
                           unwrap(role),
                           ArrayRef<int64_t>(primeIds, primeCount),
                           ArrayRef<int64_t>(digitOffsets, offsetCount),
                           ArrayRef<int64_t>(digitIds, digitIdCount)));
}

FheliumValueState fheliumValueState(MlirType type) {
  Type value = unwrap(type);
  FheliumValueState state{};
  ArrayRef<int64_t> batch, ids;
  if (auto ct = dyn_cast<CiphertextType>(value)) {
    state.kind = 1;
    state.domain = int32_t(ct.getDomain());
    state.residues = int32_t(ct.getResidues());
    state.modulusBasis = int32_t(ct.getModulusBasis());
    ids = ct.getPrimeIds();
    state.components = ct.getComponents();
    state.scale = ct.getScaleValue();
    batch = ct.getBatchShape();
  } else if (auto pt = dyn_cast<PlaintextType>(value)) {
    state.kind = 2;
    state.domain = int32_t(pt.getDomain());
    state.residues = int32_t(pt.getResidues());
    state.encoding = int32_t(pt.getEncoding());
    state.modulusBasis = int32_t(pt.getModulusBasis());
    ids = pt.getPrimeIds();
    state.scale = pt.getScaleValue();
    batch = pt.getBatchShape();
  } else if (auto cp = dyn_cast<CompressedPlaintextType>(value)) {
    state.kind = 3;
    state.domain = int32_t(cp.getDomain());
    state.residues = int32_t(cp.getResidues());
    state.modulusBasis = int32_t(cp.getModulusBasis());
    state.layout = int32_t(cp.getLayout());
    ids = cp.getPrimeIds();
    state.uniqueCount = cp.getUniqueCount();
    state.scale = cp.getScaleValue();
    batch = cp.getBatchShape();
  }
  state.primeCount = ids.size();
  state.primeIds = ids.data();
  state.batchRank = batch.size();
  state.batchShape = batch.data();
  return state;
}

#include "fhelium-compiler-c/Dialect/CKKS.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/CAPI/Support.h"

using namespace mlir;
using namespace fhelium::ckks;

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(FHEliumCKKS, fhelium_ckks, CKKSDialect)

MlirAttribute fheliumChainGet(MlirContext context,
                              intptr_t qCount,
                              const int64_t* qModuli,
                              intptr_t pCount,
                              const int64_t* pModuli,
                              intptr_t depths,
                              const int64_t* basisOffsets,
                              intptr_t idCount,
                              const int64_t* basisIds,
                              const double* scales,
                              const double* rescaleDivisors,
                              int64_t ringDimension,
                              int64_t galoisGenerator) {
  MLIRContext* ctx = unwrap(context);
  return wrap(ChainAttr::get(
      ctx,
      DenseI64ArrayAttr::get(ctx, {qModuli, size_t(qCount)}),
      DenseI64ArrayAttr::get(ctx, {pModuli, size_t(pCount)}),
      DenseI64ArrayAttr::get(ctx, {basisOffsets, size_t(depths + 1)}),
      DenseI64ArrayAttr::get(ctx, {basisIds, size_t(idCount)}),
      DenseF64ArrayAttr::get(ctx, {scales, size_t(depths)}),
      DenseF64ArrayAttr::get(ctx, {rescaleDivisors, size_t(depths)}),
      ringDimension,
      galoisGenerator));
}

static FloatAttr f64(MLIRContext* context, double value) {
  return FloatAttr::get(Float64Type::get(context), value);
}

MlirType fheliumCiphertextTypeGet(MlirAttribute chain,
                                  int64_t depth,
                                  double scale,
                                  int32_t domain,
                                  int32_t residues,
                                  int64_t components,
                                  int32_t modulusBasis,
                                  intptr_t batchRank,
                                  const int64_t* batchShape) {
  auto attr = cast<ChainAttr>(unwrap(chain));
  return wrap(CiphertextType::get(attr,
                                  depth,
                                  f64(attr.getContext(), scale),
                                  Domain(domain),
                                  Residues(residues),
                                  components,
                                  ModulusBasis(modulusBasis),
                                  ArrayRef<int64_t>(batchShape, batchRank)));
}

MlirType fheliumPlaintextTypeGet(MlirAttribute chain,
                                 int64_t depth,
                                 double scale,
                                 int32_t encoding,
                                 int32_t domain,
                                 int32_t residues,
                                 int32_t modulusBasis,
                                 intptr_t batchRank,
                                 const int64_t* batchShape) {
  auto attr = cast<ChainAttr>(unwrap(chain));
  return wrap(PlaintextType::get(attr,
                                 depth,
                                 f64(attr.getContext(), scale),
                                 Encoding(encoding),
                                 Domain(domain),
                                 Residues(residues),
                                 ModulusBasis(modulusBasis),
                                 ArrayRef<int64_t>(batchShape, batchRank)));
}

MlirType fheliumCompressedPlaintextTypeGet(MlirAttribute chain,
                                           int64_t depth,
                                           double scale,
                                           int32_t domain,
                                           int32_t residues,
                                           int32_t layout,
                                           int64_t uniqueCount,
                                           int32_t modulusBasis,
                                           intptr_t batchRank,
                                           const int64_t* batchShape) {
  auto attr = cast<ChainAttr>(unwrap(chain));
  MLIRContext* ctx = attr.getContext();
  return wrap(
      CompressedPlaintextType::get(ctx,
                                   attr,
                                   depth,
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
  ArrayRef<int64_t> batch;
  if (auto ct = dyn_cast<CiphertextType>(value)) {
    state.kind = 1;
    state.domain = int32_t(ct.getDomain());
    state.residues = int32_t(ct.getResidues());
    state.modulusBasis = int32_t(ct.getModulusBasis());
    state.depth = ct.getDepth();
    state.components = ct.getComponents();
    state.scale = ct.getScaleValue();
    batch = ct.getBatchShape();
  } else if (auto pt = dyn_cast<PlaintextType>(value)) {
    state.kind = 2;
    state.domain = int32_t(pt.getDomain());
    state.residues = int32_t(pt.getResidues());
    state.encoding = int32_t(pt.getEncoding());
    state.modulusBasis = int32_t(pt.getModulusBasis());
    state.depth = pt.getDepth();
    state.scale = pt.getScaleValue();
    batch = pt.getBatchShape();
  } else if (auto cp = dyn_cast<CompressedPlaintextType>(value)) {
    state.kind = 3;
    state.domain = int32_t(cp.getDomain());
    state.residues = int32_t(cp.getResidues());
    state.modulusBasis = int32_t(cp.getModulusBasis());
    state.layout = int32_t(cp.getLayout());
    state.depth = cp.getDepth();
    state.uniqueCount = cp.getUniqueCount();
    state.scale = cp.getScaleValue();
    batch = cp.getBatchShape();
  }
  state.batchRank = batch.size();
  state.batchShape = batch.data();
  return state;
}

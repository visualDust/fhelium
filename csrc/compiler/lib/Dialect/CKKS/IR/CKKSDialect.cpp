// FHElium CKKS dialect: registration, chain queries, result-state inference
// and verifiers.

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include <cmath>
#include <cstdlib>

using namespace mlir;
using namespace fhelium::ckks;

namespace fhelium::ckks {
// Bracketed integer lists of type parameters, `[2, 3]`.
static FailureOr<SmallVector<int64_t>> parseIntegers(AsmParser& parser) {
  SmallVector<int64_t> values;
  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&] {
        return parser.parseInteger(values.emplace_back());
      }))
    return failure();
  return values;
}

static void printIntegers(AsmPrinter& printer, ArrayRef<int64_t> values) {
  printer << '[';
  llvm::interleaveComma(values, printer);
  printer << ']';
}
}  // namespace fhelium::ckks

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.cpp.inc"
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSEnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSAttrs.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSTypes.cpp.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSOps.cpp.inc"

namespace {
struct CKKSAsmInterface : public OpAsmDialectInterface {
  using OpAsmDialectInterface::OpAsmDialectInterface;
  AliasResult getAlias(Attribute attr, raw_ostream& os) const override {
    if (isa<ChainAttr>(attr)) {
      os << "chain";
      return AliasResult::FinalAlias;
    }
    return AliasResult::NoAlias;
  }
};
}  // namespace

void CKKSDialect::initialize() {
  registerAttributes();
  registerTypes();
  addOperations<
#define GET_OP_LIST
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSOps.cpp.inc"
      >();
  addInterfaces<CKKSAsmInterface>();
}

void CKKSDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSAttrs.cpp.inc"
      >();
}

void CKKSDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSTypes.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// Chain
//===----------------------------------------------------------------------===//

llvm::ArrayRef<int64_t> ChainAttr::primeIds(int64_t depth) const {
  auto offsets = getBasisOffsets().asArrayRef();
  auto ids = getBasisIds().asArrayRef();
  return ids.slice(offsets[depth], offsets[depth + 1] - offsets[depth]);
}

bool ChainAttr::isSubbasis(int64_t source, int64_t target) const {
  auto from = primeIds(source);
  for (int64_t id : primeIds(target))
    if (!llvm::is_contained(from, id)) return false;
  return true;
}

int64_t ChainAttr::modulus(int64_t id) const {
  auto q = getQModuli().asArrayRef();
  return id < int64_t(q.size()) ? q[id] : getPModuli()[id - q.size()];
}

// round(Delta_t D / (Delta_s R)), ties to even, in exact integer arithmetic
// over the binary64 mantissas of both scales.
llvm::APInt fhelium::ckks::transitionMultiplier(ChainAttr chain,
                                                int64_t source,
                                                int64_t target,
                                                double sourceScale,
                                                double targetScale) {
  auto from = chain.primeIds(source), to = chain.primeIds(target);
  auto decompose = [](double value, int& exponent) {
    double fraction = std::frexp(value, &exponent);
    exponent -= 53;
    return uint64_t(std::ldexp(fraction, 53));
  };
  int targetExponent, sourceExponent;
  uint64_t targetMantissa = decompose(targetScale, targetExponent);
  uint64_t sourceMantissa = decompose(sourceScale, sourceExponent);
  int shift = targetExponent - sourceExponent;
  unsigned width =
      64 * unsigned(from.size() + to.size() + 4) + unsigned(std::abs(shift));
  llvm::APInt numerator(width, targetMantissa),
      denominator(width, sourceMantissa);
  for (int64_t id : from)
    if (!llvm::is_contained(to, id))
      numerator *= llvm::APInt(width, chain.modulus(id));
  for (int64_t id : to)
    if (!llvm::is_contained(from, id))
      denominator *= llvm::APInt(width, chain.modulus(id));
  if (shift > 0)
    numerator <<= shift;
  else
    denominator <<= -shift;
  llvm::APInt quotient(width, 0), remainder(width, 0);
  llvm::APInt::udivrem(numerator, denominator, quotient, remainder);
  llvm::APInt twice = remainder.zext(width + 1) << 1,
              whole = denominator.zext(width + 1);
  if (twice.ugt(whole) || (twice == whole && quotient[0])) ++quotient;
  // One sign bit keeps the signless attribute value nonnegative.
  return quotient.trunc(quotient.getActiveBits() + 1);
}

//===----------------------------------------------------------------------===//
// Type helpers
//===----------------------------------------------------------------------===//

static Residues residuesFor(Domain domain) {
  return domain == Domain::ntt ? Residues::montgomery : Residues::standard;
}

CiphertextType CiphertextType::withDepth(int64_t depth, FloatAttr scale) const {
  return get(getChain(),
             depth,
             scale,
             getDomain(),
             getResidues(),
             getComponents(),
             getModulusBasis(),
             getBatchShape());
}

CiphertextType CiphertextType::withScale(FloatAttr scale) const {
  return withDepth(getDepth(), scale);
}

CiphertextType CiphertextType::withDomain(Domain domain) const {
  return get(getChain(),
             getDepth(),
             getScale(),
             domain,
             residuesFor(domain),
             getComponents(),
             getModulusBasis(),
             getBatchShape());
}

CiphertextType CiphertextType::withComponents(int64_t components) const {
  return get(getChain(),
             getDepth(),
             getScale(),
             getDomain(),
             getResidues(),
             components,
             getModulusBasis(),
             getBatchShape());
}

PlaintextType PlaintextType::withDepth(int64_t depth, FloatAttr scale) const {
  return get(getChain(),
             depth,
             scale,
             getEncoding(),
             getDomain(),
             getResidues(),
             getModulusBasis(),
             getBatchShape());
}

PlaintextType PlaintextType::withScale(FloatAttr scale) const {
  return withDepth(getDepth(), scale);
}

//===----------------------------------------------------------------------===//
// State inference
//===----------------------------------------------------------------------===//

static FloatAttr f64(MLIRContext* context, double value) {
  return FloatAttr::get(Float64Type::get(context), value);
}

// Properties built for type inference hold no attribute when the default
// output domain is used.
static Domain domainNamed(StringAttr name) {
  return name && name.getValue() == "ntt" ? Domain::ntt : Domain::coefficient;
}

static CiphertextType withState(CiphertextType type,
                                int64_t depth,
                                FloatAttr scale,
                                Domain domain,
                                Residues residues,
                                int64_t components) {
  return CiphertextType::get(type.getChain(),
                             depth,
                             scale,
                             domain,
                             residues,
                             components,
                             type.getModulusBasis(),
                             type.getBatchShape());
}

static CiphertextType ciphertext(Value value) {
  return cast<CiphertextType>(value.getType());
}

LogicalResult EncodeOp::inferReturnTypes(MLIRContext* context,
                                         std::optional<Location>,
                                         ValueRange operands,
                                         DictionaryAttr attributes,
                                         PropertyRef properties,
                                         RegionRange regions,
                                         SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto message = cast<RankedTensorType>(operands[0].getType());
  types.push_back(PlaintextType::get(adaptor.getChainAttr(),
                                     adaptor.getDepthAttr().getInt(),
                                     adaptor.getScaleAttr(),
                                     Encoding::integer_coefficients,
                                     Domain::coefficient,
                                     Residues::standard,
                                     ModulusBasis::Q,
                                     message.getShape().drop_back()));
  return success();
}

static ModulusBasis basisNamed(StringAttr name) {
  return name && name.getValue() == "QP" ? ModulusBasis::QP : ModulusBasis::Q;
}

LogicalResult ToRnsOp::inferReturnTypes(MLIRContext* context,
                                        std::optional<Location>,
                                        ValueRange operands,
                                        DictionaryAttr attributes,
                                        PropertyRef properties,
                                        RegionRange regions,
                                        SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto source = cast<PlaintextType>(operands[0].getType());
  types.push_back(PlaintextType::get(context,
                                     source.getChain(),
                                     source.getDepth(),
                                     source.getScale(),
                                     Encoding::rns,
                                     Domain::coefficient,
                                     Residues::standard,
                                     basisNamed(adaptor.getModulusBasisAttr()),
                                     source.getBatchShape()));
  return success();
}

LogicalResult PrepareCompressedOp::inferReturnTypes(
    MLIRContext* context,
    std::optional<Location>,
    ValueRange operands,
    DictionaryAttr attributes,
    PropertyRef properties,
    RegionRange regions,
    SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto message = cast<RankedTensorType>(operands[0].getType());
  Domain domain =
      adaptor.getPolynomialDomainAttr() &&
              adaptor.getPolynomialDomainAttr().getValue() == "coefficient"
          ? Domain::coefficient
          : Domain::ntt;
  // A scalar message is one period of length one.
  ArrayRef<int64_t> batch =
      message.getRank() ? message.getShape().drop_back() : ArrayRef<int64_t>();
  types.push_back(CompressedPlaintextType::get(
      context,
      adaptor.getChainAttr(),
      adaptor.getDepthAttr().getInt(),
      adaptor.getScaleAttr(),
      domain,
      Residues::montgomery,
      domain == Domain::ntt ? CompressionLayout::contiguous
                            : CompressionLayout::strided_sparse,
      adaptor.getUniqueCountAttr().getInt(),
      basisNamed(adaptor.getModulusBasisAttr()),
      batch));
  return success();
}

LogicalResult ToMontgomeryOp::inferReturnTypes(MLIRContext* context,
                                               std::optional<Location>,
                                               ValueRange operands,
                                               DictionaryAttr,
                                               PropertyRef,
                                               RegionRange,
                                               SmallVectorImpl<Type>& types) {
  auto source = cast<PlaintextType>(operands[0].getType());
  types.push_back(PlaintextType::get(context,
                                     source.getChain(),
                                     source.getDepth(),
                                     source.getScale(),
                                     source.getEncoding(),
                                     source.getDomain(),
                                     Residues::montgomery,
                                     source.getModulusBasis(),
                                     source.getBatchShape()));
  return success();
}

static Type transformed(Type type, Domain domain) {
  if (auto value = dyn_cast<CiphertextType>(type))
    return withState(value,
                     value.getDepth(),
                     value.getScale(),
                     domain,
                     residuesFor(domain),
                     value.getComponents());
  auto value = cast<PlaintextType>(type);
  // Plaintexts stay in Montgomery residues after the inverse transform.
  return PlaintextType::get(value.getChain(),
                            value.getDepth(),
                            value.getScale(),
                            value.getEncoding(),
                            domain,
                            Residues::montgomery,
                            value.getModulusBasis(),
                            value.getBatchShape());
}

LogicalResult ToNttOp::inferReturnTypes(MLIRContext*,
                                        std::optional<Location>,
                                        ValueRange operands,
                                        DictionaryAttr,
                                        PropertyRef,
                                        RegionRange,
                                        SmallVectorImpl<Type>& types) {
  types.push_back(transformed(operands[0].getType(), Domain::ntt));
  return success();
}

LogicalResult FromNttOp::inferReturnTypes(MLIRContext*,
                                          std::optional<Location>,
                                          ValueRange operands,
                                          DictionaryAttr,
                                          PropertyRef,
                                          RegionRange,
                                          SmallVectorImpl<Type>& types) {
  types.push_back(transformed(operands[0].getType(), Domain::coefficient));
  return success();
}

LogicalResult CopyOp::inferReturnTypes(MLIRContext*,
                                       std::optional<Location>,
                                       ValueRange operands,
                                       DictionaryAttr,
                                       PropertyRef,
                                       RegionRange,
                                       SmallVectorImpl<Type>& types) {
  types.push_back(operands[0].getType());
  return success();
}

// The type `type` with the broadcast of its batch shape and that of
// `other`, or an error when the shapes do not broadcast.
static FailureOr<Type> broadcastTo(std::optional<Location> location,
                                   Type type,
                                   Type other) {
  FailureOr<SmallVector<int64_t>> batch =
      broadcastBatch(batchOf(type), batchOf(other));
  if (failed(batch))
    return emitOptionalError(location, "batch shapes do not broadcast");
  return withBatch(type, *batch);
}

static LogicalResult push(FailureOr<Type> type, SmallVectorImpl<Type>& types) {
  if (failed(type)) return failure();
  types.push_back(*type);
  return success();
}

static LogicalResult inferAdditive(std::optional<Location> location,
                                   ValueRange operands,
                                   SmallVectorImpl<Type>& types) {
  auto lhs = ciphertext(operands[0]);
  auto rhs = ciphertext(operands[1]);
  return push(
      broadcastTo(location,
                  withState(lhs,
                            lhs.getDepth(),
                            lhs.getScale(),
                            lhs.getDomain(),
                            lhs.getResidues(),
                            std::max(lhs.getComponents(), rhs.getComponents())),
                  rhs),
      types);
}

LogicalResult AddOp::inferReturnTypes(MLIRContext*,
                                      std::optional<Location> location,
                                      ValueRange operands,
                                      DictionaryAttr,
                                      PropertyRef,
                                      RegionRange,
                                      SmallVectorImpl<Type>& types) {
  return inferAdditive(location, operands, types);
}

LogicalResult SubtractOp::inferReturnTypes(MLIRContext*,
                                           std::optional<Location> location,
                                           ValueRange operands,
                                           DictionaryAttr,
                                           PropertyRef,
                                           RegionRange,
                                           SmallVectorImpl<Type>& types) {
  return inferAdditive(location, operands, types);
}

LogicalResult NegateOp::inferReturnTypes(MLIRContext*,
                                         std::optional<Location>,
                                         ValueRange operands,
                                         DictionaryAttr,
                                         PropertyRef,
                                         RegionRange,
                                         SmallVectorImpl<Type>& types) {
  types.push_back(operands[0].getType());
  return success();
}

LogicalResult MultiplyOp::inferReturnTypes(MLIRContext* context,
                                           std::optional<Location> location,
                                           ValueRange operands,
                                           DictionaryAttr,
                                           PropertyRef,
                                           RegionRange,
                                           SmallVectorImpl<Type>& types) {
  auto lhs = ciphertext(operands[0]);
  auto rhs = ciphertext(operands[1]);
  return push(
      broadcastTo(location,
                  withState(lhs,
                            lhs.getDepth(),
                            f64(context,
                                lhs.getScale().getValueAsDouble() *
                                    rhs.getScale().getValueAsDouble()),
                            lhs.getDomain(),
                            lhs.getResidues(),
                            lhs.getComponents() + rhs.getComponents() - 1),
                  rhs),
      types);
}

static double plaintextScale(Value value) {
  if (auto plain = dyn_cast<PlaintextType>(value.getType()))
    return plain.getScaleValue();
  return cast<CompressedPlaintextType>(value.getType()).getScaleValue();
}

LogicalResult MultiplyIntegerScalarOp::inferReturnTypes(
    MLIRContext*,
    std::optional<Location>,
    ValueRange operands,
    DictionaryAttr,
    PropertyRef,
    RegionRange,
    SmallVectorImpl<Type>& types) {
  types.push_back(operands[0].getType());
  return success();
}

LogicalResult AddScalarOp::inferReturnTypes(MLIRContext*,
                                            std::optional<Location>,
                                            ValueRange operands,
                                            DictionaryAttr,
                                            PropertyRef,
                                            RegionRange,
                                            SmallVectorImpl<Type>& types) {
  types.push_back(operands[0].getType());
  return success();
}

LogicalResult MultiplyScalarOp::inferReturnTypes(MLIRContext* context,
                                                 std::optional<Location>,
                                                 ValueRange operands,
                                                 DictionaryAttr attributes,
                                                 PropertyRef properties,
                                                 RegionRange regions,
                                                 SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto source = ciphertext(operands[0]);
  types.push_back(withState(
      source,
      source.getDepth(),
      f64(context,
          source.getScaleValue() * adaptor.getScalarScale().convertToDouble()),
      source.getDomain(),
      source.getResidues(),
      source.getComponents()));
  return success();
}

LogicalResult SumBatchOp::inferReturnTypes(MLIRContext*,
                                           std::optional<Location>,
                                           ValueRange operands,
                                           DictionaryAttr attributes,
                                           PropertyRef properties,
                                           RegionRange regions,
                                           SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto source = ciphertext(operands[0]);
  SmallVector<int64_t> batch(source.getBatchShape());
  int64_t dim = adaptor.getDim();
  batch.erase(batch.begin() + (dim < 0 ? dim + int64_t(batch.size()) : dim));
  types.push_back(CiphertextType::get(source.getChain(),
                                      source.getDepth(),
                                      source.getScale(),
                                      source.getDomain(),
                                      source.getResidues(),
                                      source.getComponents(),
                                      source.getModulusBasis(),
                                      batch));
  return success();
}

LogicalResult ToStandardOp::inferReturnTypes(MLIRContext* context,
                                             std::optional<Location>,
                                             ValueRange operands,
                                             DictionaryAttr,
                                             PropertyRef,
                                             RegionRange,
                                             SmallVectorImpl<Type>& types) {
  auto source = cast<PlaintextType>(operands[0].getType());
  types.push_back(PlaintextType::get(context,
                                     source.getChain(),
                                     source.getDepth(),
                                     source.getScale(),
                                     source.getEncoding(),
                                     source.getDomain(),
                                     Residues::standard,
                                     source.getModulusBasis(),
                                     source.getBatchShape()));
  return success();
}

LogicalResult MultiplyMonomialOp::inferReturnTypes(
    MLIRContext*,
    std::optional<Location>,
    ValueRange operands,
    DictionaryAttr,
    PropertyRef,
    RegionRange,
    SmallVectorImpl<Type>& types) {
  types.push_back(operands[0].getType());
  return success();
}

Type fhelium::ckks::withBatch(Type source, ArrayRef<int64_t> batch) {
  if (auto value = dyn_cast<CiphertextType>(source))
    return CiphertextType::get(value.getChain(),
                               value.getDepth(),
                               value.getScale(),
                               value.getDomain(),
                               value.getResidues(),
                               value.getComponents(),
                               value.getModulusBasis(),
                               batch);
  if (auto value = dyn_cast<PlaintextType>(source))
    return PlaintextType::get(value.getChain(),
                              value.getDepth(),
                              value.getScale(),
                              value.getEncoding(),
                              value.getDomain(),
                              value.getResidues(),
                              value.getModulusBasis(),
                              batch);
  auto value = cast<CompressedPlaintextType>(source);
  return CompressedPlaintextType::get(value.getContext(),
                                      value.getChain(),
                                      value.getDepth(),
                                      value.getScale(),
                                      value.getDomain(),
                                      value.getResidues(),
                                      value.getLayout(),
                                      value.getUniqueCount(),
                                      value.getModulusBasis(),
                                      batch);
}

FailureOr<SmallVector<int64_t>> fhelium::ckks::broadcastBatch(
    ArrayRef<int64_t> lhs, ArrayRef<int64_t> rhs) {
  if (lhs.size() < rhs.size()) std::swap(lhs, rhs);
  SmallVector<int64_t> batch(lhs);
  size_t offset = lhs.size() - rhs.size();
  for (auto [axis, extent] : llvm::enumerate(rhs)) {
    int64_t& joined = batch[offset + axis];
    if (extent == joined || extent == 1) continue;
    if (joined != 1) return failure();
    joined = extent;
  }
  return batch;
}

ArrayRef<int64_t> fhelium::ckks::batchOf(Type type) {
  if (auto value = dyn_cast<CiphertextType>(type)) return value.getBatchShape();
  if (auto value = dyn_cast<PlaintextType>(type)) return value.getBatchShape();
  return cast<CompressedPlaintextType>(type).getBatchShape();
}

LogicalResult StackBatchOp::inferReturnTypes(MLIRContext*,
                                             std::optional<Location> location,
                                             ValueRange operands,
                                             DictionaryAttr,
                                             PropertyRef,
                                             RegionRange,
                                             SmallVectorImpl<Type>& types) {
  if (operands.empty())
    return emitOptionalError(location,
                             "stack_batch requires at least one value");
  Type source = operands[0].getType();
  for (Value operand : operands.drop_front())
    if (operand.getType() != source)
      return emitOptionalError(location, "stack_batch values require one type");
  SmallVector<int64_t> batch{static_cast<int64_t>(operands.size())};
  llvm::append_range(batch, batchOf(source));
  types.push_back(withBatch(source, batch));
  return success();
}

LogicalResult RotationSumOp::inferReturnTypes(MLIRContext* context,
                                              std::optional<Location>,
                                              ValueRange operands,
                                              DictionaryAttr attributes,
                                              PropertyRef properties,
                                              RegionRange regions,
                                              SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto source = ciphertext(adaptor.getSources()[0]);
  int64_t depth = source.getDepth();
  FloatAttr scale = source.getScale();
  if (adaptor.getRescaleAttr() && adaptor.getRescaleAttr().getValue()) {
    scale = f64(
        context,
        source.getScaleValue() / source.getChain().getRescaleDivisors()[depth]);
    ++depth;
  }
  types.push_back(withState(
      source, depth, scale, Domain::coefficient, Residues::standard, 2));
  return success();
}

LogicalResult ReinterpretScaleOp::inferReturnTypes(
    MLIRContext*,
    std::optional<Location>,
    ValueRange operands,
    DictionaryAttr attributes,
    PropertyRef properties,
    RegionRange regions,
    SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  types.push_back(ciphertext(operands[0]).withScale(adaptor.getScaleAttr()));
  return success();
}

LogicalResult SelectBatchOp::inferReturnTypes(MLIRContext*,
                                              std::optional<Location>,
                                              ValueRange operands,
                                              DictionaryAttr attributes,
                                              PropertyRef properties,
                                              RegionRange regions,
                                              SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto drop = [&](ArrayRef<int64_t> shape) {
    SmallVector<int64_t> result(shape);
    int64_t dim = adaptor.getDim();
    result.erase(result.begin() +
                 (dim < 0 ? dim + int64_t(shape.size()) : dim));
    return result;
  };
  Type source = operands[0].getType();
  if (auto value = dyn_cast<CiphertextType>(source))
    types.push_back(CiphertextType::get(value.getChain(),
                                        value.getDepth(),
                                        value.getScale(),
                                        value.getDomain(),
                                        value.getResidues(),
                                        value.getComponents(),
                                        value.getModulusBasis(),
                                        drop(value.getBatchShape())));
  else if (auto value = dyn_cast<PlaintextType>(source))
    types.push_back(PlaintextType::get(value.getChain(),
                                       value.getDepth(),
                                       value.getScale(),
                                       value.getEncoding(),
                                       value.getDomain(),
                                       value.getResidues(),
                                       value.getModulusBasis(),
                                       drop(value.getBatchShape())));
  else {
    auto compressed = cast<CompressedPlaintextType>(source);
    types.push_back(
        CompressedPlaintextType::get(compressed.getContext(),
                                     compressed.getChain(),
                                     compressed.getDepth(),
                                     compressed.getScale(),
                                     compressed.getDomain(),
                                     compressed.getResidues(),
                                     compressed.getLayout(),
                                     compressed.getUniqueCount(),
                                     compressed.getModulusBasis(),
                                     drop(compressed.getBatchShape())));
  }
  return success();
}

LogicalResult SumPlaintextProductsOp::inferReturnTypes(
    MLIRContext* context,
    std::optional<Location>,
    ValueRange operands,
    DictionaryAttr attributes,
    PropertyRef properties,
    RegionRange regions,
    SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto source = ciphertext(adaptor.getCiphertexts()[0]);
  ArrayRef<int64_t> batch = source.getBatchShape();
  SmallVector<int64_t> shape;
  if (auto groups = adaptor.getGroupCountAttr())
    shape.push_back(groups.getInt());
  llvm::append_range(shape, batch);
  types.push_back(CiphertextType::get(
      source.getChain(),
      source.getDepth(),
      f64(context,
          source.getScaleValue() * plaintextScale(adaptor.getPlaintexts()[0])),
      source.getDomain(),
      source.getResidues(),
      source.getComponents(),
      source.getModulusBasis(),
      shape));
  return success();
}

LogicalResult SumIntegerScalarProductsOp::inferReturnTypes(
    MLIRContext* context,
    std::optional<Location>,
    ValueRange operands,
    DictionaryAttr attributes,
    PropertyRef properties,
    RegionRange regions,
    SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto source = ciphertext(adaptor.getCiphertexts()[0]);
  auto weights = cast<RankedTensorType>(adaptor.getWeights().getType());
  ArrayRef<int64_t> batch = source.getBatchShape();
  // A single operand enumerates K > 1 terms along its first batch axis.
  if (adaptor.getCiphertexts().size() != weights.getShape().back())
    batch = batch.drop_front();
  SmallVector<int64_t> shape;
  if (weights.getRank() == 2) shape.push_back(weights.getShape().front());
  llvm::append_range(shape, batch);
  double factor = adaptor.getWeightScale().convertToDouble();
  types.push_back(
      CiphertextType::get(source.getChain(),
                          source.getDepth(),
                          f64(context, source.getScaleValue() * factor),
                          source.getDomain(),
                          source.getResidues(),
                          source.getComponents(),
                          source.getModulusBasis(),
                          shape));
  return success();
}

LogicalResult MultiplyPlaintextOp::inferReturnTypes(
    MLIRContext* context,
    std::optional<Location> location,
    ValueRange operands,
    DictionaryAttr,
    PropertyRef,
    RegionRange,
    SmallVectorImpl<Type>& types) {
  auto source = ciphertext(operands[0]);
  return push(
      broadcastTo(
          location,
          source.withScale(f64(
              context, source.getScaleValue() * plaintextScale(operands[1]))),
          operands[1].getType()),
      types);
}

LogicalResult AddPlaintextOp::inferReturnTypes(MLIRContext*,
                                               std::optional<Location> location,
                                               ValueRange operands,
                                               DictionaryAttr,
                                               PropertyRef,
                                               RegionRange,
                                               SmallVectorImpl<Type>& types) {
  return push(
      broadcastTo(location, operands[0].getType(), operands[1].getType()),
      types);
}

LogicalResult RelinearizeOp::inferReturnTypes(MLIRContext* context,
                                              std::optional<Location>,
                                              ValueRange operands,
                                              DictionaryAttr attributes,
                                              PropertyRef properties,
                                              RegionRange regions,
                                              SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto source = ciphertext(operands[0]);
  Domain domain = domainNamed(adaptor.getOutputDomainAttr());
  int64_t depth = source.getDepth();
  FloatAttr scale = source.getScale();
  if (adaptor.getRescaleAttr() && adaptor.getRescaleAttr().getValue() &&
      depth >= 0) {
    scale = f64(
        context,
        source.getScaleValue() / source.getChain().getRescaleDivisors()[depth]);
    ++depth;
  }
  types.push_back(
      withState(source, depth, scale, domain, residuesFor(domain), 2));
  return success();
}

static CiphertextType keySwitched(CiphertextType source,
                                  StringAttr domainName) {
  Domain domain = domainNamed(domainName);
  return withState(source,
                   source.getDepth(),
                   source.getScale(),
                   domain,
                   residuesFor(domain),
                   source.getComponents());
}

LogicalResult RotateManyOp::inferReturnTypes(MLIRContext*,
                                             std::optional<Location>,
                                             ValueRange operands,
                                             DictionaryAttr attributes,
                                             PropertyRef properties,
                                             RegionRange regions,
                                             SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  types.append(
      adaptor.getKeys().size(),
      keySwitched(ciphertext(operands[0]), adaptor.getOutputDomainAttr()));
  return success();
}

LogicalResult ConjugateOp::inferReturnTypes(MLIRContext*,
                                            std::optional<Location>,
                                            ValueRange operands,
                                            DictionaryAttr attributes,
                                            PropertyRef properties,
                                            RegionRange regions,
                                            SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  types.push_back(
      keySwitched(ciphertext(operands[0]), adaptor.getOutputDomainAttr()));
  return success();
}

LogicalResult SwitchKeyOp::inferReturnTypes(MLIRContext*,
                                            std::optional<Location>,
                                            ValueRange operands,
                                            DictionaryAttr attributes,
                                            PropertyRef properties,
                                            RegionRange regions,
                                            SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  types.push_back(
      keySwitched(ciphertext(operands[0]), adaptor.getOutputDomainAttr()));
  return success();
}

LogicalResult RotateOp::inferReturnTypes(MLIRContext*,
                                         std::optional<Location>,
                                         ValueRange operands,
                                         DictionaryAttr attributes,
                                         PropertyRef properties,
                                         RegionRange regions,
                                         SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto source = ciphertext(operands[0]);
  Domain domain = domainNamed(adaptor.getOutputDomainAttr());
  types.push_back(withState(source,
                            source.getDepth(),
                            source.getScale(),
                            domain,
                            residuesFor(domain),
                            source.getComponents()));
  return success();
}

LogicalResult RescaleOp::inferReturnTypes(MLIRContext* context,
                                          std::optional<Location>,
                                          ValueRange operands,
                                          DictionaryAttr,
                                          PropertyRef,
                                          RegionRange,
                                          SmallVectorImpl<Type>& types) {
  auto source = ciphertext(operands[0]);
  int64_t depth = source.getDepth();
  if (depth < 0) {
    types.push_back(source);
    return success();
  }
  double divisor = source.getChain().getRescaleDivisors()[depth];
  types.push_back(
      withState(source,
                depth + 1,
                f64(context, source.getScale().getValueAsDouble() / divisor),
                source.getDomain(),
                source.getResidues(),
                source.getComponents()));
  return success();
}

LogicalResult ModSwitchOp::inferReturnTypes(MLIRContext* context,
                                            std::optional<Location>,
                                            ValueRange operands,
                                            DictionaryAttr attributes,
                                            PropertyRef properties,
                                            RegionRange regions,
                                            SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  auto source = ciphertext(operands[0]);
  int64_t target = adaptor.getTargetDepthAttr().getInt();
  ChainAttr chain = source.getChain();
  FloatAttr scale =
      source.getDepth() >= 0 && chain.isSubbasis(source.getDepth(), target)
          ? source.getScale()
          : f64(context, chain.getScales()[target]);
  types.push_back(withState(source,
                            target,
                            scale,
                            source.getDomain(),
                            source.getResidues(),
                            source.getComponents()));
  return success();
}

static LogicalResult inferRaised(MLIRContext* context,
                                 Value operand,
                                 int64_t target,
                                 SmallVectorImpl<Type>& types) {
  auto source = ciphertext(operand);
  types.push_back(withState(source,
                            target,
                            source.getScale(),
                            Domain::coefficient,
                            Residues::standard,
                            2));
  return success();
}

LogicalResult ModulusRaiseOp::inferReturnTypes(MLIRContext* context,
                                               std::optional<Location>,
                                               ValueRange operands,
                                               DictionaryAttr attributes,
                                               PropertyRef properties,
                                               RegionRange regions,
                                               SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  return inferRaised(
      context, operands[0], adaptor.getTargetDepthAttr().getInt(), types);
}

LogicalResult EncapsulatedModulusRaiseOp::inferReturnTypes(
    MLIRContext* context,
    std::optional<Location>,
    ValueRange operands,
    DictionaryAttr attributes,
    PropertyRef properties,
    RegionRange regions,
    SmallVectorImpl<Type>& types) {
  Adaptor adaptor(operands, attributes, properties, regions);
  return inferRaised(
      context, operands[0], adaptor.getTargetDepthAttr().getInt(), types);
}

//===----------------------------------------------------------------------===//
// Verifiers
//===----------------------------------------------------------------------===//

// Operands of one operation share a chain; values cross chains only through
// convert_chain.
static LogicalResult verifySameChain(Operation* op) {
  ChainAttr chain;
  for (Type type : op->getOperandTypes()) {
    ChainAttr found;
    if (auto value = dyn_cast<CiphertextType>(type))
      found = value.getChain();
    else if (auto value = dyn_cast<PlaintextType>(type))
      found = value.getChain();
    else if (auto value = dyn_cast<CompressedPlaintextType>(type))
      found = value.getChain();
    if (!found) continue;
    if (chain && found != chain)
      return op->emitOpError("operands belong to different modulus chains");
    chain = found;
  }
  return success();
}

static LogicalResult verifyJoin(Operation* op, Value lhs, Value rhs) {
  auto left = ciphertext(lhs);
  auto right = ciphertext(rhs);
  if (failed(verifySameChain(op))) return failure();
  if (left.getModulusBasis() != right.getModulusBasis())
    return op->emitOpError("operands differ in modulus basis");
  if (failed(broadcastBatch(left.getBatchShape(), right.getBatchShape())))
    return op->emitOpError("operand batch shapes do not broadcast");
  if (left.getDepth() != right.getDepth())
    return op->emitOpError("operands have depths ")
           << left.getDepth() << " and " << right.getDepth();
  return success();
}

LogicalResult AddOp::verify() { return verifyJoin(*this, getLhs(), getRhs()); }
LogicalResult SubtractOp::verify() {
  return verifyJoin(*this, getLhs(), getRhs());
}

LogicalResult MultiplyPlaintextOp::verify() { return verifySameChain(*this); }
LogicalResult AddPlaintextOp::verify() { return verifySameChain(*this); }

LogicalResult BootstrapOp::verifySymbolUses(SymbolTableCollection& symbols) {
  auto callee =
      symbols.lookupNearestSymbolFrom<func::FuncOp>(*this, getCalleeAttr());
  if (!callee)
    return emitOpError("callee ") << getCallee() << " is not a func.func";
  FunctionType type = callee.getFunctionType();
  if (type.getNumInputs() != 1 || type.getNumResults() != 1 ||
      type.getInput(0) != getSource().getType() ||
      type.getResult(0) != getResult().getType())
    return emitOpError("operand and result types differ from callee type ")
           << type;
  return success();
}

LogicalResult ConvertChainOp::verify() {
  auto source = ciphertext(getSource());
  auto result = ciphertext(getResult());
  auto moduli = [](CiphertextType type) {
    SmallVector<int64_t> values;
    for (int64_t id : type.getChain().primeIds(type.getDepth()))
      values.push_back(type.getChain().modulus(id));
    return values;
  };
  if (source.getDepth() < 0 || result.getDepth() < 0 ||
      moduli(source) != moduli(result))
    return emitOpError("requires equal active Q moduli");
  if (result != CiphertextType::get(result.getChain(),
                                    result.getDepth(),
                                    source.getScale(),
                                    source.getDomain(),
                                    source.getResidues(),
                                    source.getComponents(),
                                    source.getModulusBasis(),
                                    source.getBatchShape()))
    return emitOpError("changes value state other than the chain and depth");
  return success();
}

LogicalResult MultiplyOp::verify() {
  for (Value value : {getLhs(), getRhs()}) {
    auto type = ciphertext(value);
    if (type.getDomain() != Domain::ntt ||
        type.getResidues() != Residues::montgomery)
      return emitOpError("requires NTT/Montgomery operands");
  }
  return verifyJoin(*this, getLhs(), getRhs());
}

//===----------------------------------------------------------------------===//
// Folders: identities that keep every residue
//===----------------------------------------------------------------------===//

OpFoldResult NegateOp::fold(FoldAdaptor) {
  if (auto inner = getSource().getDefiningOp<NegateOp>())
    return inner.getSource();
  return {};
}

OpFoldResult MultiplyIntegerScalarOp::fold(FoldAdaptor) {
  if (getScalar().isOne()) return getSource();
  // k1 (k2 c) is (k1 k2) c modulo every prime.
  auto inner = getSource().getDefiningOp<MultiplyIntegerScalarOp>();
  if (!inner) return {};
  llvm::APInt left = getScalar(), right = inner.getScalar();
  unsigned width = left.getBitWidth() + right.getBitWidth();
  llvm::APInt product = left.sext(width) * right.sext(width);
  product = product.trunc(product.getSignificantBits());
  Builder builder(getContext());
  setScalarAttr(builder.getIntegerAttr(
      builder.getIntegerType(product.getBitWidth()), product));
  getSourceMutable().assign(inner.getSource());
  return getResult();
}

OpFoldResult ModSwitchOp::fold(FoldAdaptor) {
  if (getSource().getType() == getType()) return getSource();
  return {};
}

OpFoldResult ReinterpretScaleOp::fold(FoldAdaptor) {
  if (getSource().getType() == getType()) return getSource();
  // Only the last assigned scale of a chain of reinterpretations remains.
  if (auto inner = getSource().getDefiningOp<ReinterpretScaleOp>()) {
    getSourceMutable().assign(inner.getSource());
    return getResult();
  }
  return {};
}

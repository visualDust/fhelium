// FHElium logical dialect: materialized-state inference, alignment plans and
// folders.

#include "fhelium-compiler/Dialect/Logical/IR/LogicalDialect.h"
#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include <sstream>

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

#include "fhelium-compiler/Dialect/Logical/IR/LogicalDialect.cpp.inc"
#define GET_OP_CLASSES
#include "fhelium-compiler/Dialect/Logical/IR/LogicalOps.cpp.inc"

void fhelium::logical::LogicalDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "fhelium-compiler/Dialect/Logical/IR/LogicalOps.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// Managed state helpers
//===----------------------------------------------------------------------===//

CiphertextType logical::materialized(CiphertextType type) {
  return CiphertextType::get(type.getChain(),
                             type.getDepth(),
                             type.getScale(),
                             Domain::coefficient,
                             Residues::standard,
                             2,
                             type.getModulusBasis(),
                             type.getBatchShape());
}

int64_t logical::normalizeStep(int64_t step, int64_t ringDimension) {
  int64_t slots = ringDimension / 2;
  int64_t shifted = (step + slots / 2) % slots;
  if (shifted < 0) shifted += slots;
  return shifted - slots / 2;
}

static double switchedScale(CiphertextType type, int64_t target) {
  ChainAttr chain = type.getChain();
  return chain.isSubbasis(type.getDepth(), target) ? type.getScaleValue()
                                                   : chain.getScales()[target];
}

FailureOr<logical::Alignment> logical::planAlignment(CiphertextType lhs,
                                                     CiphertextType rhs,
                                                     std::string& error,
                                                     bool depthOnly) {
  Alignment plan;
  int64_t dl = lhs.getDepth(), dr = rhs.getDepth();
  if (dl < 0 || dr < 0 ||
      (dl == dr && (depthOnly || lhs.getScaleValue() == rhs.getScaleValue())))
    return plan;
  // The operand with more remaining capacity (lower depth) moves; lhs when
  // the depths agree.
  plan.adjusted = dl <= dr ? 0 : 1;
  CiphertextType a = plan.adjusted ? rhs : lhs, b = plan.adjusted ? lhs : rhs;
  int64_t da = a.getDepth(), db = b.getDepth();
  ChainAttr chain = a.getChain();
  if (da < db && (depthOnly || switchedScale(a, db) == b.getScaleValue())) {
    plan.kind = Alignment::Kind::modSwitch;
    plan.target = db;
    plan.scale = switchedScale(a, db);
    return plan;
  }
  plan.target = da < db ? db : db + 1;
  auto describe = [&] {
    std::ostringstream text;
    text.precision(17);
    text << "cannot align actual scales " << lhs.getScaleValue() << " and "
         << rhs.getScaleValue() << " at depths " << dl << " and " << dr;
    return text.str();
  };
  if (plan.target > chain.getMaxDepth()) {
    error = describe() + ": the chain has no further depth";
    return failure();
  }
  plan.switchOther = da == db;
  plan.scale =
      plan.switchOther ? switchedScale(b, plan.target) : b.getScaleValue();
  plan.preSwitch = plan.target - 1 > da;
  double source =
      plan.preSwitch ? switchedScale(a, plan.target - 1) : a.getScaleValue();
  plan.multiplier = transitionMultiplier(
      chain, plan.target - 1, plan.target, source, plan.scale);
  if (plan.multiplier.isZero()) {
    error = describe() + ": the scale multiplier rounds to zero";
    return failure();
  }
  plan.kind = Alignment::Kind::scale;
  return plan;
}

//===----------------------------------------------------------------------===//
// Materialized-state inference
//===----------------------------------------------------------------------===//

static FloatAttr f64(MLIRContext* context, double value) {
  return FloatAttr::get(Float64Type::get(context), value);
}

static CiphertextType at(CiphertextType type, int64_t depth, double scale) {
  return CiphertextType::get(type.getChain(),
                             depth,
                             f64(type.getContext(), scale),
                             Domain::coefficient,
                             Residues::standard,
                             2,
                             type.getModulusBasis(),
                             type.getBatchShape());
}

// The materialized ciphertext operand of a unary operation or one side of a
// binary operation with a public Tensor.
static FailureOr<CiphertextType> encrypted(std::optional<Location> location,
                                           ValueRange operands) {
  for (Value operand : operands)
    if (auto type = dyn_cast<CiphertextType>(operand.getType()))
      return logical::materialized(type);
  return emitOptionalError(location, "requires a ciphertext operand");
}

// Materialized product of `type` and a plaintext or real scalar encoded at
// the default scale of its depth, after one rescale.
static FailureOr<CiphertextType> rescaledProduct(
    std::optional<Location> location, CiphertextType type, double factor) {
  int64_t depth = type.getDepth();
  if (depth < 0) return type;
  ChainAttr chain = type.getChain();
  if (depth >= chain.getMaxDepth())
    return emitOptionalError(
        location, "a product at depth ", depth, " exceeds the chain");
  return at(type,
            depth + 1,
            type.getScaleValue() * factor / chain.getRescaleDivisors()[depth]);
}

// The batch shape of a ciphertext or of a public message Tensor
// `[*batch, slots]`.
static ArrayRef<int64_t> operandBatch(Value operand) {
  if (auto type = dyn_cast<CiphertextType>(operand.getType()))
    return type.getBatchShape();
  if (auto tensor = dyn_cast<RankedTensorType>(operand.getType());
      tensor && tensor.getRank())
    return tensor.getShape().drop_back();
  return {};
}

static FailureOr<CiphertextType> inferJoined(std::optional<Location> location,
                                             ValueRange operands,
                                             bool product) {
  auto lhs = dyn_cast<CiphertextType>(operands[0].getType());
  auto rhs = dyn_cast<CiphertextType>(operands[1].getType());
  if (!lhs || !rhs) {
    FailureOr<CiphertextType> value = encrypted(location, operands);
    if (failed(value) || !product) return value;
    return rescaledProduct(
        location, *value, value->getChain().getScales()[value->getDepth()]);
  }
  // Equal states join as they are, three-component and NTT values included.
  if (!product && lhs == rhs) return lhs;
  lhs = logical::materialized(lhs);
  rhs = logical::materialized(rhs);
  if (lhs.getDepth() < 0 || rhs.getDepth() < 0) return lhs;
  std::string error;
  FailureOr<logical::Alignment> plan =
      logical::planAlignment(lhs, rhs, error, product);
  if (failed(plan)) return emitOptionalError(location, error);
  double left = lhs.getScaleValue(), right = rhs.getScaleValue();
  int64_t depth = lhs.getDepth();
  if (plan->kind != logical::Alignment::Kind::none) {
    depth = plan->target;
    (plan->adjusted ? right : left) = plan->scale;
    if (!product) (plan->adjusted ? left : right) = plan->scale;
  }
  CiphertextType joined = at(lhs, depth, left);
  return product ? rescaledProduct(location, joined, right) : joined;
}

static FailureOr<CiphertextType> inferBinary(std::optional<Location> location,
                                             ValueRange operands,
                                             bool product) {
  // Batch axes broadcast right-aligned; size-one and missing axes repeat.
  FailureOr<SmallVector<int64_t>> batch = ckks::broadcastBatch(
      operandBatch(operands[0]), operandBatch(operands[1]));
  if (failed(batch))
    return emitOptionalError(location, "batch shapes do not broadcast");
  FailureOr<CiphertextType> joined = inferJoined(location, operands, product);
  if (failed(joined)) return joined;
  return cast<CiphertextType>(withBatch(*joined, *batch));
}

#define FHELIUM_LOGICAL_INFER(Op, body)                         \
  LogicalResult logical::Op::inferReturnTypes(                  \
      MLIRContext* context,                                     \
      std::optional<Location> location,                         \
      ValueRange operands,                                      \
      DictionaryAttr attributes,                                \
      PropertyRef properties,                                   \
      RegionRange regions,                                      \
      SmallVectorImpl<Type>& types) {                           \
    FailureOr<CiphertextType> type = body;                      \
    if (failed(type)) return failure();                         \
    types.push_back(*type);                                     \
    return success();                                           \
  }                                                             \
  bool logical::Op::isCompatibleReturnTypes(TypeRange inferred, \
                                            TypeRange actual) { \
    return compatible(inferred, actual);                        \
  }

// Placement replaces the materialized result type by the pending state of
// the same value.
static bool compatible(TypeRange inferred, TypeRange actual) {
  if (inferred.size() != 1 || actual.size() != 1) return false;
  auto left = dyn_cast<CiphertextType>(inferred[0]);
  auto right = dyn_cast<CiphertextType>(actual[0]);
  return left && right && left.getChain() == right.getChain() &&
         left.getModulusBasis() == right.getModulusBasis() &&
         left.getBatchShape() == right.getBatchShape();
}

FHELIUM_LOGICAL_INFER(AddOp, inferBinary(location, operands, false))
FHELIUM_LOGICAL_INFER(SubtractOp, inferBinary(location, operands, false))
FHELIUM_LOGICAL_INFER(MultiplyOp, inferBinary(location, operands, true))
// Negation and integer products act on any state.
static FailureOr<CiphertextType> unchanged(std::optional<Location> location,
                                           ValueRange operands) {
  if (auto type = dyn_cast<CiphertextType>(operands[0].getType())) return type;
  return emitOptionalError(location, "requires a ciphertext operand");
}

FHELIUM_LOGICAL_INFER(NegateOp, unchanged(location, operands))
FHELIUM_LOGICAL_INFER(AddScalarOp, encrypted(location, operands))
FHELIUM_LOGICAL_INFER(
    RollOp, ([&]() -> FailureOr<CiphertextType> {
      Adaptor adaptor(operands, attributes, properties, regions);
      auto source = dyn_cast<CiphertextType>(operands[0].getType());
      // A rotation by a multiple of the slot count is the operand itself.
      if (source &&
          logical::normalizeStep(adaptor.getShift(),
                                 source.getChain().getRingDimension()) == 0)
        return source;
      return encrypted(location, operands);
    })())
FHELIUM_LOGICAL_INFER(SumOp, encrypted(location, operands))
FHELIUM_LOGICAL_INFER(
    MultiplyScalarOp, ([&]() -> FailureOr<CiphertextType> {
      Adaptor adaptor(operands, attributes, properties, regions);
      if (isa<IntegerAttr>(adaptor.getScalarAttr()))
        return unchanged(location, operands);
      FailureOr<CiphertextType> value = encrypted(location, operands);
      if (failed(value)) return value;
      return rescaledProduct(
          location,
          *value,
          value->getDepth() < 0
              ? 0.0
              : value->getChain().getScales()[value->getDepth()]);
    })())

#undef FHELIUM_LOGICAL_INFER

//===----------------------------------------------------------------------===//
// Folders: identities that keep every residue
//===----------------------------------------------------------------------===//

OpFoldResult logical::NegateOp::fold(FoldAdaptor) {
  auto inner = getSource().getDefiningOp<NegateOp>();
  if (inner && inner.getSource().getType() == getType())
    return inner.getSource();
  return {};
}

void logical::randomEffects(
    Operation* op,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>&
        effects) {
  bool draws = isa<AddScalarOp>(op);
  if (auto scalar = dyn_cast<MultiplyScalarOp>(op))
    draws = isa<FloatAttr>(scalar.getScalarAttr());
  if (isa<AddOp, SubtractOp, MultiplyOp>(op))
    draws = llvm::any_of(op->getOperandTypes(),
                         [](Type type) { return !isa<CiphertextType>(type); });
  if (!draws) return;
  effects.emplace_back(MemoryEffects::Read::get(), ckks::RandomStream::get());
  effects.emplace_back(MemoryEffects::Write::get(), ckks::RandomStream::get());
}

OpFoldResult logical::MultiplyScalarOp::fold(FoldAdaptor) {
  auto integer = dyn_cast<IntegerAttr>(getScalarAttr());
  if (!integer) return {};
  if (integer.getValue().isOne() && getSource().getType() == getType())
    return getSource();
  // An integer chain k1 (k2 x) becomes (k1 k2) x.
  auto inner = getSource().getDefiningOp<MultiplyScalarOp>();
  auto innerInteger =
      inner ? dyn_cast<IntegerAttr>(inner.getScalarAttr()) : IntegerAttr();
  if (!innerInteger) return {};
  llvm::APInt left = integer.getValue(), right = innerInteger.getValue();
  unsigned width = left.getBitWidth() + right.getBitWidth();
  llvm::APInt product = left.sext(width) * right.sext(width);
  product = product.trunc(product.getSignificantBits());
  Builder builder(getContext());
  setScalarAttr(builder.getIntegerAttr(
      builder.getIntegerType(product.getBitWidth()), product));
  getSourceMutable().assign(inner.getSource());
  return getResult();
}

OpFoldResult logical::RollOp::fold(FoldAdaptor) {
  auto source = dyn_cast<CiphertextType>(getSource().getType());
  if (!source) return {};
  int64_t step =
      normalizeStep(getShift(), source.getChain().getRingDimension());
  if (step == 0 && source == getType()) return getSource();
  if (step == int64_t(getShift())) return {};
  setShift(step);
  return getResult();
}

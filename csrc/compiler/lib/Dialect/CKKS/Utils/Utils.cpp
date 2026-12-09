// Rewriting helpers shared by the passes that create CKKS operations.

#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

// The result of rescaling `source` with the current result type `current`:
// the next chain basis while unassigned, the chain divisor between adjacent
// chain bases, and otherwise the current target basis and scale.
static CiphertextType rescaled(CiphertextType source,
                               CiphertextType current,
                               const Parameters& parameters) {
  if (source.getPrimeIds().empty()) return source;
  ChainAttr chain = parameters.chain;
  std::optional<int64_t> from = chain.level(source.getPrimeIds());
  bool targeted = !current.getPrimeIds().empty() &&
                  current.getPrimeIds() != source.getPrimeIds();
  std::optional<int64_t> to =
      targeted ? chain.level(current.getPrimeIds())
               : (from && *from > 0 ? std::optional(*from - 1) : std::nullopt);
  if (from && to && *to == *from - 1) return rescaledType(source, chain, *to);
  return targeted ? source.withBasis(current.getPrimeIds(), current.getScale())
                  : source;
}

// Result types of the operations whose type names their target basis.
static std::optional<Type> retargeted(Operation* op) {
  auto result = [&] {
    return cast<CiphertextType>(op->getResult(0).getType());
  };
  auto source = [&] {
    return cast<CiphertextType>(op->getOperand(0).getType());
  };
  if (isa<RescaleOp>(op)) return rescaled(source(), result(), parametersOf(op));
  if (isa<ModSwitchOp>(op)) {
    CiphertextType from = source(), to = result();
    if (!from.getPrimeIds().empty() &&
        isSubbasis(from.getPrimeIds(), to.getPrimeIds()))
      return from.withBasis(to.getPrimeIds(), from.getScale());
    return from.withBasis(to.getPrimeIds(), to.getScale());
  }
  if (isa<ModulusRaiseOp, EncapsulatedModulusRaiseOp>(op))
    return CiphertextType::get(result().getPrimeIds(),
                               source().getScale(),
                               Domain::coefficient,
                               Residues::standard,
                               2,
                               source().getModulusBasis(),
                               source().getBatchShape());
  auto keySwitched = [&](CiphertextType from, bool rescale, Domain domain) {
    CiphertextType to =
        rescale ? rescaled(from, result(), parametersOf(op)) : from;
    return CiphertextType::get(
        to.getPrimeIds(),
        to.getScale(),
        domain,
        domain == Domain::ntt ? Residues::montgomery : Residues::standard,
        2,
        from.getModulusBasis(),
        from.getBatchShape());
  };
  if (auto relinearize = dyn_cast<RelinearizeOp>(op))
    return keySwitched(source(),
                       relinearize.getRescale(),
                       relinearize.getOutputDomain() == "ntt"
                           ? Domain::ntt
                           : Domain::coefficient);
  if (auto sum = dyn_cast<RotationSumOp>(op))
    return keySwitched(ciphertextType(sum.getSources()[0]),
                       sum.getRescale(),
                       Domain::coefficient);
  return std::nullopt;
}

bool fhelium::reinferResultTypes(Operation* op) {
  if (std::optional<Type> type = retargeted(op)) {
    if (op->getResult(0).getType() == *type) return false;
    op->getResult(0).setType(*type);
    return true;
  }
  auto inferring = dyn_cast<InferTypeOpInterface>(op);
  if (!inferring) return false;
  SmallVector<Type, 1> types;
  if (failed(inferring.inferReturnTypes(op->getContext(),
                                        op->getLoc(),
                                        op->getOperands(),
                                        op->getRawDictionaryAttrs(),
                                        op->getPropertiesStorage(),
                                        op->getRegions(),
                                        types)))
    return false;
  bool changed = false;
  for (auto [result, type] : llvm::zip(op->getResults(), types)) {
    if (result.getType() == type) continue;
    result.setType(type);
    changed = true;
  }
  return changed;
}

void fhelium::updateSignature(func::FuncOp function) {
  Block& body = function.getBody().front();
  auto terminator = cast<func::ReturnOp>(body.getTerminator());
  function.setType(FunctionType::get(function.getContext(),
                                     body.getArgumentTypes(),
                                     terminator.getOperandTypes()));
}

CiphertextType fhelium::ckks::ciphertextType(Value value) {
  return dyn_cast<CiphertextType>(value.getType());
}

bool fhelium::ckks::defaultKeySwitch(Operation* op) {
  auto named = [&](StringRef name, StringRef value) {
    auto attr = op->getAttrOfType<StringAttr>(name);
    return !attr || attr.getValue() == value;
  };
  return named("output_domain", "coefficient") &&
         named("moddown_rounding", "nearest") &&
         named("basis_conversion", "exact");
}

static std::string rotationSymbol(int64_t step) {
  return "rotation_key_" + std::to_string(step);
}

Value Materials::key(StringRef symbol, StringRef role) {
  Value& found = keys[symbol];
  if (!found) {
    for (auto material : function.getOps<MaterialOp>())
      if (material.getSymbol() == symbol) found = material.getResult();
  }
  if (!found) {
    OpBuilder builder(function.getContext());
    builder.setInsertionPointToStart(&function.getBody().front());
    found =
        builder.create<MaterialOp>(function.getLoc(),
                                   KeyType::get(function.getContext(), role),
                                   builder.getStringAttr(symbol));
  }
  return found;
}

Value Materials::relinearization() {
  return key("relinearization_key", "relinearization");
}

Value Materials::rotation(int64_t step) {
  return key(rotationSymbol(step), "rotation");
}

int64_t fhelium::ckks::valueBytes(Type type,
                                  int64_t residueBytes,
                                  const Parameters& parameters) {
  int64_t ringDimension = parameters.ringDimension();
  auto rows = [&](ArrayRef<int64_t> ids, ModulusBasis basis) {
    return parameters.rows(ids, basis);
  };
  auto items = [](ArrayRef<int64_t> shape) {
    int64_t count = 1;
    for (int64_t extent : shape) count *= extent;
    return count;
  };
  if (auto c = dyn_cast<CiphertextType>(type))
    return c.getComponents() * rows(c.getPrimeIds(), c.getModulusBasis()) *
           items(c.getBatchShape()) * ringDimension * residueBytes;
  if (auto p = dyn_cast<PlaintextType>(type)) {
    if (p.getEncoding() == Encoding::integer_coefficients) return 0;
    return rows(p.getPrimeIds(), p.getModulusBasis()) *
           items(p.getBatchShape()) * ringDimension * residueBytes;
  }
  if (auto p = dyn_cast<CompressedPlaintextType>(type))
    return rows(p.getPrimeIds(), p.getModulusBasis()) *
           items(p.getBatchShape()) * p.getUniqueCount() * residueBytes;
  if (auto key = dyn_cast<KeyType>(type))
    return 2 * key.getDigitCount() *
           static_cast<int64_t>(key.getPrimeIds().size()) * ringDimension *
           residueBytes;
  return 0;
}

int64_t fhelium::ckks::deviceMemoryLimit(Operation* op,
                                         double defaultFraction) {
  auto module = dyn_cast<ModuleOp>(op);
  if (!module) module = op->getParentOfType<ModuleOp>();
  if (!module) return 0;
  auto requirement =
      module->getAttrOfType<DictionaryAttr>("fhelium.requirement");
  if (requirement) {
    if (auto bytes = requirement.getAs<IntegerAttr>("device_memory"))
      return bytes.getInt();
    if (auto fraction = requirement.getAs<FloatAttr>("device_memory"))
      defaultFraction = fraction.getValueAsDouble();
  }
  auto target =
      module->getAttrOfType<DictionaryAttr>("dlti.target_system_spec");
  auto memory =
      target ? target.getAs<DictionaryAttr>("device") : DictionaryAttr{};
  auto capacity =
      memory ? memory.getAs<IntegerAttr>("capacity_bytes") : IntegerAttr{};
  return capacity ? static_cast<int64_t>(capacity.getInt() * defaultFraction)
                  : 0;
}

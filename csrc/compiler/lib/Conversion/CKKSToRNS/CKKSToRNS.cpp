// Lower CKKS arithmetic and representation transitions to RNS and NTT
// operations whose tables are described by the modulus chain.

#include "fhelium-compiler/Conversion/CKKSToRNS/CKKSToRNS.h"

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"
#include "fhelium-compiler/Dialect/NTT/IR/NTTDialect.h"
#include "fhelium-compiler/Dialect/RNS/IR/RNSDialect.h"

#include <cmath>
#include <cstdlib>
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_LOWERCKKSTORNS
#include "fhelium-compiler/Conversion/Passes.h.inc"
}  // namespace fhelium

using namespace mlir;
using namespace fhelium;
using namespace fhelium::ckks;

namespace {

struct ValueFacts {
  ChainAttr chain;
  int64_t depth;
  ModulusBasis basis;
  Domain domain;
  Residues residues;
  int64_t components;
};

ValueFacts facts(Type type) {
  if (auto c = dyn_cast<CiphertextType>(type))
    return {c.getChain(),
            c.getDepth(),
            c.getModulusBasis(),
            c.getDomain(),
            c.getResidues(),
            c.getComponents()};
  if (auto p = dyn_cast<PlaintextType>(type))
    return {p.getChain(),
            p.getDepth(),
            p.getModulusBasis(),
            p.getDomain(),
            p.getResidues(),
            1};
  auto p = cast<CompressedPlaintextType>(type);
  return {p.getChain(),
          p.getDepth(),
          p.getModulusBasis(),
          p.getDomain(),
          p.getResidues(),
          1};
}

SmallVector<int64_t> primeIds(ChainAttr chain,
                              int64_t depth,
                              ModulusBasis basis) {
  SmallVector<int64_t> ids(chain.primeIds(depth));
  if (basis == ModulusBasis::QP) {
    int64_t q = chain.getQModuli().size();
    for (int64_t i = 0; i < chain.getPCount(); ++i) ids.push_back(q + i);
  }
  return ids;
}

class Lowering {
 public:
  Lowering(func::FuncOp function, bool keySwitches)
      : keySwitches(keySwitches),
        function(function),
        context(function.getContext()),
        builder(function.getContext()) {}

  int64_t tableCount() const { return tables.size(); }

  // One table value per description at the function entry.
  Value table(ChainAttr chain, NamedAttrList fields) {
    fields.set("chain", chain);
    DictionaryAttr description = fields.getDictionary(context);
    Value& found = tables[description];
    if (!found) {
      OpBuilder entry(context);
      entry.setInsertionPointToStart(&function.getBody().front());
      found = entry.create<rns::TableOp>(
          function.getLoc(), rns::TableType::get(context), description);
    }
    return found;
  }

  Value parameters(ChainAttr chain, ArrayRef<int64_t> ids) {
    NamedAttrList fields;
    fields.set("kind", builder.getStringAttr("rns_parameters"));
    fields.set("prime_ids", builder.getDenseI64ArrayAttr(ids));
    return table(chain, fields);
  }

  Value parametersOf(Type type) {
    ValueFacts f = facts(type);
    return parameters(f.chain, primeIds(f.chain, f.depth, f.basis));
  }

  template <typename OpT>
  Value create(Operation* at,
               Type result,
               ValueRange inputs,
               ArrayRef<NamedAttribute> attributes = {}) {
    builder.setInsertionPoint(at);
    auto op = builder.create<OpT>(at->getLoc(), result, inputs);
    for (NamedAttribute attribute : attributes)
      op->setAttr(attribute.getName(), attribute.getValue());
    return op.getResult();
  }

  // add/subtract of equal component counts, else componentwise with
  // pass-through of the components only one operand has.
  template <typename OpT>
  Value linear(Operation* op, Value lhs, Value rhs) {
    Type result = op->getResult(0).getType();
    Value parameters = parametersOf(result);
    int64_t lc = facts(lhs.getType()).components;
    int64_t rc = facts(rhs.getType()).components;
    if (lc == rc) return create<OpT>(op, result, {lhs, rhs, parameters});
    // Component j of the result has the result's broadcast batch shape; a
    // component present in one operand only keeps that operand's batch
    // until it is repeated.
    auto polynomial = cast<CiphertextType>(result).withComponents(1);
    SmallVector<Value> components;
    for (int64_t j = 0; j < std::max(lc, rc); ++j) {
      SmallVector<Value> terms;
      for (auto [value, count] : {std::pair(lhs, lc), std::pair(rhs, rc)})
        if (j < count)
          terms.push_back(create<rns::ExtractComponentOp>(
              op,
              cast<CiphertextType>(value.getType()).withComponents(1),
              {value},
              {builder.getNamedAttr("component",
                                    builder.getI64IntegerAttr(j))}));
      components.push_back(
          terms.size() == 2
              ? create<OpT>(op, polynomial, {terms[0], terms[1], parameters})
              : terms[0]);
    }
    return components.size() == 3
               ? create<rns::PackThreeComponentsOp>(op, result, components)
               : create<rns::PackTwoComponentsOp>(op, result, components);
  }

  // Forward and inverse transforms read the operand tables of the NTT
  // context for the operand's prime ids.
  Value transform(Operation* op, Value source, bool forward) {
    Type result = op->getResult(0).getType();
    ValueFacts in = facts(source.getType());
    ValueFacts out = facts(result);
    NamedAttrList fields;
    fields.set("kind", builder.getStringAttr("ntt_operands"));
    fields.set(
        "prime_ids",
        builder.getDenseI64ArrayAttr(primeIds(in.chain, in.depth, in.basis)));
    fields.set("direction",
               builder.getStringAttr(forward ? "forward" : "inverse"));
    SmallVector<Value> inputs{source, table(in.chain, fields)};
    if (forward)
      return in.residues == Residues::standard
                 ? create<ntt::CoefficientStandardToNttMontgomeryOp>(
                       op, result, inputs)
                 : create<ntt::CoefficientMontgomeryToNttMontgomeryOp>(
                       op, result, inputs);
    return out.residues == Residues::standard
               ? create<ntt::NttMontgomeryToCoefficientStandardOp>(
                     op, result, inputs)
               : create<ntt::NttMontgomeryToCoefficientMontgomeryOp>(
                     op, result, inputs);
  }

  // Rescale from the basis at depth d to the basis at d + 1 reads the
  // rational rescale tables of the two bases.
  Value rescale(Operation* op, Value source, StringRef rounding) {
    return rescale(op, source, rounding, facts(source.getType()).depth + 1);
  }

  // Rescale from the source basis to the basis of `target`.
  Value rescale(Operation* op,
                Value source,
                StringRef rounding,
                int64_t target) {
    Type result = op->getResult(0).getType();
    ValueFacts in = facts(source.getType());
    StringRef domain = in.domain == Domain::ntt ? "ntt" : "coefficient";
    auto source_ids =
        builder.getDenseI64ArrayAttr(primeIds(in.chain, in.depth, in.basis));
    auto target_ids =
        builder.getDenseI64ArrayAttr(primeIds(in.chain, target, in.basis));
    NamedAttrList fields;
    fields.set("kind", builder.getStringAttr("rescale_operands"));
    fields.set("source_prime_ids", source_ids);
    fields.set("target_prime_ids", target_ids);
    fields.set("rounding", builder.getStringAttr(rounding));
    fields.set("input_domain", builder.getStringAttr(domain));
    return create<rns::RescaleOp>(
        op,
        result,
        {source, table(in.chain, fields)},
        {builder.getNamedAttr("source_prime_ids", source_ids),
         builder.getNamedAttr("target_prime_ids", target_ids),
         builder.getNamedAttr("rounding", builder.getStringAttr(rounding)),
         builder.getNamedAttr("input_domain", builder.getStringAttr(domain))});
  }

  // Terms: the ciphertexts, then the plaintexts. One plaintext for more than
  // one product is stacked along its leading batch axis or, as a material
  // with `members`, a table of separately stored items.
  FailureOr<Value> weightedSum(SumPlaintextProductsOp sum) {
    Operation* op = sum.getOperation();
    Type result = sum.getResult().getType();
    SmallVector<Value> inputs(sum.getCiphertexts());
    int64_t terms = inputs.size();
    SmallVector<Attribute> layouts;
    bool compressed = false;
    for (Value plaintext : sum.getPlaintexts()) {
      inputs.push_back(plaintext);
      auto type = dyn_cast<CompressedPlaintextType>(plaintext.getType());
      if (!type) {
        layouts.push_back(builder.getStringAttr("dense"));
        continue;
      }
      compressed = true;
      layouts.push_back(
          builder.getStringAttr(stringifyCompressionLayout(type.getLayout())));
    }
    inputs.push_back(parametersOf(result));
    SmallVector<NamedAttribute> attributes{
        builder.getNamedAttr("term_count", builder.getI64IntegerAttr(terms))};
    if (compressed)
      attributes.push_back(builder.getNamedAttr("plaintext_layouts",
                                                builder.getArrayAttr(layouts)));
    int64_t groups = 1;
    if (auto count = sum.getGroupCountAttr()) {
      groups = count.getInt();
      attributes.push_back(builder.getNamedAttr("group_count", count));
    }
    if (static_cast<int64_t>(sum.getPlaintexts().size()) != terms * groups) {
      Value plaintext = sum.getPlaintexts()[0];
      auto material = plaintext.getDefiningOp<MaterialOp>();
      bool table = material && material->hasAttr("members");
      attributes.push_back(builder.getNamedAttr(
          "plaintext_form",
          builder.getStringAttr(table ? "table" : "stacked")));
      if (table) {
        // The table holds addresses only; the item extent and batch size
        // come from the type.
        int64_t batch = 1;
        for (int64_t extent : batchOf(plaintext.getType()).drop_front())
          batch *= extent;
        attributes.push_back(builder.getNamedAttr(
            "plaintext_batch", builder.getI64IntegerAttr(batch)));
        if (auto type = dyn_cast<CompressedPlaintextType>(plaintext.getType()))
          attributes.push_back(builder.getNamedAttr(
              "plaintext_extent",
              builder.getI64IntegerAttr(type.getUniqueCount())));
      }
    }
    if (auto chunk = sum.getTermChunkSizeAttr())
      attributes.push_back(builder.getNamedAttr("term_chunk_size", chunk));
    if (auto implementation = sum.getImplementationAttr())
      attributes.push_back(
          builder.getNamedAttr("implementation", implementation));
    if (sum.getGroupCountAttr())
      return create<rns::MontgomeryWeightedSumsOp>(
          op, result, inputs, attributes);
    return create<rns::MontgomeryWeightedSumOp>(op, result, inputs, attributes);
  }

  // Key-switch tables of one key layout at one depth: `part` selects the
  // table group (digit lifts, transforms, quotient tables).
  Value keySwitchTable(ChainAttr chain,
                       int64_t depth,
                       KeyType key,
                       StringRef part,
                       Operation* op,
                       int64_t digit = -1) {
    NamedAttrList fields;
    fields.set("kind", builder.getStringAttr("key_switch"));
    fields.set("part", builder.getStringAttr(part));
    fields.set("depth", builder.getI64IntegerAttr(depth));
    fields.set("key_prime_ids",
               builder.getDenseI64ArrayAttr(key.getPrimeIds()));
    fields.set("digit_offsets",
               builder.getDenseI64ArrayAttr(key.getDigitOffsets()));
    fields.set("digit_ids", builder.getDenseI64ArrayAttr(key.getDigitIds()));
    for (StringRef name :
         {"moddown_rounding", "basis_conversion", "rescale_rounding"})
      if (Attribute value = op->getAttr(name)) fields.set(name, value);
    if (auto relinearize = dyn_cast<RelinearizeOp>(op)) {
      fields.set("rescale", builder.getBoolAttr(relinearize.getRescale()));
      fields.set("output_domain", relinearize.getOutputDomainAttr());
    }
    if (auto sum = dyn_cast<RotationSumOp>(op)) {
      // The joint quotient of a rotation sum rounds both divisions alike.
      fields.set("rescale", builder.getBoolAttr(sum.getRescale()));
      fields.set("rescale_rounding", sum.getModdownRoundingAttr());
    }
    if (digit >= 0) fields.set("digit", builder.getI64IntegerAttr(digit));
    return table(chain, fields);
  }

  CiphertextType polynomial(CiphertextType like,
                            ModulusBasis basis,
                            Domain domain,
                            Residues residues,
                            int64_t components) {
    return CiphertextType::get(context,
                               like.getChain(),
                               like.getDepth(),
                               like.getScale(),
                               domain,
                               residues,
                               components,
                               basis,
                               like.getBatchShape());
  }

  Value extract(Operation* op, Value value, int64_t component) {
    auto type = cast<CiphertextType>(value.getType()).withComponents(1);
    return create<rns::ExtractComponentOp>(
        op,
        type,
        {value},
        {builder.getNamedAttr("component",
                              builder.getI64IntegerAttr(component))});
  }

  // sum_j NTT(ModUp(digit_j(source))) * key_j over QP, in NTT/Montgomery.
  // `reuse`, when present, is the NTT/Montgomery Q polynomial whose inverse
  // transform is `source`. A lift reproduces the digit's own residues on its
  // source rows, so the forward transform takes those rows from `reuse`
  // and the CRT lift leaves them unwritten.
  Value keyProducts(Operation* op,
                    Value source,
                    Value keyValue,
                    StringRef role,
                    Value reuse = Value()) {
    auto type = cast<CiphertextType>(source.getType());
    auto key = cast<KeyType>(keyValue.getType());
    ChainAttr chain = type.getChain();
    int64_t depth = type.getDepth();
    ArrayRef<int64_t> active = chain.primeIds(depth);
    auto lifted = polynomial(
        type, ModulusBasis::QP, Domain::coefficient, Residues::montgomery, 1);
    auto transformed = polynomial(
        type, ModulusBasis::QP, Domain::ntt, Residues::montgomery, 1);
    auto pair = polynomial(
        type, ModulusBasis::QP, Domain::ntt, Residues::montgomery, 2);
    Value qp = keySwitchTable(chain, depth, key, "qp_parameters", op);
    Value forward = keySwitchTable(chain, depth, key, "qp_forward", op);
    Value accumulator;
    int64_t index = 0;
    bool exact = conversionOf(op) == "exact";
    for (int64_t digit = 0; digit < key.getDigitCount(); ++digit) {
      if (llvm::none_of(key.digitPrimeIds(digit), [&](int64_t id) {
            return llvm::is_contained(active, id);
          }))
        continue;
      auto [start, count] = digitRows(active, key.digitPrimeIds(digit));
      bool reused = reuse && count > 0;
      for (int64_t i = 0; reused && i < count; ++i)
        reused =
            llvm::is_contained(key.digitPrimeIds(digit), active[start + i]);
      Value up;
      if (exact) {
        up = create<rns::HybridModUpDigitOp>(
            op,
            lifted,
            {source, keySwitchTable(chain, depth, key, "digit", op, index)},
            {builder.getNamedAttr("digit_index",
                                  builder.getI64IntegerAttr(index))});
      } else {
        // The digit's active rows, consecutive in the Q basis, extended by
        // the approximate CRT conversion.
        SmallVector<NamedAttribute> fields{
            builder.getNamedAttr("digit_index",
                                 builder.getI64IntegerAttr(index)),
            builder.getNamedAttr("start", builder.getI64IntegerAttr(start)),
            builder.getNamedAttr("count", builder.getI64IntegerAttr(count))};
        if (reused)
          fields.push_back(builder.getNamedAttr("skip_source_rows",
                                                builder.getBoolAttr(true)));
        up = create<rns::CrtModUpDigitOp>(
            op,
            lifted,
            {source, keySwitchTable(chain, depth, key, "digit_crt", op, index)},
            fields);
      }
      Value ntt =
          reused ? create<ntt::CoefficientMontgomeryToNttMontgomeryOp>(
                       op,
                       transformed,
                       {up, reuse, forward},
                       {builder.getNamedAttr("reuse_start",
                                             builder.getI64IntegerAttr(start)),
                        builder.getNamedAttr("reuse_count",
                                             builder.getI64IntegerAttr(count))})
                 : create<ntt::CoefficientMontgomeryToNttMontgomeryOp>(
                       op, transformed, {up, forward});
      Value product = create<rns::KeySwitchDigitProductOp>(
          op,
          pair,
          {ntt, keyValue, qp},
          {builder.getNamedAttr("key_digit_index",
                                builder.getI64IntegerAttr(digit)),
           builder.getNamedAttr("key_role", builder.getStringAttr(role))});
      accumulator = accumulator ? create<rns::AddMontgomeryLazyOp>(
                                      op, pair, {accumulator, product, qp})
                                : product;
      ++index;
    }
    return accumulator;
  }

  // Whether the key rows of the Q basis at `depth` are consecutive, so that
  // generated key products read them as one slice. Other key switches stay
  // whole: their native implementation streams the key rows it selects.
  static bool contiguousKeyRows(ChainAttr chain, int64_t depth, KeyType key) {
    ArrayRef<int64_t> rows = key.getPrimeIds();
    int64_t previous = -1;
    for (int64_t id : chain.primeIds(depth)) {
      const int64_t* found = llvm::find(rows, id);
      if (found == rows.end()) return false;
      int64_t row = found - rows.begin();
      if (previous >= 0 && row != previous + 1) return false;
      previous = row;
    }
    return true;
  }

  static StringRef conversionOf(Operation* op) {
    auto method = op->getAttrOfType<StringAttr>("basis_conversion");
    return method ? method.getValue() : StringRef("exact");
  }

  // Position and count of a digit's active primes in the active Q basis.
  static std::pair<int64_t, int64_t> digitRows(ArrayRef<int64_t> active,
                                               ArrayRef<int64_t> digit) {
    int64_t start = -1, count = 0;
    for (auto [position, id] : llvm::enumerate(active))
      if (llvm::is_contained(digit, id)) {
        if (start < 0) start = position;
        ++count;
      }
    return {start, count};
  }

  // Whether every digit's active primes are consecutive in the active Q
  // basis, as a CRT digit lift reads them.
  static bool consecutiveDigits(ArrayRef<int64_t> active, KeyType key) {
    for (int64_t digit = 0; digit < key.getDigitCount(); ++digit) {
      auto [start, count] = digitRows(active, key.digitPrimeIds(digit));
      for (int64_t i = 0; i < count; ++i)
        if (!llvm::is_contained(key.digitPrimeIds(digit), active[start + i]))
          return false;
    }
    return true;
  }

  // Rotation of a coefficient-domain ciphertext: automorphism, key switch
  // of c1, c0 + quotient; an NTT output transforms the packed result.
  NamedAttribute layoutOf(CompressedPlaintextType type) {
    return builder.getNamedAttr(
        "compression_layout",
        builder.getStringAttr(stringifyCompressionLayout(type.getLayout())));
  }

  // floor/nearest (v / P) on Q for the coefficient/standard result of the
  // key product sum.
  Value quotient(Operation* op,
                 CiphertextType type,
                 KeyType key,
                 Value sum,
                 StringRef rounding) {
    ChainAttr chain = type.getChain();
    auto qpPair = polynomial(
        type, ModulusBasis::QP, Domain::coefficient, Residues::standard, 2);
    Value coefficient = create<ntt::NttMontgomeryToCoefficientStandardOp>(
        op,
        qpPair,
        {sum, keySwitchTable(chain, type.getDepth(), key, "qp_inverse", op)});
    return create<rns::ModDownQpToQOp>(
        op,
        polynomial(
            type, ModulusBasis::Q, Domain::coefficient, Residues::standard, 2),
        {coefficient,
         keySwitchTable(chain, type.getDepth(), key, "moddown", op)},
        {builder.getNamedAttr("rounding", builder.getStringAttr(rounding)),
         builder.getNamedAttr("basis_conversion",
                              builder.getStringAttr(conversionOf(op)))});
  }

  // The quotient in NTT/Montgomery Q residues, with `c0` (coefficient,
  // standard) added to component zero when present.
  Value nttQuotient(Operation* op,
                    CiphertextType type,
                    KeyType key,
                    Value sum,
                    Value c0,
                    StringRef rounding) {
    SmallVector<Value> operands{sum};
    if (c0) operands.push_back(c0);
    operands.push_back(keySwitchTable(
        type.getChain(), type.getDepth(), key, "moddown_ntt", op));
    return create<rns::ModDownNttQpToQOp>(
        op,
        polynomial(type, ModulusBasis::Q, Domain::ntt, Residues::montgomery, 2),
        operands,
        {builder.getNamedAttr("rounding", builder.getStringAttr(rounding)),
         builder.getNamedAttr("basis_conversion",
                              builder.getStringAttr(conversionOf(op)))});
  }

  bool lowerableKeySwitch(Operation* op, CiphertextType type, KeyType key) {
    return !key.getPrimeIds().empty() &&
           contiguousKeyRows(type.getChain(), type.getDepth(), key) &&
           (conversionOf(op) == "exact" ||
            consecutiveDigits(type.getChain().primeIds(type.getDepth()), key));
  }

  // Conjugation of a coefficient-domain ciphertext: X -> X^(2N-1), key
  // switch of c1; an NTT result folds c0 into the NTT quotient.
  FailureOr<Value> conjugate(ConjugateOp conjugation) {
    Operation* op = conjugation.getOperation();
    auto type = cast<CiphertextType>(conjugation.getSource().getType());
    auto key = cast<KeyType>(conjugation.getKey().getType());
    if (type.getDomain() != Domain::coefficient ||
        !lowerableKeySwitch(op, type, key))
      return Value();
    ChainAttr chain = type.getChain();
    NamedAttrList fields;
    fields.set("kind", builder.getStringAttr("galois"));
    fields.set("conjugate", builder.getBoolAttr(true));
    Value q = parametersOf(type);
    Value conjugated = create<rns::CoefficientAutomorphismOp>(
        op, type, {conjugation.getSource(), q, table(chain, fields)});
    Value d0 = extract(op, conjugated, 0);
    Value d1 = extract(op, conjugated, 1);
    Value sum = keyProducts(op, d1, conjugation.getKey(), "conjugation");
    StringRef rounding = conjugation.getModdownRounding();
    if (conjugation.getOutputDomain() == "ntt")
      return nttQuotient(op, type, key, sum, d0, rounding);
    Value correction = quotient(op, type, key, sum, rounding);
    Value r0 = create<rns::AddStandardOp>(
        op, d0.getType(), {d0, extract(op, correction, 0), q});
    return create<rns::PackTwoComponentsOp>(
        op, type, {r0, extract(op, correction, 1)});
  }

  FailureOr<Value> rotate(RotateOp rotation) {
    Operation* op = rotation.getOperation();
    auto type = cast<CiphertextType>(rotation.getSource().getType());
    auto rotationKey = cast<KeyType>(rotation.getKey().getType());
    if (type.getDomain() != Domain::coefficient ||
        !lowerableKeySwitch(op, type, rotationKey))
      return Value();
    ChainAttr chain = type.getChain();
    NamedAttrList fields;
    fields.set("kind", builder.getStringAttr("galois"));
    fields.set("step", rotation.getStepAttr());
    Value galois = table(chain, fields);
    Value q = parametersOf(type);
    Value rotated = create<rns::CoefficientAutomorphismOp>(
        op, type, {rotation.getSource(), q, galois});
    Value d0 = extract(op, rotated, 0);
    Value d1 = extract(op, rotated, 1);
    Value sum = keyProducts(op, d1, rotation.getKey(), "rotation");
    Value correction =
        quotient(op, type, rotationKey, sum, rotation.getModdownRounding());
    Value c0 = extract(op, correction, 0);
    Value c1 = extract(op, correction, 1);
    Value r0 = create<rns::AddStandardOp>(op, c0.getType(), {d0, c0, q});
    Value packed = create<rns::PackTwoComponentsOp>(op, type, {r0, c1});
    if (rotation.getOutputDomain() != "ntt") return packed;
    NamedAttrList forward;
    forward.set("kind", builder.getStringAttr("ntt_operands"));
    forward.set("prime_ids",
                builder.getDenseI64ArrayAttr(chain.primeIds(type.getDepth())));
    forward.set("direction", builder.getStringAttr("forward"));
    return create<ntt::CoefficientStandardToNttMontgomeryOp>(
        op, rotation.getResult().getType(), {packed, table(chain, forward)});
  }

  // Sum of rotations with one rounded quotient. A rotated term contributes
  // c0 of its automorphism and the key products of c1; an unrotated term
  // contributes both components. The quotient by P, and with rescale by the
  // next Q group, is taken once over the summed products.
  FailureOr<Value> rotationSum(RotationSumOp sum) {
    Operation* op = sum.getOperation();
    auto type = cast<CiphertextType>(sum.getSources()[0].getType());
    if (sum.getKeys().empty()) return Value();
    ChainAttr chain = type.getChain();
    int64_t depth = type.getDepth();
    bool ntt = type.getDomain() == Domain::ntt;
    Value q = parametersOf(type);
    auto one = type.withComponents(1);
    auto add = [&](Value lhs, Value rhs) -> Value {
      if (!lhs) return rhs;
      return ntt ? create<rns::AddMontgomeryLazyOp>(op, one, {lhs, rhs, q})
                 : create<rns::AddStandardOp>(op, one, {lhs, rhs, q});
    };
    KeyType layout = cast<KeyType>(sum.getKeys()[0].getType());
    if (conversionOf(op) != "exact" &&
        !consecutiveDigits(chain.primeIds(depth), layout))
      return Value();
    Value products, ordinary0, ordinary1;
    auto keys = sum.getKeys().begin();
    for (auto [source, step] :
         llvm::zip_equal(sum.getSources(), sum.getSteps())) {
      if (!step) {
        ordinary0 = add(ordinary0, extract(op, source, 0));
        ordinary1 = add(ordinary1, extract(op, source, 1));
        continue;
      }
      Value keyValue = *keys++;
      auto key = cast<KeyType>(keyValue.getType());
      NamedAttrList fields;
      fields.set("kind", builder.getStringAttr("galois"));
      fields.set("step", builder.getI64IntegerAttr(step));
      Value c0, c1, reuse;
      if (ntt) {
        fields.set("domain", builder.getStringAttr("ntt"));
        Value galois = table(chain, fields);
        Value rotated = create<ntt::AutomorphismOp>(op, type, {source, galois});
        c0 = extract(op, rotated, 0);
        // The rotated second component alone, as the key products reuse it.
        reuse = create<ntt::AutomorphismOp>(
            op, type.withComponents(1), {extract(op, source, 1), galois});
        c1 = create<ntt::NttMontgomeryToCoefficientStandardOp>(
            op,
            polynomial(type,
                       ModulusBasis::Q,
                       Domain::coefficient,
                       Residues::standard,
                       1),
            {extract(op, rotated, 1),
             keySwitchTable(chain, depth, key, "q_inverse", op)});
      } else {
        Value rotated = create<rns::CoefficientAutomorphismOp>(
            op, type, {source, q, table(chain, fields)});
        c0 = extract(op, rotated, 0);
        c1 = extract(op, rotated, 1);
      }
      ordinary0 = add(ordinary0, c0);
      Value product = keyProducts(op, c1, keyValue, "rotation", reuse);
      products =
          products
              ? create<rns::AddMontgomeryLazyOp>(
                    op,
                    product.getType(),
                    {products,
                     product,
                     keySwitchTable(chain, depth, key, "qp_parameters", op)})
              : product;
    }
    // Without unrotated terms the second ordinary component is zero.
    if (!ordinary1)
      ordinary1 =
          create<rns::SubtractStandardOp>(op, one, {ordinary0, ordinary0, q});
    Value ordinary =
        create<rns::PackTwoComponentsOp>(op, type, {ordinary0, ordinary1});
    auto nttPair =
        polynomial(type, ModulusBasis::Q, Domain::ntt, Residues::montgomery, 2);
    if (!ntt) {
      NamedAttrList forward;
      forward.set("kind", builder.getStringAttr("ntt_operands"));
      forward.set("prime_ids",
                  builder.getDenseI64ArrayAttr(chain.primeIds(depth)));
      forward.set("direction", builder.getStringAttr("forward"));
      ordinary = create<ntt::CoefficientStandardToNttMontgomeryOp>(
          op, nttPair, {ordinary, table(chain, forward)});
    }
    StringRef rounding = sum.getModdownRounding();
    if (sum.getRescale())
      return create<rns::ModDownAddRescaleOp>(
          op,
          sum.getResult().getType(),
          {products,
           ordinary,
           keySwitchTable(chain, depth, layout, "joint", op)},
          {builder.getNamedAttr("output_domain",
                                builder.getStringAttr("coefficient")),
           builder.getNamedAttr("moddown_rounding",
                                builder.getStringAttr(rounding)),
           builder.getNamedAttr("rescale_rounding",
                                builder.getStringAttr(rounding)),
           builder.getNamedAttr("basis_conversion",
                                builder.getStringAttr(conversionOf(op)))});
    // P a over QP with zero P rows, added to the products before the
    // quotient by P.
    auto qpPair = polynomial(
        type, ModulusBasis::QP, Domain::ntt, Residues::montgomery, 2);
    auto pad = builder.getI64IntegerAttr(chain.getPCount());
    Value padded = create<rns::ScaleAndPadRowsOp>(
        op,
        qpPair,
        {ordinary, keySwitchTable(chain, depth, layout, "sum_pad", op)},
        {builder.getNamedAttr("pad_rows", pad)});
    Value total = create<rns::AddMontgomeryLazyOp>(
        op,
        qpPair,
        {products,
         padded,
         keySwitchTable(chain, depth, layout, "qp_parameters", op)});
    Value coefficient = create<ntt::NttMontgomeryToCoefficientStandardOp>(
        op,
        polynomial(
            type, ModulusBasis::QP, Domain::coefficient, Residues::standard, 2),
        {total, keySwitchTable(chain, depth, layout, "qp_inverse", op)});
    return create<rns::RoundedTrailingQuotientOp>(
        op,
        sum.getResult().getType(),
        {coefficient, keySwitchTable(chain, depth, layout, "sum_quotient", op)},
        {builder.getNamedAttr("drop_count", pad),
         builder.getNamedAttr("rounding", builder.getStringAttr(rounding))});
  }

  // Relinearization with rescale of an NTT CT3: key switch of d2, then the
  // joint quotient by P and the dropped Q group.
  FailureOr<Value> relinearize(RelinearizeOp relinearization) {
    Operation* op = relinearization.getOperation();
    auto type = cast<CiphertextType>(relinearization.getSource().getType());
    auto key = cast<KeyType>(relinearization.getKey().getType());
    if (type.getDomain() != Domain::ntt || !lowerableKeySwitch(op, type, key))
      return Value();
    ChainAttr chain = type.getChain();
    int64_t depth = type.getDepth();
    if (!relinearization.getRescale()) return relinearizeOnly(relinearization);
    Value d2 = extract(op, relinearization.getSource(), 2);
    Value coefficient = create<ntt::NttMontgomeryToCoefficientStandardOp>(
        op,
        polynomial(
            type, ModulusBasis::Q, Domain::coefficient, Residues::standard, 1),
        {d2, keySwitchTable(chain, depth, key, "q_inverse", op)});
    Value sum = keyProducts(
        op, coefficient, relinearization.getKey(), "relinearization", d2);
    return create<rns::ModDownAddRescaleOp>(
        op,
        relinearization.getResult().getType(),
        {sum,
         relinearization.getSource(),
         keySwitchTable(chain, depth, key, "joint", op)},
        {builder.getNamedAttr("output_domain",
                              relinearization.getOutputDomainAttr()),
         builder.getNamedAttr("moddown_rounding",
                              relinearization.getModdownRoundingAttr()),
         builder.getNamedAttr("rescale_rounding",
                              relinearization.getRescaleRoundingAttr()),
         builder.getNamedAttr("basis_conversion",
                              builder.getStringAttr(conversionOf(op)))});
  }

  // Relinearization of an NTT CT3 without rescale: key switch of d2; an NTT
  // result adds the NTT quotient to d0, d1, a coefficient result transforms
  // the CT3 first.
  Value relinearizeOnly(RelinearizeOp relinearization) {
    Operation* op = relinearization.getOperation();
    Value source = relinearization.getSource();
    auto type = cast<CiphertextType>(source.getType());
    auto key = cast<KeyType>(relinearization.getKey().getType());
    ChainAttr chain = type.getChain();
    int64_t depth = type.getDepth();
    StringRef rounding = relinearization.getModdownRounding();
    Value q = parametersOf(type);
    auto coefficientOne = polynomial(
        type, ModulusBasis::Q, Domain::coefficient, Residues::standard, 1);
    Value nttD2 = extract(op, source, 2);
    if (relinearization.getOutputDomain() == "ntt") {
      Value d2 = create<ntt::NttMontgomeryToCoefficientStandardOp>(
          op,
          coefficientOne,
          {nttD2, keySwitchTable(chain, depth, key, "q_inverse", op)});
      Value correction = nttQuotient(
          op,
          type,
          key,
          keyProducts(
              op, d2, relinearization.getKey(), "relinearization", nttD2),
          Value(),
          rounding);
      auto nttOne = polynomial(
          type, ModulusBasis::Q, Domain::ntt, Residues::montgomery, 1);
      Value r0 = create<rns::AddMontgomeryLazyOp>(
          op, nttOne, {extract(op, source, 0), extract(op, correction, 0), q});
      Value r1 = create<rns::AddMontgomeryLazyOp>(
          op, nttOne, {extract(op, source, 1), extract(op, correction, 1), q});
      return create<rns::PackTwoComponentsOp>(
          op, relinearization.getResult().getType(), {r0, r1});
    }
    Value coefficient = create<ntt::NttMontgomeryToCoefficientStandardOp>(
        op,
        polynomial(
            type, ModulusBasis::Q, Domain::coefficient, Residues::standard, 3),
        {source, keySwitchTable(chain, depth, key, "q_inverse", op)});
    Value correction = quotient(op,
                                type,
                                key,
                                keyProducts(op,
                                            extract(op, coefficient, 2),
                                            relinearization.getKey(),
                                            "relinearization",
                                            nttD2),
                                rounding);
    Value r0 = create<rns::AddStandardOp>(
        op,
        coefficientOne,
        {extract(op, coefficient, 0), extract(op, correction, 0), q});
    Value r1 = create<rns::AddStandardOp>(
        op,
        coefficientOne,
        {extract(op, coefficient, 1), extract(op, correction, 1), q});
    return create<rns::PackTwoComponentsOp>(
        op, relinearization.getResult().getType(), {r0, r1});
  }

  // Returns the replacement value, or null when the operation stays.
  FailureOr<Value> lower(Operation* op) {
    Type result =
        op->getNumResults() == 1 ? op->getResult(0).getType() : Type();
    if (auto add = dyn_cast<AddOp>(op))
      return linear<rns::AddStandardOp>(op, add.getLhs(), add.getRhs());
    if (auto sub = dyn_cast<SubtractOp>(op))
      return linear<rns::SubtractStandardOp>(op, sub.getLhs(), sub.getRhs());
    if (auto neg = dyn_cast<NegateOp>(op))
      return create<rns::NegateStandardOp>(
          op, result, {neg.getSource(), parametersOf(result)});
    if (auto mul = dyn_cast<MultiplyOp>(op))
      return create<rns::TensorProductOp>(
          op, result, {mul.getLhs(), mul.getRhs(), parametersOf(result)});
    if (auto mul = dyn_cast<MultiplyPlaintextOp>(op)) {
      SmallVector<Value> operands{
          mul.getCiphertext(), mul.getPlaintext(), parametersOf(result)};
      if (auto compressed =
              dyn_cast<CompressedPlaintextType>(mul.getPlaintext().getType()))
        return create<rns::MultiplyCompressedPlaintextOp>(
            op, result, operands, {layoutOf(compressed)});
      return create<rns::MultiplyPlaintextOp>(op, result, operands);
    }
    if (auto add = dyn_cast<AddPlaintextOp>(op)) {
      Domain domain = facts(add.getCiphertext().getType()).domain;
      SmallVector<Value> operands{
          add.getCiphertext(), add.getPlaintext(), parametersOf(result)};
      NamedAttribute polynomial = builder.getNamedAttr(
          "polynomial_domain",
          builder.getStringAttr(domain == Domain::ntt ? "ntt" : "coefficient"));
      if (auto compressed =
              dyn_cast<CompressedPlaintextType>(add.getPlaintext().getType()))
        return create<rns::AddCompressedPlaintextOp>(
            op, result, operands, {polynomial, layoutOf(compressed)});
      return create<rns::AddPlaintextOp>(op, result, operands, {polynomial});
    }
    if (auto to = dyn_cast<ToNttOp>(op))
      return transform(op, to.getSource(), true);
    if (auto from = dyn_cast<FromNttOp>(op))
      return transform(op, from.getSource(), false);
    if (auto scalar = dyn_cast<MultiplyIntegerScalarOp>(op)) {
      ValueFacts f = facts(result);
      NamedAttrList fields;
      fields.set("kind", builder.getStringAttr("integer_scalar"));
      fields.set(
          "prime_ids",
          builder.getDenseI64ArrayAttr(primeIds(f.chain, f.depth, f.basis)));
      fields.set("scalar", scalar.getScalarAttr());
      return create<rns::MultiplyIntegerScalarOp>(
          op,
          result,
          {scalar.getSource(), parametersOf(result), table(f.chain, fields)},
          {builder.getNamedAttr("scalar", scalar.getScalarAttr())});
    }
    if (auto mont = dyn_cast<ToMontgomeryOp>(op))
      return create<rns::StandardToMontgomeryOp>(
          op, result, {mont.getSource(), parametersOf(result)});
    if (auto standard = dyn_cast<ToStandardOp>(op))
      return create<rns::MontgomeryToStandardOp>(
          op, result, {standard.getSource(), parametersOf(result)});
    if (auto sum = dyn_cast<SumBatchOp>(op)) {
      // The Ciphertext payload [component, *batch, limb, N] holds batch axis
      // `dim` at data axis 1 + dim.
      int64_t batch = cast<CiphertextType>(sum.getSource().getType())
                          .getBatchShape()
                          .size();
      int64_t dim = sum.getDim() < 0 ? sum.getDim() + batch : sum.getDim();
      return create<rns::SumStandardBatchOp>(
          op,
          result,
          {sum.getSource(), parametersOf(result)},
          {builder.getNamedAttr("dim", builder.getI64IntegerAttr(1 + dim))});
    }
    if (auto res = dyn_cast<RescaleOp>(op))
      return rescale(op, res.getSource(), res.getRounding());
    if (auto sw = dyn_cast<ModSwitchOp>(op)) {
      ValueFacts in = facts(sw.getSource().getType());
      int64_t target = sw.getTargetDepth();
      if (!in.chain.isSubbasis(in.depth, target)) {
        if (target <= in.depth)
          return op->emitError(
              "mod_switch target_depth requires unavailable RNS rows");
        // Scale by c = round(Delta_t D / (Delta R)) and rescale once to B_t.
        NamedAttrList fields;
        fields.set("kind", builder.getStringAttr("integer_scalar"));
        fields.set("prime_ids",
                   builder.getDenseI64ArrayAttr(
                       primeIds(in.chain, in.depth, in.basis)));
        llvm::APInt multiplier = transitionMultiplier(
            in.chain,
            in.depth,
            target,
            cast<CiphertextType>(sw.getSource().getType()).getScaleValue(),
            in.chain.getScales()[target]);
        auto scalar = builder.getIntegerAttr(
            builder.getIntegerType(multiplier.getBitWidth()), multiplier);
        fields.set("scalar", scalar);
        Value scaled = create<rns::MultiplyIntegerScalarOp>(
            op,
            sw.getSource().getType(),
            {sw.getSource(),
             parametersOf(sw.getSource().getType()),
             table(in.chain, fields)},
            {builder.getNamedAttr("scalar", scalar)});
        return rescale(op, scaled, "nearest", target);
      }
      return create<rns::RestrictDepthOp>(
          op,
          result,
          {sw.getSource()},
          {builder.getNamedAttr(
              "target_depth", builder.getI64IntegerAttr(sw.getTargetDepth()))});
    }
    if (auto sum = dyn_cast<SumPlaintextProductsOp>(op))
      return weightedSum(sum);
    if (auto sum = dyn_cast<SumIntegerScalarProductsOp>(op)) {
      SmallVector<Value> inputs(sum.getCiphertexts());
      inputs.push_back(sum.getWeights());
      inputs.push_back(parametersOf(result));
      SmallVector<NamedAttribute> attributes;
      if (auto bits = sum.getWeightBitsAttr())
        attributes.push_back(builder.getNamedAttr("weight_bits", bits));
      return create<rns::SumIntegerScalarProductsOp>(
          op, result, inputs, attributes);
    }
    if (auto re = dyn_cast<ReinterpretScaleOp>(op))
      return create<rns::AliasOp>(op, result, {re.getSource()});
    if (auto copy = dyn_cast<CopyOp>(op)) return copy.getSource();
    if (auto monomial = dyn_cast<MultiplyMonomialOp>(op)) {
      // X^e c(X) is a signed coefficient gather, like an automorphism.
      NamedAttrList fields;
      fields.set("kind", builder.getStringAttr("monomial"));
      fields.set("exponent", monomial.getExponentAttr());
      return create<rns::CoefficientAutomorphismOp>(
          op,
          result,
          {monomial.getSource(),
           parametersOf(result),
           table(facts(result).chain, fields)});
    }
    if (keySwitches) {
      if (auto rotation = dyn_cast<RotateOp>(op)) return rotate(rotation);
      if (auto relinearization = dyn_cast<RelinearizeOp>(op))
        return relinearize(relinearization);
      if (auto conjugation = dyn_cast<ConjugateOp>(op))
        return conjugate(conjugation);
      if (auto sum = dyn_cast<RotationSumOp>(op)) return rotationSum(sum);
      if (auto bootstrap = dyn_cast<BootstrapOp>(op)) {
        builder.setInsertionPoint(op);
        return builder
            .create<func::CallOp>(op->getLoc(),
                                  bootstrap.getCalleeAttr(),
                                  TypeRange{bootstrap.getResult().getType()},
                                  ValueRange{bootstrap.getSource()})
            .getResult(0);
      }
    }
    return Value();
  }

 private:
  bool keySwitches;
  func::FuncOp function;
  MLIRContext* context;
  OpBuilder builder;
  llvm::DenseMap<DictionaryAttr, Value> tables;
};

struct LowerCkksToRnsPass
    : public fhelium::impl::LowerCkksToRnsBase<LowerCkksToRnsPass> {
  using LowerCkksToRnsBase::LowerCkksToRnsBase;

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    Lowering lowering(function, keySwitches);
    SmallVector<Operation*> operations;
    function.walk([&](Operation* op) {
      if (isa<CKKSDialect>(op->getDialect())) operations.push_back(op);
    });
    for (Operation* op : operations) {
      FailureOr<Value> replacement = lowering.lower(op);
      if (failed(replacement)) return signalPassFailure();
      if (!*replacement) continue;
      op->getResult(0).replaceAllUsesWith(*replacement);
      op->erase();
      ++lowered;
    }
    tables = lowering.tableCount();
  }
};

}  // namespace

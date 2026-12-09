// Select per-source-basis key layouts and per-operation basis conversions from
// priced, numerically qualified candidates. Applications provision the keys.
//
// Each key use (rotate, rotate_many, relinearize, switch_key, conjugate)
// whose keys share one layout receives candidates: the supplied layout and,
// for keys that the Engine provisions implicitly, the layouts of
// fhelium/key_layouts.h, each with the original, exact and normalized CRT
// basis conversions. A candidate whose P-dependent noise exceeds the
// supplied one by more than one rescale rounding term is rejected. When at
// least two candidates remain, each is priced as the operation executes with
// that layout and conversion (Cost/Graph.h); the candidates are recorded in
// `fhelium.strategy.key_choices`.
#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include "fhelium-compiler/Cost/Graph.h"
#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h"
#include "fhelium-compiler/Dialect/CKKS/Utils/Utils.h"
#include "fhelium/key_layouts.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

namespace fhelium {
#define GEN_PASS_DEF_SELECTKEYLAYOUTS
#include "fhelium-compiler/Dialect/CKKS/Transforms/Passes.h.inc"
}  // namespace fhelium
using namespace mlir;
using namespace fhelium::ckks;
namespace {
constexpr llvm::StringLiteral choicesName = "fhelium.strategy.key_choices";
constexpr llvm::StringLiteral selectedName = "fhelium.strategy.key_layout";
constexpr llvm::StringLiteral sourceName = "fhelium.strategy.key_source";
constexpr llvm::StringLiteral implicitName = "fhelium.implicit_key";
namespace layouts = fhelium::key_layouts;
int64_t integer(DictionaryAttr attr, StringRef name) {
  return cast<IntegerAttr>(attr.get(name)).getInt();
}
double real(DictionaryAttr attr, StringRef name) {
  return cast<FloatAttr>(attr.get(name)).getValueAsDouble();
}
SmallVector<int64_t> rows(DictionaryAttr attr, StringRef name) {
  SmallVector<int64_t> result;
  for (Attribute value : cast<ArrayAttr>(attr.get(name)))
    result.push_back(cast<IntegerAttr>(value).getInt());
  return result;
}
struct Group {
  SmallVector<Operation*> ops;
  // Chain position of the source basis, or its row count off the chain.
  std::string basis;
  int64_t keyCount;
};
struct Selection {
  SmallVector<std::pair<Operation*, DictionaryAttr>> choices;
  double seconds = 0;
  double uncertainty = 0;
  int64_t bytes = 0;
  int64_t transient = 0;
};
std::map<int64_t, Selection> candidatesFor(
    const Group& group,
    double price,
    int64_t workspaceLimit = std::numeric_limits<int64_t>::max()) {
  std::map<int64_t, Selection> candidates;
  auto first = cast<ArrayAttr>(group.ops.front()->getAttr(choicesName));
  for (Attribute entry : first) {
    int64_t index = integer(cast<DictionaryAttr>(entry), "index");
    if (candidates.count(index)) continue;
    Selection candidate;
    bool eligible = true;
    for (Operation* op : group.ops) {
      DictionaryAttr best;
      double minimum = std::numeric_limits<double>::infinity();
      for (Attribute item : cast<ArrayAttr>(op->getAttr(choicesName))) {
        auto choice = cast<DictionaryAttr>(item);
        if (auto eligible = choice.getAs<BoolAttr>("eligible");
            eligible && !eligible.getValue())
          continue;
        if (integer(choice, "index") != index ||
            cast<StringAttr>(choice.get("rule")).getValue() == "rejected")
          continue;
        if (integer(choice, "transient_bytes") > workspaceLimit) continue;
        double score = real(choice, "seconds") +
                       price * integer(choice, "transient_bytes");
        if (score < minimum) {
          minimum = score;
          best = choice;
        }
      }
      if (!best) {
        eligible = false;
        break;
      }
      candidate.choices.emplace_back(op, best);
      candidate.seconds += real(best, "seconds");
      double reference = real(best, "seconds");
      for (Attribute item : cast<ArrayAttr>(op->getAttr(choicesName))) {
        auto value = cast<DictionaryAttr>(item);
        if (cast<StringAttr>(value.get("rule")).getValue() == "default") {
          reference = real(value, "seconds");
          break;
        }
      }
      candidate.uncertainty += reference * real(best, "relative_uncertainty");
      candidate.bytes = group.keyCount * integer(best, "key_bytes");
      candidate.transient =
          std::max(candidate.transient, integer(best, "transient_bytes"));
    }
    if (eligible) candidates[index] = std::move(candidate);
  }
  return candidates;
}

Selection select(const Group& group, double price, int64_t limit) {
  auto candidates = candidatesFor(group, price);
  auto fits = [&](const Selection& choice) {
    return limit <= 0 || choice.bytes + choice.transient <= limit;
  };
  bool feasible =
      llvm::any_of(candidates, [&](auto& entry) { return fits(entry.second); });
  if (!feasible)
    return std::min_element(candidates.begin(),
                            candidates.end(),
                            [](auto& a, auto& b) {
                              return a.second.bytes + a.second.transient <
                                     b.second.bytes + b.second.transient;
                            })
        ->second;

  const Selection& baseline = candidates.at(0);
  bool constrained = price > 0 || !fits(baseline);
  Selection best = baseline;
  double minimum =
      constrained ? std::numeric_limits<double>::infinity() : baseline.seconds;
  for (auto& entry : candidates) {
    Selection& choice = entry.second;
    if (!fits(choice)) continue;
    if (!constrained && entry.first != 0) {
      double gain = baseline.seconds - choice.seconds;
      bool smaller = choice.bytes < baseline.bytes && gain >= 0;
      bool larger = choice.bytes > baseline.bytes &&
                    gain > std::max(baseline.uncertainty, choice.uncertainty);
      if (!smaller && !larger) continue;
    }
    double score = choice.seconds + price * (choice.bytes + choice.transient);
    if (score < minimum || (score == minimum && choice.bytes < best.bytes)) {
      minimum = score;
      best = choice;
    }
  }
  return best;
}

int64_t memoryBytes(ArrayRef<Selection> choices) {
  int64_t keys = 0, workspace = 0;
  for (const Selection& choice : choices) {
    keys += choice.bytes;
    workspace = std::max(workspace, choice.transient);
  }
  return keys + workspace;
}

// A shared workspace's maximum is one of the operation workspace sizes.
// At each such cap, minimizing each group's key bytes gives the minimum
// combined key/workspace footprint within that cap.
SmallVector<Selection> minimumMemory(ArrayRef<Group> groups) {
  std::set<int64_t> workspaces;
  for (const Group& group : groups)
    for (Operation* op : group.ops)
      for (Attribute item : cast<ArrayAttr>(op->getAttr(choicesName)))
        workspaces.insert(
            integer(cast<DictionaryAttr>(item), "transient_bytes"));
  SmallVector<Selection> best;
  int64_t minimum = std::numeric_limits<int64_t>::max();
  for (int64_t workspace : workspaces) {
    SmallVector<Selection> trial;
    for (const Group& group : groups) {
      auto choices = candidatesFor(group, 0, workspace);
      if (choices.empty()) break;
      auto selected = std::min_element(
          choices.begin(), choices.end(), [](auto& a, auto& b) {
            return std::tie(a.second.bytes, a.second.seconds) <
                   std::tie(b.second.bytes, b.second.seconds);
          });
      trial.push_back(selected->second);
    }
    if (trial.size() == groups.size() && memoryBytes(trial) < minimum) {
      minimum = memoryBytes(trial);
      best = std::move(trial);
    }
  }
  return best;
}

std::vector<std::vector<int64_t>> digitRows(KeyType key) {
  std::vector<std::vector<int64_t>> digits;
  auto offsets = key.getDigitOffsets();
  auto ids = key.getDigitIds();
  for (size_t digit = 0; digit + 1 < offsets.size(); ++digit)
    digits.emplace_back(ids.begin() + offsets[digit],
                        ids.begin() + offsets[digit + 1]);
  return digits;
}

layouts::Conversion conversionOf(StringRef name) {
  return name == "normalized_crt" ? layouts::Conversion::normalized_crt
         : name == "crt"          ? layouts::Conversion::crt
                                  : layouts::Conversion::exact;
}

StringRef stringAttribute(Operation* op, StringRef name, StringRef missing) {
  auto value = op->getAttrOfType<StringAttr>(name);
  return value ? value.getValue() : missing;
}

// Estimated seconds and workspace of `op` with the keys of `layout` (none
// for the supplied keys) and `conversion`.
fhelium::cost::OperationCost price(Operation* op,
                                   const layouts::Candidate* layout,
                                   const DictionaryAttr& declared,
                                   StringRef conversion,
                                   fhelium::cost::Provider& provider) {
  OpBuilder builder(op);
  IRMapping mapping;
  SmallVector<Operation*> materials;
  if (layout) {
    auto rows = [&](StringRef name) {
      SmallVector<int64_t> result;
      for (Attribute value : cast<ArrayAttr>(declared.get(name)))
        result.push_back(cast<IntegerAttr>(value).getInt());
      return result;
    };
    for (Value operand : op->getOperands()) {
      auto type = dyn_cast<KeyType>(operand.getType());
      if (!type || mapping.contains(operand)) continue;
      auto material = operand.getDefiningOp<MaterialOp>();
      Operation* clone = builder.clone(*material.getOperation());
      clone->setAttr(
          "symbol",
          builder.getStringAttr(material.getSymbol() + "__" + layout->name));
      clone->setAttr(sourceName, material.getSymbolAttr());
      clone->setAttr(selectedName, declared);
      clone->getResult(0).setType(KeyType::get(op->getContext(),
                                               type.getRole(),
                                               rows("prime_ids"),
                                               rows("digit_offsets"),
                                               rows("digit_ids")));
      mapping.map(operand, clone->getResult(0));
      materials.push_back(clone);
    }
  }
  Operation* variant = builder.clone(*op, mapping);
  variant->setAttr("basis_conversion", builder.getStringAttr(conversion));
  fhelium::cost::OperationCost found =
      fhelium::cost::estimate(variant, provider);
  variant->erase();
  for (Operation* material : llvm::reverse(materials)) material->erase();
  return found;
}

// The candidates of the key use `op` whose keys `keys` share one layout.
ArrayAttr keyChoices(Operation* op,
                     ArrayRef<Value> keys,
                     bool implicit,
                     fhelium::cost::Provider& provider) {
  const fhelium::cost::Pricing& pricing = provider.pricing();
  auto source = cast<CiphertextType>(op->getOperand(0).getType());
  Parameters parameters = parametersOf(op);
  ChainAttr chain = parameters.chain;
  const double scale = source.getScaleValue();
  const int64_t n = parameters.ringDimension();
  ArrayRef<int64_t> pool = parameters.primes.getModuli().asArrayRef();
  std::vector<int64_t> moduli(pool.begin(), pool.end());
  ArrayRef<int64_t> active = source.getPrimeIds();
  std::vector<int64_t> q(active.begin(), active.end()), following;
  std::optional<int64_t> position = chain.level(active);
  if (position && *position > 0) {
    auto next = chain.basis(*position - 1);
    following.assign(next.begin(), next.end());
  }
  auto key = cast<KeyType>(keys.front().getType());
  std::vector<int64_t> primeIds(key.getPrimeIds().begin(),
                                key.getPrimeIds().end());
  auto digits = digitRows(key);
  size_t qCount = 0;
  for (const auto& digit : digits) qCount += digit.size();
  const StringRef conversion = stringAttribute(op, "basis_conversion", "exact");
  const StringRef domain = stringAttribute(op, "output_domain", "coefficient");
  const int64_t support = layouts::support(pricing.error_stddev);
  const layouts::Noise base =
      layouts::noise(moduli,
                     n,
                     support,
                     digits,
                     {primeIds.begin() + qCount, primeIds.end()},
                     conversionOf(conversion),
                     q);
  const bool provisioned =
      implicit && llvm::is_contained({StringRef("rotation"),
                                      StringRef("relinearization"),
                                      StringRef("conjugation")},
                                     key.getRole());
  std::vector<layouts::Candidate> candidates =
      provisioned
          ? layouts::candidates(moduli,
                                static_cast<int64_t>(parameters.spare.size()),
                                q,
                                following,
                                primeIds,
                                digits)
          : std::vector<layouts::Candidate>{{"default", primeIds, digits}};
  SmallVector<StringRef, 3> conversions{conversion};
  for (StringRef name : {StringRef("exact"), StringRef("normalized_crt")})
    if (!llvm::is_contained(conversions, name)) conversions.push_back(name);
  const auto keyBytes = [&](size_t digitCount, size_t rowCount) {
    return static_cast<int64_t>(2 * digitCount * rowCount) * n *
           pricing.residue_bytes;
  };
  const int64_t originalBytes = keyBytes(digits.size(), primeIds.size());
  const double rounding = n * (1.0 + n) / (2 * scale);
  const double reference = base.error(scale);
  Builder builder(op->getContext());
  auto integers = [&](ArrayRef<int64_t> values) {
    SmallVector<Attribute> result;
    for (int64_t value : values)
      result.push_back(builder.getI64IntegerAttr(value));
    return builder.getArrayAttr(result);
  };
  struct Choice {
    size_t index;
    StringRef conversion;
    NamedAttrList fields;
    DictionaryAttr declared;
    bool priced;
  };
  std::vector<Choice> choices;
  int64_t priced = 0;
  for (size_t index = 0; index < candidates.size(); ++index) {
    const layouts::Candidate& layout = candidates[index];
    SmallVector<int64_t> offsets{0}, flat;
    for (const auto& rows : layout.digit_prime_ids) {
      flat.append(rows.begin(), rows.end());
      offsets.push_back(static_cast<int64_t>(flat.size()));
    }
    size_t rows = 0;
    for (const auto& digit : layout.digit_prime_ids) rows += digit.size();
    std::vector<int64_t> p(layout.prime_ids.begin() + rows,
                           layout.prime_ids.end());
    const int64_t bytes =
        keyBytes(layout.digit_prime_ids.size(), layout.prime_ids.size());
    std::optional<double> margin;
    auto found = pricing.uncertainty.find(
        index ? std::string("key_layout") : "basis_conversion_" + domain.str());
    if (found != pricing.uncertainty.end()) margin = found->second;
    DictionaryAttr declared = builder.getDictionaryAttr(
        {builder.getNamedAttr("name", builder.getStringAttr(layout.name)),
         builder.getNamedAttr("prime_ids", integers(layout.prime_ids)),
         builder.getNamedAttr("digit_offsets", integers(offsets)),
         builder.getNamedAttr("digit_ids", integers(flat)),
         builder.getNamedAttr("source_ids", integers(q))});
    for (StringRef basis : conversions) {
      layouts::Noise noise = layouts::noise(moduli,
                                            n,
                                            support,
                                            layout.digit_prime_ids,
                                            p,
                                            conversionOf(basis),
                                            q);
      const double deterministic = noise.error(scale);
      StringRef rule =
          layouts::admissible(noise, base) ? "relative" : "rejected";
      if (index == 0 && basis == conversion) rule = "default";
      const bool eligible = margin.has_value() || bytes <= originalBytes;
      NamedAttrList fields;
      fields.append("relative_uncertainty",
                    builder.getF64FloatAttr(margin.value_or(0.0)));
      fields.append("eligible", builder.getBoolAttr(eligible));
      fields.append("index", builder.getI64IntegerAttr(index));
      fields.append("name", builder.getStringAttr(layout.name));
      fields.append("prime_ids", integers(layout.prime_ids));
      fields.append("digit_offsets", integers(offsets));
      fields.append("digit_ids", integers(flat));
      fields.append("basis_conversion", builder.getStringAttr(basis));
      fields.append("key_bytes", builder.getI64IntegerAttr(bytes));
      fields.append("deterministic_error",
                    builder.getF64FloatAttr(deterministic));
      fields.append("reference_error", builder.getF64FloatAttr(reference));
      fields.append("rounding_error", builder.getF64FloatAttr(rounding));
      fields.append("baseline_ratio",
                    builder.getF64FloatAttr(deterministic / reference));
      fields.append("rescale_ratio",
                    builder.getF64FloatAttr(deterministic / rounding));
      fields.append("rule", builder.getStringAttr(rule));
      const bool candidate = rule != "rejected" && eligible;
      priced += candidate;
      choices.push_back({index, basis, std::move(fields), declared, candidate});
    }
  }
  // One admitted candidate is selected without a price.
  SmallVector<Attribute> result;
  for (Choice& choice : choices) {
    fhelium::cost::OperationCost cost;
    if (priced > 1 && choice.priced)
      cost = price(op,
                   choice.index ? &candidates[choice.index] : nullptr,
                   choice.declared,
                   choice.conversion,
                   provider);
    choice.fields.append("seconds", builder.getF64FloatAttr(cost.seconds));
    choice.fields.append("transient_bytes",
                         builder.getI64IntegerAttr(cost.workspace));
    result.push_back(choice.fields.getDictionary(op->getContext()));
  }
  return builder.getArrayAttr(result);
}

// Records the candidates of every key use whose keys share one layout;
// uses of equal source type, operation, key layout, key count, implicit
// provisioning and key-switch options share them.
void recordChoices(ModuleOp module, fhelium::cost::Provider& provider) {
  std::map<std::vector<const void*>, ArrayAttr> recorded;
  module.walk([&](Operation* op) {
    op->removeAttr(choicesName);
    if (!isa<RotateOp, RotateManyOp, RelinearizeOp, SwitchKeyOp, ConjugateOp>(
            op))
      return;
    SmallVector<Value> keys;
    bool implicit = !isa<SwitchKeyOp>(op);
    for (Value operand : op->getOperands()) {
      if (!isa<KeyType>(operand.getType())) continue;
      auto material = operand.getDefiningOp<MaterialOp>();
      if (!material) continue;
      keys.push_back(operand);
      implicit = implicit && material->hasAttr(implicitName);
    }
    if (keys.empty()) return;
    auto layout = [](Value key) {
      auto type = cast<KeyType>(key.getType());
      return std::make_tuple(
          type.getPrimeIds(), type.getDigitOffsets(), type.getDigitIds());
    };
    if (llvm::any_of(keys, [&](Value key) {
          return layout(key) != layout(keys.front());
        }))
      return;
    std::vector<const void*> signature{
        op->getName().getAsOpaquePointer(),
        op->getOperand(0).getType().getAsOpaquePointer(),
        keys.front().getType().getAsOpaquePointer(),
        reinterpret_cast<const void*>(keys.size()),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(implicit))};
    for (StringRef name : {"basis_conversion", "output_domain", "rescale"})
      signature.push_back(op->getAttr(name).getAsOpaquePointer());
    ArrayAttr& choices = recorded[signature];
    if (!choices) choices = keyChoices(op, keys, implicit, provider);
    op->setAttr(choicesName, choices);
  });
}

struct SelectKeyLayoutsPass
    : fhelium::impl::SelectKeyLayoutsBase<SelectKeyLayoutsPass> {
  using SelectKeyLayoutsBase::SelectKeyLayoutsBase;
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto requirement =
        module->getAttrOfType<DictionaryAttr>("fhelium.requirement");
    auto numerics =
        requirement ? requirement.getAs<StringAttr>("numerics") : StringAttr{};
    if (numerics && numerics.getValue() == "bitwise") return;
    if (fhelium::cost::Provider* provider =
            fhelium::cost::provider(module.getContext())) {
      if (!provider->pricing().calibrated) return;
      recordChoices(module, *provider);
    }
    using Signature = std::tuple<Attribute, const void*, int>;
    Parameters parameters = parametersOf(module.getOperation());
    llvm::MapVector<Signature, SmallVector<Operation*>> grouped;
    module.walk([&](Operation* op) {
      if (!op->hasAttr(choicesName)) return;
      auto source = cast<CiphertextType>(op->getOperand(0).getType());
      auto key = cast<KeyType>(op->getOperand(1).getType());
      auto layout = KeyType::get(module.getContext(),
                                 "",
                                 key.getPrimeIds(),
                                 key.getDigitOffsets(),
                                 key.getDigitIds());
      bool implicit =
          !isa<SwitchKeyOp>(op) &&
          llvm::all_of(op->getOperands(), [](Value operand) {
            if (!isa<KeyType>(operand.getType())) return true;
            auto material = operand.getDefiningOp<MaterialOp>();
            return material && material->hasAttr("fhelium.implicit_key");
          });
      grouped[{DenseI64ArrayAttr::get(module.getContext(),
                                      source.getPrimeIds()),
               layout.getAsOpaquePointer(),
               static_cast<int>(implicit)}]
          .push_back(op);
    });
    if (grouped.empty()) return;
    SmallVector<Group> groups;
    for (auto& entry : grouped) {
      llvm::SmallPtrSet<void*, 16> keys;
      for (Operation* op : entry.second)
        for (Value operand : op->getOperands())
          if (isa<KeyType>(operand.getType()))
            keys.insert(operand.getAsOpaquePointer());
      ArrayRef<int64_t> basis =
          cast<DenseI64ArrayAttr>(std::get<0>(entry.first)).asArrayRef();
      std::optional<int64_t> position = parameters.chain.level(basis);
      groups.push_back({entry.second,
                        position ? std::to_string(*position)
                                 : "r" + std::to_string(basis.size()),
                        static_cast<int64_t>(keys.size())});
    }
    int64_t limit = deviceMemoryLimit(module, 0.9);
    double price = 0;
    SmallVector<Selection> selections;
    for (int iteration = 0; iteration < 48; ++iteration) {
      selections.clear();
      int64_t bytes = 0, transient = 0;
      for (const Group& group : groups) {
        auto choice = select(group, price, limit);
        bytes += choice.bytes;
        transient = std::max(transient, choice.transient);
        selections.push_back(std::move(choice));
      }
      if (limit <= 0 || bytes + transient <= limit) break;
      price = price == 0 ? 1e-15 : price * 2;
    }
    if (limit > 0 && memoryBytes(selections) > limit)
      selections = minimumMemory(groups);
    OpBuilder builder(module.getContext());
    module->setAttr("fhelium.strategy.memory_price",
                    builder.getF64FloatAttr(price));
    module->setAttr(
        "fhelium.strategy.key_memory",
        builder.getDictionaryAttr(
            {builder.getNamedAttr(
                 "estimated_bytes",
                 builder.getI64IntegerAttr(memoryBytes(selections))),
             builder.getNamedAttr("limit_bytes",
                                  builder.getI64IntegerAttr(limit)),
             builder.getNamedAttr(
                 "over_limit",
                 builder.getBoolAttr(limit > 0 &&
                                     memoryBytes(selections) > limit))}));
    SmallVector<Operation*> replaced;
    for (auto [group, selection] : llvm::zip(groups, selections)) {
      std::map<std::pair<void*, int64_t>, Value> materials;
      for (auto [op, choice] : selection.choices) {
        op->setAttr("basis_conversion", choice.get("basis_conversion"));
        op->setAttr("fhelium.strategy.key_choice", choice);
        auto primeIds = rows(choice, "prime_ids");
        auto offsets = rows(choice, "digit_offsets");
        auto ids = rows(choice, "digit_ids");
        for (OpOperand& use : op->getOpOperands()) {
          auto type = dyn_cast<KeyType>(use.get().getType());
          if (!type) continue;
          auto selectedType = KeyType::get(
              module.getContext(), type.getRole(), primeIds, offsets, ids);
          if (selectedType == type) continue;
          auto material = use.get().getDefiningOp<MaterialOp>();
          if (!material) continue;
          auto token = std::make_pair(use.get().getAsOpaquePointer(),
                                      integer(choice, "index"));
          Value& selected = materials[token];
          if (!selected) {
            builder.setInsertionPoint(material);
            Operation* clone = builder.clone(*material.getOperation());
            std::string symbol = material.getSymbol().str() + "__basis_" +
                                 group.basis + "__layout_" +
                                 std::to_string(integer(choice, "index"));
            clone->setAttr("symbol", builder.getStringAttr(symbol));
            clone->setAttr("fhelium.strategy.key_source",
                           material.getSymbolAttr());
            clone->setAttr(selectedName, choice);
            selected = clone->getResult(0);
            selected.setType(selectedType);
          }
          use.set(selected);
          if (material->use_empty()) replaced.push_back(material);
        }
      }
    }
    for (Operation* op : replaced) op->erase();
  }
};
}  // namespace

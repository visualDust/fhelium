#pragma once

// Kernels that a code generator emits for a fused region.
//
// A region is a dataflow of RNS and NTT operations over residue values
// stored as [component?, *batch, row, coefficient]. Binding lowers the
// component bodies of its operations (fhelium/access.h) to one expression
// graph whose transforms are anchors. A region without anchors runs pointwise
// kernels that evaluate its stored results; a region with anchors runs the
// steps of a dependency schedule of transform stage intervals, each step one
// generated kernel of endpoints (fhelium/fusion.h) or one native stage range.
// The Triton code generator emits exactly these kernels, and the compiler
// prices them when it partitions RNS operations into regions. Depends only
// on the C++ standard library.

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "fhelium/access.h"
#include "fhelium/fusion.h"

namespace fhelium::fusion {

// Storage of a residue value: `components` is 0 without a component axis;
// `n` is the coefficients, or the stored entries of a compressed row.
// `basis` identifies the prime rows of a table (-1 unknown): the per-row
// constants that one generated kernel reads are those of one basis.
struct Value {
  int64_t components = 0;
  std::vector<int64_t> batch;
  int64_t rows = 0;
  int64_t n = 0;
  int64_t basis = -1;

  int64_t count() const {
    int64_t c = std::max<int64_t>(1, components) * rows * n;
    for (int64_t b : batch) c *= b;
    return c;
  }
};

struct Operation {
  std::string name;
  access::Facts facts;
  std::vector<int32_t> operands;  // value ids
  std::vector<int32_t> results;
  // Transforms: the NTT algorithm (fhelium.config.ntt policy name).
  std::string ntt_backend;
};

// Values are numbered by id; the shapes of results follow from the inputs.
struct Region {
  std::vector<Value> values;
  std::vector<int32_t> inputs;
  std::vector<Operation> operations;
  std::vector<int32_t> outputs;
};

// Transform stage intervals of one NTT algorithm: `[start, end)` stages,
// tiled (contiguous coefficient tiles) or spaced by the stride of their
// stages. A whole transform runs natively between zero-length ends that
// materialize the surrounding expressions.
struct Stages {
  int64_t radix = 0;  // 0: radix 2
  std::vector<std::tuple<int64_t, int64_t, bool>> intervals;
  bool whole = false;
  bool valid = true;
};

inline Stages endpoint_stages(std::string_view backend,
                              int64_t log_n,
                              bool inverse) {
  Stages s;
  if (backend == "radix2_compact" || backend == "radix2_compact_shoup32") {
    // The spaced pass holds floor(logN/2) stages.
    int64_t spaced = log_n / 2;
    if (inverse)
      s.intervals = {{0, log_n - spaced, true}, {log_n - spaced, log_n, false}};
    else
      s.intervals = {{0, spaced, false}, {spaced, log_n, true}};
    return s;
  }
  int64_t group = backend == "radix4_compact"    ? 2
                  : backend == "radix8_compact"  ? 3
                  : backend == "radix16_compact" ? 4
                                                 : 0;
  if (group == 0) {
    s.whole = true;
    s.intervals = {{0, 0, false}, {0, log_n, false}, {log_n, log_n, false}};
    return s;
  }
  if (log_n % group) {
    s.valid = false;
    return s;
  }
  s.radix = int64_t{1} << group;
  int64_t tile = 8 / group * group;
  std::vector<std::tuple<int64_t, int64_t, bool>> parts;
  if (log_n <= tile) {
    parts = {{0, log_n, true}};
  } else if (inverse) {
    int64_t last = std::max(tile, log_n - group);
    parts = {{0, tile, true}, {tile, last, false}, {last, log_n, false}};
  } else {
    int64_t last = log_n - tile;
    int64_t first = std::min(group, last);
    parts = {{0, first, false}, {first, last, false}, {last, log_n, true}};
  }
  for (auto& p : parts)
    if (std::get<0>(p) != std::get<1>(p)) s.intervals.push_back(p);
  return s;
}

// A region value as expressions: one node per component.
struct Bound {
  std::vector<int32_t> components;
  int64_t component_axis = 0;  // 1 with a component axis
  std::vector<int64_t> batch;
  int64_t rows = 0, n = 0;
  int64_t root = 0;  // producing operation ordinal, or -input-1
};

struct Anchor {
  int32_t operation;  // index into Region::operations
  std::vector<int32_t> source;
  std::vector<int32_t> reuse;
  Bound result;
  bool inverse = false;
  bool standard_input = false;
  bool to_standard = false;
};

// A bound region: the expression graph, every value as expressions, the
// anchors, and the region value read by every expression input number.
struct BoundRegion {
  Graph graph;
  std::vector<Bound> values;  // by value id
  std::vector<Anchor> anchors;
  std::vector<int32_t> input_values;  // input number -> value id
  std::vector<int64_t> outputs;       // roots of the stored outputs
  std::map<int64_t, Bound> roots;
};

namespace detail {

struct Interner {
  Graph* graph;
  std::map<std::tuple<Op, std::vector<int32_t>, std::vector<int64_t>>, int32_t>
      ids;
  int32_t operator()(Op op,
                     std::vector<int32_t> args,
                     std::vector<int64_t> data) {
    auto key = std::make_tuple(op, args, data);
    auto found = ids.find(key);
    if (found != ids.end()) return found->second;
    int32_t id = static_cast<int32_t>(graph->nodes.size());
    graph->nodes.push_back({op, std::move(args), std::move(data)});
    ids.emplace(std::move(key), id);
    return id;
  }
};

inline std::vector<int64_t> broadcast(
    const std::vector<std::vector<int64_t>>& shapes) {
  size_t rank = 0;
  for (const auto& s : shapes) rank = std::max(rank, s.size());
  std::vector<int64_t> batch(rank, 1);
  for (const auto& s : shapes)
    for (size_t i = 0; i < s.size(); ++i)
      if (s[i] != 1) batch[rank - s.size() + i] = s[i];
  return batch;
}

inline Op scalar_op(access::Op op) {
  switch (op) {
    case access::Op::multiply:
      return Op::multiply;
    case access::Op::to_montgomery:
      return Op::to_montgomery;
    case access::Op::from_montgomery:
      return Op::from_montgomery;
    case access::Op::add_lazy:
      return Op::add_lazy;
    case access::Op::add:
      return Op::add;
    case access::Op::subtract:
      return Op::subtract;
    case access::Op::negate:
      return Op::negate;
    default:
      return Op::compact;
  }
}

}  // namespace detail

// Whether a generated kernel can evaluate `op` (`a` its access): a component
// body, a transform, or a coefficient gather through at most the capability's
// index tables. Row mixes and instances whose attributes select semantics
// without a body run natively.
inline bool generated(const access::Access& a, const Capability& capability) {
  if (a.layout == access::Layout::permute)
    return static_cast<int64_t>(a.operands_of({access::Role::index}).size()) <=
               capability.gather_tables &&
           a.operands_of({access::Role::parameters}).empty();
  return a.expressed || a.layout == access::Layout::transform;
}

// Binds `region`, or nullopt with `error` naming the first requirement of the
// code generator that the region does not meet:
//   operation   an operation the generated code does not evaluate;
//   basis       per-row constants of more than one prime basis;
//   extent      data of different prime rows or coefficients;
//   gather      a coefficient gather of a value the region computes, which
//               the gather would read before it is stored.
class Binding {
 public:
  explicit Binding(const Capability& capability)
      : capability_(capability), intern{&bound.graph} {}
  BoundRegion bound;

  struct Mark {
    size_t values, nodes, inputs, anchors, roots;
    int64_t basis;
    std::optional<std::pair<int64_t, int64_t>> extent;
  };
  Mark mark() const {
    return {bound.values.size(),
            bound.graph.nodes.size(),
            bound.input_values.size(),
            bound.anchors.size(),
            roots_.size(),
            basis_,
            extent_};
  }
  void restore(const Mark& m) {
    for (size_t i = m.nodes; i < bound.graph.nodes.size(); ++i) {
      const Node& n = bound.graph.nodes[i];
      intern.ids.erase({n.op, n.args, n.data});
    }
    for (size_t i = m.roots; i < roots_.size(); ++i)
      bound.roots.erase(roots_[i]);
    roots_.resize(m.roots);
    bound.values.resize(m.values);
    bound.graph.nodes.resize(m.nodes);
    bound.input_values.resize(m.inputs);
    bound.anchors.resize(m.anchors);
    basis_ = m.basis;
    extent_ = m.extent;
  }
  void input(const Region& region, int32_t id) {
    bound.values.resize(region.values.size());
    Bound& value = bound.values[id];
    if (!value.components.empty()) return;
    const Value& v = region.values[id];
    int64_t number = static_cast<int64_t>(bound.input_values.size());
    for (int64_t c = 0; c < std::max<int64_t>(1, v.components); ++c)
      value.components.push_back(intern(Op::input, {}, {number, c}));
    value.component_axis = v.components > 0;
    value.batch = v.batch;
    value.rows = v.rows;
    value.n = v.n;
    value.root = -number - 1;
    root(value);
    bound.input_values.push_back(id);
  }
  void reserveKeys(int64_t count) {
    reserved_keys_ = true;
    next_key = static_cast<int64_t>(bound.input_values.size());
    next_seed = next_key + count;
    bound.input_values.resize(next_key + 2 * count, -1);
  }
  bool append(const Region& region, size_t ordinal, std::string& error) {
    const Operation& op = region.operations[ordinal];
    const Capability& capability = capability_;
    auto found =
        access::of(op.name, static_cast<int64_t>(op.operands.size()), op.facts);
    if (!found || !generated(*found, capability)) {
      error = "operation";
      return false;
    }
    for (int32_t i : found->operands_of({access::Role::parameters})) {
      int64_t found = region.values[op.operands[i]].basis;
      if (found < 0) continue;
      if (basis_ >= 0 && basis_ != found) {
        error = "basis";
        return false;
      }
      basis_ = found;
    }
    for (int32_t i : found->operands_of({access::Role::data})) {
      const Value& v = region.values[op.operands[i]];
      if (v.rows == 0) continue;
      if (extent_ && *extent_ != std::make_pair(v.rows, v.n)) {
        error = "extent";
        return false;
      }
      extent_ = std::make_pair(v.rows, v.n);
    }
    const access::Access& a = *found;
    for (int32_t i : a.operands_of({access::Role::data,
                                    access::Role::compact,
                                    access::Role::index,
                                    access::Role::reuse}))
      input(region, op.operands[i]);
    bound.values.resize(region.values.size());
    auto data = a.operands_of({access::Role::data, access::Role::compact});
    const Bound& first = bound.values[op.operands[data[0]]];
    Bound result;
    result.root = static_cast<int64_t>(ordinal);
    result.rows = first.rows;
    result.n = first.n;
    if (a.layout == access::Layout::select) {
      result = first;
      result.components = {first.components[a.component]};
      result.component_axis = 0;
      bound.values[op.results[0]] = result;
      return true;
    }
    if (a.layout == access::Layout::permute) {
      for (int32_t c : first.components)
        if (bound.graph.nodes[c].op != Op::input) {
          error = "gather";
          return false;
        }
      int32_t table = a.operands[0].index_operand;
      int64_t index =
          bound.graph.nodes[bound.values[op.operands[table]].components[0]]
              .data[0];
      for (int32_t c : first.components)
        result.components.push_back(intern(Op::gather, {c}, {index}));
      result.component_axis = first.component_axis;
      result.batch = first.batch;
      bound.values[op.results[0]] = result;
      root(result);
      return true;
    }
    if (a.layout == access::Layout::transform) {
      Anchor anchor;
      anchor.operation = static_cast<int32_t>(ordinal);
      anchor.source = first.components;
      auto reuse = a.operands_of({access::Role::reuse});
      if (!reuse.empty())
        anchor.reuse = bound.values[op.operands[reuse[0]]].components;
      anchor.inverse =
          op.name.find("ntt_montgomery_to_coefficient") != std::string::npos;
      anchor.standard_input =
          op.name == "fhelium_ntt.coefficient_standard_to_ntt_montgomery";
      anchor.to_standard =
          op.name == "fhelium_ntt.ntt_montgomery_to_coefficient_standard";
      int64_t ordinal_anchor = static_cast<int64_t>(bound.anchors.size());
      for (size_t c = 0; c < first.components.size(); ++c)
        result.components.push_back(
            intern(Op::anchor,
                   {first.components[c]},
                   {ordinal_anchor, static_cast<int64_t>(c)}));
      result.component_axis = first.component_axis;
      result.batch = first.batch;
      anchor.result = result;
      bound.anchors.push_back(anchor);
      bound.values[op.results[0]] = result;
      root(result);
      return true;
    }
    // Component bodies.
    std::vector<std::vector<int32_t>> components(op.operands.size());
    std::vector<int64_t> counts(op.operands.size(), 0);
    for (int32_t i : data) {
      components[i] = bound.values[op.operands[i]].components;
      counts[i] = static_cast<int64_t>(components[i].size());
    }
    auto seeds = a.operands_of({access::Role::seed});
    for (int32_t i : a.operands_of({access::Role::key})) {
      if (!reserved_keys_) {
        next_key = static_cast<int64_t>(bound.input_values.size());
        next_seed = next_key + 1;
        bound.input_values.resize(next_key + 2, -1);
      }
      bound.input_values[next_key] = op.operands[i];
      if (!seeds.empty()) {
        bound.input_values[next_seed] = op.operands[seeds[0]];
        components[i] = {intern(Op::input, {}, {next_key, 0}),
                         intern(Op::seeded, {}, {next_seed, next_key})};
        ++next_seed;
      } else {
        components[i] = {intern(Op::input, {}, {next_key, 0}),
                         intern(Op::input, {}, {next_key, 1})};
      }
      counts[i] = 2;
      ++next_key;
    }
    auto lower = [&](auto& self, const access::Expr& e) -> int32_t {
      if (e.op == access::Op::load) return components[e.data[0]][e.data[1]];
      std::vector<int32_t> args;
      for (const auto& arg : e.args) args.push_back(self(self, arg));
      if (e.op == access::Op::compact) {
        int64_t unique = bound.values[op.operands[e.args[0].data[0]]].n;
        return intern(Op::compact,
                      std::move(args),
                      {e.data[0], unique, first.n / unique});
      }
      return intern(detail::scalar_op(e.op), std::move(args), {});
    };
    for (const access::Expr& e :
         access::body(op.name,
                      static_cast<int64_t>(op.operands.size()),
                      op.facts,
                      counts))
      result.components.push_back(lower(lower, e));
    std::vector<std::vector<int64_t>> batches;
    for (int32_t i : data)
      batches.push_back(bound.values[op.operands[i]].batch);
    result.batch = detail::broadcast(batches);
    result.component_axis =
        a.layout == access::Layout::same ? first.component_axis : 1;
    if (a.layout == access::Layout::key_product) result.batch = first.batch;
    bound.values[op.results[0]] = result;
    root(result);
    return true;
  }
  void outputs(const Region& region) {
    bound.outputs.clear();
    std::set<int64_t> seen;
    for (int32_t id : region.outputs) {
      int64_t r = bound.values[id].root;
      if (r >= 0 && seen.insert(r).second) bound.outputs.push_back(r);
    }
  }

 private:
  void root(const Bound& value) {
    bound.roots[value.root] = value;
    roots_.push_back(value.root);
  }
  Capability capability_;
  detail::Interner intern;
  int64_t basis_ = -1;
  std::optional<std::pair<int64_t, int64_t>> extent_;
  int64_t next_key = 0, next_seed = 0;
  bool reserved_keys_ = false;
  std::vector<int64_t> roots_;
};

inline std::optional<BoundRegion> bind(const Region& region,
                                       const Capability& capability,
                                       std::string& error) {
  Binding binding(capability);
  std::set<int32_t> tables;
  int64_t keys = 0;
  for (const Operation& op : region.operations) {
    auto a =
        access::of(op.name, static_cast<int64_t>(op.operands.size()), op.facts);
    if (!a || !generated(*a, capability)) {
      error = "operation";
      return std::nullopt;
    }
    for (int32_t i : a->operands_of({access::Role::parameters,
                                     access::Role::table,
                                     access::Role::key,
                                     access::Role::seed}))
      tables.insert(op.operands[i]);
    keys += !a->operands_of({access::Role::key}).empty();
  }
  for (int32_t id : region.inputs)
    if (!tables.count(id)) binding.input(region, id);
  binding.reserveKeys(keys);
  for (size_t i = 0; i < region.operations.size(); ++i)
    if (!binding.append(region, i, error)) return std::nullopt;
  binding.outputs(region);
  return std::move(binding.bound);
}

// Site sets of the scalar expressions produced by Binding. Gather sources
// are input nodes, and compact nodes read compressed inputs, so arithmetic
// sites all use the current coefficient index. Anchors end an expression.
// Appending a node reuses its operands' sets, including common expressions.
class ExpressionSites {
 public:
  explicit ExpressionSites(const Graph& graph) : graph_(graph) {}
  void resize(size_t size) {
    size = std::min(size, sites_.size());
    sites_.resize(size);
    anchors_.resize(size);
  }
  const std::set<int32_t>& nodes(int32_t id) {
    while (sites_.size() <= static_cast<size_t>(id)) {
      int32_t i = static_cast<int32_t>(sites_.size());
      const Node& n = graph_.nodes[i];
      std::set<int32_t> sites;
      std::set<int64_t> anchors;
      if (n.op == Op::anchor)
        anchors.insert(n.data[0]);
      else {
        for (int32_t arg : n.args) {
          sites.insert(sites_[arg].begin(), sites_[arg].end());
          anchors.insert(anchors_[arg].begin(), anchors_[arg].end());
        }
        if (montgomery_site(n.op)) sites.insert(i);
      }
      sites_.push_back(std::move(sites));
      anchors_.push_back(std::move(anchors));
    }
    return sites_[id];
  }
  bool anchored(int32_t id) { return !anchors(id).empty(); }
  const std::set<int64_t>& anchors(int32_t id) {
    nodes(id);
    return anchors_[id];
  }
  std::set<int64_t> anchors(const std::vector<int32_t>& roots) {
    std::set<int64_t> result;
    for (int32_t id : roots) {
      const auto& a = anchors(id);
      result.insert(a.begin(), a.end());
    }
    return result;
  }

 private:
  const Graph& graph_;
  std::vector<std::set<int32_t>> sites_;
  std::vector<std::set<int64_t>> anchors_;
};

class SiteScope {
 public:
  explicit SiteScope(ExpressionSites& expressions)
      : expressions_(expressions) {}
  void add(int32_t node, int64_t lane = 0) {
    for (int32_t site : expressions_.nodes(node)) sites_.emplace(site, lane);
  }
  Usage usage() const { return {static_cast<int64_t>(sites_.size()), 0}; }

 private:
  ExpressionSites& expressions_;
  std::set<std::pair<int32_t, int64_t>> sites_;
};

inline int64_t pointwise_sites(ExpressionSites& expressions,
                               const std::vector<int32_t>& roots) {
  SiteScope scope(expressions);
  for (int32_t node : roots) scope.add(node);
  return scope.usage().sites;
}

inline int64_t endpoint_sites(const Graph& graph,
                              ExpressionSites& expressions,
                              const Endpoint& endpoint,
                              int64_t bits,
                              bool block,
                              int64_t lanes) {
  return endpoint_usage(
             graph,
             endpoint,
             bits,
             block,
             lanes,
             [&] { return SiteScope(expressions); },
             [&](int32_t node) { return expressions.anchored(node); })
      .sites;
}

// One kernel of a region plan. A generated kernel evaluates `sites`
// Montgomery call sites and `loads` coefficient loads per program index in
// programs of `elements` coefficients and `warps` warps; it reads the region
// values `reads` (by value id) and the scratch results of the anchors
// `scratch_reads`, and writes `scratch_writes` and the stored outputs
// `writes` (roots). A native kernel runs stages [start, end) of anchor
// `anchor`, or its whole transform.
struct Kernel {
  bool native = false;
  int64_t sites = 0, loads = 0, elements = 0, warps = 4;
  std::array<int64_t, 3> grid{1, 1, 1};
  std::vector<int32_t> reads;
  std::vector<int64_t> scratch_reads, scratch_writes, writes;
  // Endpoints of a step: (anchor, start, end, tiled, prologue, epilogue,
  // transform).
  std::vector<std::tuple<int64_t, int64_t, int64_t, bool, bool, bool, bool>>
      endpoints;
  int64_t anchor = -1, start = 0, end = 0;
  bool whole = false;
  int64_t stored_components = 0;
  // Executed Montgomery multiplications of the launch, and the per-row
  // constant and transform tables it reads (value ids).
  int64_t modmuls = 0;
  std::vector<int32_t> tables;
};

struct Plan {
  std::vector<Kernel> kernels;
  // Why the region has no plan: an operation without a generated access, an
  // incompatible NTT schedule, or a single output above the site limit.
  std::string error;
  std::vector<Stages> schedules;
  // Roots of the stored outputs that the epilogue of every anchor stores.
  std::vector<std::vector<int64_t>> stores;
  // The operation (index into Region::operations) of every anchor, and the
  // root of every region output.
  std::vector<int32_t> anchors;
  std::vector<int64_t> output_roots;
};

namespace detail {

struct Step {
  struct Endpoint {
    int64_t anchor, start, end;
    bool tiled, prologue, epilogue, transform;
    bool operator<(const Endpoint& o) const {
      return std::tie(
                 anchor, start, end, tiled, prologue, epilogue, transform) <
             std::tie(o.anchor,
                      o.start,
                      o.end,
                      o.tiled,
                      o.prologue,
                      o.epilogue,
                      o.transform);
    }
    bool operator==(const Endpoint& o) const {
      return !(*this < o) && !(o < *this);
    }
  };
  std::vector<Endpoint> endpoints;
  bool native = false;
};

// Coefficient partition (width, spacing; -1 for tiled) of an endpoint.
inline std::pair<int64_t, int64_t> partition(const Step::Endpoint& e,
                                             int64_t log_n,
                                             bool inverse) {
  if (!e.transform) return {1, 1};
  int64_t width = int64_t{1} << (e.end - e.start);
  return {width,
          e.tiled ? -1 : int64_t{1} << (inverse ? e.start : log_n - e.end)};
}

// Dependency schedule of the stage intervals: steps of ready partitions that
// share a coefficient partition, with producers whose epilogues their
// consumers' prologues read.
inline std::vector<Step> schedule(
    int64_t log_n,
    const std::vector<bool>& inverse,
    const std::vector<std::set<int64_t>>& predecessors,
    const std::vector<Stages>& schedules) {
  using Endpoint = Step::Endpoint;
  std::vector<Endpoint> nodes;
  std::vector<std::vector<int64_t>> chains;
  std::map<int64_t, std::set<int64_t>> dependencies;
  for (size_t ordinal = 0; ordinal < schedules.size(); ++ordinal) {
    std::vector<int64_t> chain;
    const auto& intervals = schedules[ordinal].intervals;
    for (size_t part = 0; part < intervals.size(); ++part) {
      int64_t index = static_cast<int64_t>(nodes.size());
      auto [start, end, tiled] = intervals[part];
      nodes.push_back({static_cast<int64_t>(ordinal),
                       start,
                       end,
                       tiled,
                       part == 0,
                       part + 1 == intervals.size(),
                       !schedules[ordinal].whole});
      dependencies[index] =
          chain.empty() ? std::set<int64_t>{} : std::set<int64_t>{chain.back()};
      chain.push_back(index);
    }
    chains.push_back(chain);
  }
  for (size_t ordinal = 0; ordinal < chains.size(); ++ordinal)
    for (int64_t producer : predecessors[ordinal])
      dependencies[chains[ordinal][0]].insert(chains[producer].back());
  int64_t count = static_cast<int64_t>(nodes.size());
  std::vector<bool> generated(count);
  std::vector<std::pair<int64_t, int64_t>> partitions(count);
  for (int64_t i = 0; i < count; ++i) {
    generated[i] = nodes[i].prologue || nodes[i].epilogue;
    if (generated[i])
      partitions[i] = partition(nodes[i], log_n, inverse[nodes[i].anchor]);
  }
  std::vector<std::vector<int64_t>> users(count);
  std::vector<int64_t> pending(count), blocked(count);
  std::vector<bool> completed(count, false);
  std::set<std::pair<bool, int64_t>> ready;
  std::set<int64_t> candidates;
  for (int64_t i = 0; i < count; ++i) {
    pending[i] = blocked[i] = static_cast<int64_t>(dependencies[i].size());
    for (int64_t d : dependencies[i]) users[d].push_back(i);
    if (!pending[i]) ready.emplace(nodes[i].epilogue, i);
  }
  auto compatible = [&](int64_t producer, int64_t consumer) {
    return nodes[producer].epilogue && generated[producer] &&
           partitions[producer] == partitions[consumer];
  };
  auto refresh = [&](int64_t i) {
    if (!completed[i] && nodes[i].prologue && pending[i] && !blocked[i])
      candidates.insert(i);
    else
      candidates.erase(i);
  };
  auto becameReady = [&](int64_t producer) {
    for (int64_t i : users[producer])
      if (compatible(producer, i)) {
        --blocked[i];
        refresh(i);
      }
  };
  for (auto [epilogue, i] : ready) becameReady(i);

  // Candidate-local membership uses generation marks. Only users of a newly
  // selected endpoint need reconsideration. The two ordered worklists keep
  // the ascending scan order, including its next-pass visits to earlier ids.
  std::vector<int64_t> selectedAt(count, 0);
  int64_t generation = 0;
  auto cluster = [&](int64_t consumer) {
    ++generation;
    const auto part = partitions[consumer];
    std::vector<int64_t> selected;
    std::set<int64_t> current, next;
    int64_t cursor = -1;
    auto available = [&](int64_t i) {
      return completed[i] || selectedAt[i] == generation;
    };
    auto select = [&](int64_t i) {
      selected.push_back(i);
      selectedAt[i] = generation;
      for (int64_t user : users[i])
        if (!available(user) && nodes[user].prologue &&
            partitions[user] == part)
          (user > cursor ? current : next).insert(user);
    };
    auto extend = [&](int64_t i) {
      std::vector<int64_t> missing;
      for (int64_t d : dependencies[i]) {
        if (available(d)) continue;
        if (pending[d] || !compatible(d, i)) return false;
        missing.push_back(d);
      }
      if (missing.empty()) return false;
      for (int64_t d : missing) select(d);
      select(i);
      return true;
    };
    extend(consumer);
    while (!current.empty() || !next.empty()) {
      if (current.empty()) {
        current.swap(next);
        cursor = -1;
      }
      int64_t i = *current.begin();
      current.erase(current.begin());
      cursor = i;
      if (available(i)) continue;
      bool missing = false;
      for (int64_t d : dependencies[i]) missing |= !available(d);
      if (missing)
        extend(i);
      else
        select(i);
    }
    return selected;
  };
  std::vector<Step> steps;
  int64_t remaining = count;
  while (remaining) {
    std::vector<int64_t> selected;
    for (int64_t i : candidates) {
      auto choice = cluster(i);
      if (choice.size() > selected.size()) selected = std::move(choice);
    }
    if (selected.empty()) selected.push_back(ready.begin()->second);
    Step step;
    for (int64_t i : selected) step.endpoints.push_back(nodes[i]);
    step.native = selected.size() == 1 && !generated[selected[0]];
    steps.push_back(std::move(step));

    // Complete the selected step together. A consumer selected in the same
    // step was not globally ready, even after its producer is accounted for.
    std::vector<bool> wasReady;
    for (int64_t i : selected) {
      wasReady.push_back(!pending[i]);
      completed[i] = true;
      ready.erase({nodes[i].epilogue, i});
      candidates.erase(i);
    }
    for (size_t k = 0; k < selected.size(); ++k) {
      int64_t i = selected[k];
      for (int64_t user : users[i]) {
        --pending[user];
        if (!wasReady[k] || !compatible(i, user)) --blocked[user];
        refresh(user);
        if (!pending[user] && !completed[user]) {
          ready.emplace(nodes[user].epilogue, user);
          becameReady(user);
        }
      }
    }
    remaining -= static_cast<int64_t>(selected.size());
  }
  return steps;
}

// Anchor ordinals reachable from `roots` without passing an anchor.
inline std::set<int64_t> anchor_ordinals(const Graph& graph,
                                         const std::vector<int32_t>& roots) {
  std::set<int64_t> found;
  for (int32_t node : anchors(graph, roots))
    found.insert(graph.nodes[node].data[0]);
  return found;
}

// Input numbers that `roots` load, not through anchors.
inline std::set<int64_t> input_numbers(const Graph& graph,
                                       const std::vector<int32_t>& roots) {
  std::set<int64_t> found;
  std::set<int32_t> seen;
  std::vector<int32_t> stack(roots);
  while (!stack.empty()) {
    int32_t id = stack.back();
    stack.pop_back();
    if (!seen.insert(id).second) continue;
    const Node& n = graph.nodes[id];
    if (n.op == Op::anchor) continue;
    if (n.op == Op::input || n.op == Op::seeded) found.insert(n.data[0]);
    if (n.op == Op::gather) found.insert(n.data[0]);
    stack.insert(stack.end(), n.args.begin(), n.args.end());
  }
  return found;
}

}  // namespace detail

// Feasibility while a region grows. Expression and anchor dependencies are
// cached by node. A new anchor changes the stage order; scalar operations
// reuse that order and the cached expressions of every prior value.
class Feasibility {
 public:
  Feasibility(BoundRegion& bound,
              int64_t itemsize,
              const Capability& capability)
      : bound_(bound),
        expressions_(bound.graph),
        bits_(round_bits(itemsize)),
        capability_(capability) {}
  void restore(size_t nodes, size_t anchors) {
    expressions_.resize(nodes);
    schedules_.resize(anchors);
    inverse_.resize(anchors);
    predecessors_.resize(anchors);
    completion_.clear();
  }
  bool check(const Region& region, int64_t changed, std::string& error) {
    if (bound_.anchors.empty()) {
      if (changed >= 0 &&
          pointwise_sites(expressions_, bound_.roots.at(changed).components) >
              capability_.montgomery_sites) {
        error = "sites";
        return false;
      }
      return true;
    }
    const auto& first = bound_.anchors.front();
    const Bound& source =
        bound_.values[region.operations[first.operation].operands[0]];
    int64_t log_n = 0;
    while ((int64_t{1} << log_n) < source.n) ++log_n;
    if ((int64_t{1} << log_n) != source.n ||
        source.n < capability_.min_transform) {
      error = "extent";
      return false;
    }
    bool added = schedules_.size() != bound_.anchors.size();
    for (size_t i = schedules_.size(); i < bound_.anchors.size(); ++i) {
      const Anchor& a = bound_.anchors[i];
      const Operation& op = region.operations[a.operation];
      if (bound_.values[op.operands[0]].batch != source.batch) {
        error = "extent";
        return false;
      }
      Stages stages = endpoint_stages(op.ntt_backend, log_n, a.inverse);
      if (!stages.valid) {
        error = "schedule";
        return false;
      }
      schedules_.push_back(std::move(stages));
      inverse_.push_back(a.inverse);
      predecessors_.push_back(expressions_.anchors(a.source));
    }
    if (added || completion_.empty()) {
      completion_.resize(bound_.anchors.size());
      int64_t order = 0;
      for (const auto& step :
           detail::schedule(log_n, inverse_, predecessors_, schedules_))
        for (const auto& e : step.endpoints)
          if (e.epilogue) completion_[e.anchor] = order++;
    }
    const size_t first_completed = static_cast<size_t>(
        std::min_element(completion_.begin(), completion_.end()) -
        completion_.begin());
    std::vector<std::vector<std::vector<int32_t>>> stores(
        bound_.anchors.size());
    for (int64_t root : bound_.outputs) {
      const Bound& value = bound_.roots.at(root);
      if (value.batch != source.batch) {
        error = "extent";
        return false;
      }
      size_t last = first_completed;
      int64_t latest = -1;
      for (int64_t a : expressions_.anchors(value.components))
        if (completion_[a] > latest) {
          latest = completion_[a];
          last = a;
        }
      stores[last].push_back(value.components);
    }
    for (size_t i = 0; i < bound_.anchors.size(); ++i) {
      const Anchor& a = bound_.anchors[i];
      const Stages& stages = schedules_[i];
      for (size_t p = 0; p < stages.intervals.size(); ++p) {
        if (p && p + 1 < stages.intervals.size()) continue;
        auto [start, end, tiled] = stages.intervals[p];
        Endpoint e;
        e.anchor = i;
        e.prologue = p == 0;
        e.epilogue = p + 1 == stages.intervals.size();
        e.transform = !stages.whole;
        e.stages = end - start;
        e.radix = stages.radix ? stages.radix : 2;
        e.tiled = tiled;
        e.standard_input = a.standard_input;
        e.inverse = a.inverse;
        e.to_standard = a.to_standard;
        e.source = a.source;
        e.stores = stores[i];
        e.reuse = a.reuse;
        if (endpoint_sites(bound_.graph,
                           expressions_,
                           e,
                           bits_,
                           e.transform && e.radix == 2,
                           lanes(e)) > capability_.montgomery_sites) {
          error = "sites";
          return false;
        }
      }
    }
    return true;
  }

 private:
  BoundRegion& bound_;
  ExpressionSites expressions_;
  int64_t bits_;
  Capability capability_;
  std::vector<Stages> schedules_;
  std::vector<bool> inverse_;
  std::vector<std::set<int64_t>> predecessors_;
  std::vector<int64_t> completion_;
};

// The kernels of `region` with residues of `itemsize` bytes, or an error
// naming the requirement that the region does not meet: those of `bind`,
//   extent      transform sources and stored outputs of different batch
//               shapes, or a ring dimension that is not a power of two of at
//               least `min_transform`.
inline Plan plan_bound(const Region& region,
                       const BoundRegion& b,
                       int64_t itemsize,
                       const Capability& capability) {
  Plan out;
  const Graph& graph = b.graph;
  ExpressionSites expression_sites(graph);
  for (const Anchor& a : b.anchors) out.anchors.push_back(a.operation);
  for (int32_t id : region.outputs)
    out.output_roots.push_back(b.values[id].root);
  int64_t bits = round_bits(itemsize);
  auto reads_of = [&](const std::vector<int32_t>& roots) {
    std::vector<int32_t> ids;
    std::set<int32_t> seen;
    for (int64_t number : detail::input_numbers(graph, roots))
      if (seen.insert(b.input_values[number]).second)
        ids.push_back(b.input_values[number]);
    return ids;
  };
  if (b.anchors.empty()) {
    // Pointwise kernels: stored outputs in order, halved while a kernel
    // exceeds the site limit.
    std::vector<int64_t> stored = b.outputs;
    int64_t length = 0;
    for (int64_t root : stored) {
      const Bound& v = b.roots.at(root);
      int64_t c = v.rows * v.n;
      for (int64_t e : v.batch) c *= e;
      length = std::max(length, c);
    }
    auto build = [&](auto& self, const std::vector<int64_t>& part) -> bool {
      std::vector<int32_t> roots;
      int64_t components = 0;
      for (int64_t root : part) {
        const auto& c = b.roots.at(root).components;
        roots.insert(roots.end(), c.begin(), c.end());
        components += static_cast<int64_t>(c.size());
      }
      Usage usage = pointwise(graph, roots);
      usage.sites = pointwise_sites(expression_sites, roots);
      int64_t positions = 0;
      for (int64_t root : part) {
        const Bound& v = b.roots.at(root);
        int64_t c = v.rows * v.n;
        for (int64_t e : v.batch) c *= e;
        positions = std::max(positions, c);
      }
      if (usage.sites > capability.montgomery_sites) {
        if (part.size() < 2) return false;
        size_t middle = part.size() / 2;
        return self(self, {part.begin(), part.begin() + middle}) &&
               self(self, {part.begin() + middle, part.end()});
      }
      Kernel k;
      k.sites = usage.sites;
      k.loads = usage.loads;
      k.elements = 256;
      k.grid = {(length + 255) / 256, 1, 1};
      k.reads = reads_of(roots);
      k.writes = part;
      k.stored_components = components;
      k.modmuls = usage.sites * positions;
      if (length) out.kernels.push_back(k);
      return true;
    };
    if (!build(build, stored)) out.error = "sites";
    return out;
  }
  // Transform steps.
  const Bound& first_source_value =
      b.values[region.operations[b.anchors[0].operation].operands[0]];
  int64_t rows = first_source_value.rows, n = first_source_value.n;
  int64_t batches = 1;
  for (int64_t e : first_source_value.batch) batches *= e;
  int64_t log_n = 0;
  while ((int64_t{1} << log_n) < n) ++log_n;
  if ((int64_t{1} << log_n) != n || n < capability.min_transform) {
    out.error = "extent";
    return out;
  }
  // Transform sources and stored outputs share one batch shape.
  for (const Anchor& a : b.anchors)
    if (b.values[region.operations[a.operation].operands[0]].batch !=
        first_source_value.batch) {
      out.error = "extent";
      return out;
    }
  for (int64_t root : b.outputs)
    if (b.roots.at(root).batch != first_source_value.batch) {
      out.error = "extent";
      return out;
    }
  std::vector<bool> inverse;
  std::vector<std::set<int64_t>> predecessors;
  for (const Anchor& a : b.anchors) {
    const Operation& op = region.operations[a.operation];
    Stages s = endpoint_stages(op.ntt_backend, log_n, a.inverse);
    if (!s.valid) {
      out.error = "schedule";
      return out;
    }
    out.schedules.push_back(s);
    inverse.push_back(a.inverse);
    predecessors.push_back(detail::anchor_ordinals(graph, a.source));
  }
  std::vector<detail::Step> steps;
  for (auto& s :
       detail::schedule(log_n, inverse, predecessors, out.schedules)) {
    size_t limit = capability.max_endpoints > 0
                       ? static_cast<size_t>(capability.max_endpoints)
                       : s.endpoints.size();
    if (s.native || s.endpoints.size() <= limit) {
      steps.push_back(s);
      continue;
    }
    for (size_t start = 0; start < s.endpoints.size(); start += limit)
      steps.push_back(
          {{s.endpoints.begin() + start,
            s.endpoints.begin() + std::min(start + limit, s.endpoints.size())},
           false});
  }
  // Stored outputs complete at the step of their last anchor.
  std::map<int64_t, int64_t> completion;
  int64_t position = 0;
  for (const auto& step : steps)
    for (const auto& e : step.endpoints)
      if (e.epilogue) completion[e.anchor] = position++;
  int64_t first_completed =
      std::min_element(completion.begin(),
                       completion.end(),
                       [](auto& x, auto& y) { return x.second < y.second; })
          ->first;
  std::vector<std::vector<int64_t>> stores(b.anchors.size());
  for (int64_t root : b.outputs) {
    int64_t ready = first_completed;
    int64_t latest = -1;
    for (int64_t a :
         detail::anchor_ordinals(graph, b.roots.at(root).components))
      if (completion[a] > latest) {
        latest = completion[a];
        ready = a;
      }
    stores[ready].push_back(root);
  }
  out.stores = stores;
  auto endpoint_of = [&](const detail::Step::Endpoint& e) {
    const Anchor& a = b.anchors[e.anchor];
    Endpoint part;
    part.anchor = e.anchor;
    part.prologue = e.prologue;
    part.transform = e.transform;
    part.epilogue = e.epilogue;
    part.stages = e.end - e.start;
    part.radix =
        out.schedules[e.anchor].radix ? out.schedules[e.anchor].radix : 2;
    part.tiled = e.tiled;
    part.standard_input = a.standard_input;
    part.inverse = a.inverse;
    part.to_standard = a.to_standard;
    part.source = a.source;
    for (int64_t root : stores[e.anchor])
      part.stores.push_back(b.roots.at(root).components);
    part.reuse = a.reuse;
    return part;
  };
  auto usage_of = [&](const std::vector<detail::Step::Endpoint>& endpoints) {
    std::vector<Endpoint> parts;
    for (const auto& e : endpoints) parts.push_back(endpoint_of(e));
    Usage usage = step(graph, parts, bits);
    usage.sites = 0;
    const Endpoint& first = parts.front();
    for (const Endpoint& part : parts)
      usage.sites += endpoint_sites(graph,
                                    expression_sites,
                                    part,
                                    bits,
                                    first.transform && first.radix == 2,
                                    lanes(first));
    return usage;
  };
  // Consecutive endpoints share a kernel within the site limit.
  std::vector<detail::Step> packed;
  for (const auto& s : steps) {
    if (s.native || s.endpoints.size() < 2) {
      packed.push_back(s);
      continue;
    }
    std::vector<detail::Step::Endpoint> group;
    for (const auto& e : s.endpoints) {
      auto candidate = group;
      candidate.push_back(e);
      if (!group.empty() &&
          usage_of(candidate).sites > capability.montgomery_sites) {
        packed.push_back({group, false});
        candidate = {e};
      }
      group = candidate;
    }
    packed.push_back({group, false});
  }
  // Scratch: the anchors each step reads from earlier steps (prior) and the
  // anchors it writes for later steps.
  auto read_roots = [&](const detail::Step& s) {
    std::vector<int32_t> roots;
    for (const auto& e : s.endpoints) {
      const Anchor& a = b.anchors[e.anchor];
      if (e.prologue)
        roots.insert(roots.end(), a.source.begin(), a.source.end());
      if (e.epilogue)
        for (int64_t root : stores[e.anchor]) {
          const auto& c = b.roots.at(root).components;
          roots.insert(roots.end(), c.begin(), c.end());
        }
    }
    return roots;
  };
  std::vector<std::set<int64_t>> prior(packed.size());
  for (size_t p = 0; p < packed.size(); ++p) {
    std::set<int64_t> present;
    for (const auto& e : packed[p].endpoints) present.insert(e.anchor);
    for (int64_t a : detail::anchor_ordinals(graph, read_roots(packed[p])))
      if (!present.count(a)) prior[p].insert(a);
  }
  std::set<int64_t> output_roots(b.outputs.begin(), b.outputs.end());
  std::vector<bool> aliased(b.anchors.size());
  std::vector<int64_t> last_read(b.anchors.size(), -1);
  for (size_t a = 0; a < b.anchors.size(); ++a)
    aliased[a] = output_roots.count(b.anchors[a].result.root);
  for (size_t p = 0; p < prior.size(); ++p)
    for (int64_t a : prior[p]) last_read[a] = static_cast<int64_t>(p);
  // Executed products of one transform interval of anchor `a`.
  auto transformed = [&](int64_t a, int64_t stages) {
    int64_t components = static_cast<int64_t>(b.anchors[a].source.size());
    int64_t radix = out.schedules[a].radix ? out.schedules[a].radix : 2;
    int64_t log_radix = 0;
    for (int64_t r = radix; r > 1; r >>= 1) ++log_radix;
    int64_t per_row = radix == 2
                          ? n / 2 * stages
                          : n / radix * (stages / log_radix) * digit(radix);
    return components * rows * batches * per_row;
  };
  auto tables_of = [&](const detail::Step& s) {
    std::set<int32_t> found;
    for (const auto& e : s.endpoints) {
      if (!e.transform) continue;
      const Operation& op = region.operations[b.anchors[e.anchor].operation];
      auto a = access::of(
          op.name, static_cast<int64_t>(op.operands.size()), op.facts);
      for (int32_t i :
           a->operands_of({access::Role::parameters, access::Role::table}))
        found.insert(op.operands[i]);
    }
    return std::vector<int32_t>(found.begin(), found.end());
  };
  for (size_t p = 0; p < packed.size(); ++p) {
    const detail::Step& s = packed[p];
    Kernel k;
    k.tables = tables_of(s);
    const auto& e0 = s.endpoints.front();
    for (const auto& e : s.endpoints)
      k.endpoints.push_back({e.anchor,
                             e.start,
                             e.end,
                             e.tiled,
                             e.prologue,
                             e.epilogue,
                             e.transform});
    std::set<int64_t> writes;
    for (const auto& e : s.endpoints) {
      bool emitted =
          !e.epilogue || last_read[e.anchor] > static_cast<int64_t>(p);
      if (emitted && !(aliased[e.anchor] && e.epilogue))
        writes.insert(e.anchor);
    }
    std::set<int64_t> scratch_reads(prior[p]);
    for (const auto& e : s.endpoints)
      if (!e.prologue) scratch_reads.insert(e.anchor);
    k.scratch_reads.assign(scratch_reads.begin(), scratch_reads.end());
    k.scratch_writes.assign(writes.begin(), writes.end());
    if (s.native) {
      k.native = true;
      k.anchor = e0.anchor;
      k.start = e0.start;
      k.end = e0.end;
      k.whole = out.schedules[e0.anchor].whole;
      k.modmuls = transformed(e0.anchor, k.whole ? log_n : e0.end - e0.start);
      out.kernels.push_back(k);
      continue;
    }
    std::vector<int32_t> roots = read_roots(s);
    for (const auto& e : s.endpoints) {
      const auto& reuse = b.anchors[e.anchor].reuse;
      if (e.epilogue) roots.insert(roots.end(), reuse.begin(), reuse.end());
      if (e.epilogue)
        for (int64_t root : stores[e.anchor]) {
          k.writes.push_back(root);
          k.stored_components +=
              static_cast<int64_t>(b.roots.at(root).components.size());
        }
    }
    k.reads = reads_of(roots);
    Usage usage = usage_of(s.endpoints);
    k.sites = usage.sites;
    k.loads = usage.loads;
    // Transform products at their executed count, the other sites once per
    // coefficient position of a register lane.
    int64_t lane_count = lanes(endpoint_of(e0));
    int64_t expression_sites = usage.sites;
    for (const auto& e : s.endpoints) {
      if (!e.transform) continue;
      Endpoint part = endpoint_of(e);
      expression_sites -= static_cast<int64_t>(part.source.size()) *
                          transform_sites(part, bits, lane_count);
      k.modmuls += transformed(e.anchor, e.end - e.start);
    }
    k.modmuls += expression_sites / lane_count * rows * batches * n;
    bool radix2 = e0.transform && out.schedules[e0.anchor].radix == 0;
    k.elements = step_elements(e0.transform ? e0.end - e0.start : -1,
                               e0.tiled,
                               bits,
                               usage.loads,
                               capability);
    auto [width, spacing] =
        detail::partition(e0, log_n, b.anchors[e0.anchor].inverse);
    int64_t programs =
        radix2        ? radix2_geometry(n, e0.end - e0.start, k.elements).first
        : spacing < 0 ? n / width
                      : (n / width + 127) / 128;
    k.grid = {programs, batches, rows};
    k.warps = radix2 ? radix2_warps(n,
                                    e0.end - e0.start,
                                    k.elements,
                                    bits,
                                    usage.loads,
                                    capability)
                     : 4;
    out.kernels.push_back(k);
  }
  return out;
}

inline Plan plan(const Region& region,
                 int64_t itemsize,
                 const Capability& capability = kTriton) {
  std::string error;
  auto bound = bind(region, capability, error);
  if (!bound) {
    Plan out;
    out.error = std::move(error);
    return out;
  }
  return plan_bound(region, *bound, itemsize, capability);
}

}  // namespace fhelium::fusion

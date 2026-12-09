#pragma once

// Generated fusion kernels: the capability of a code generator and the static
// resources of the kernels it generates for a fused region.
//
// A region's residue expressions form a DAG of nodes (loads, arithmetic,
// index changes, accumulation loops and anchors, the results of NTT
// transforms). A generated NTT kernel runs one step: a sequence of endpoints,
// each the prologue (the expressions an anchor's transform reads), a stage
// interval of the transform and the epilogue (the expressions stored from its
// result) of one anchor. The resources of a step are the sum of the resources
// of its endpoints, because every endpoint evaluates its expressions with its
// own common-subexpression scope, plus the loads of the earlier anchors that
// its expressions read. Code generation and region partitioning use the same
// functions. Depends only on the C++ standard library.

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace fhelium::fusion {

// What a generated kernel computes from an access of one axis and class
// (fhelium/access.h): inside the kernel from a value produced in it, only
// from a value stored before the kernel starts, or not at all.
enum class Support : uint8_t { none, input, kernel };

struct Capability {
  // Static Montgomery call sites (multiplications and reductions) per kernel.
  int64_t montgomery_sites;
  // Threads of a full program and coefficient values that the loads of one
  // program may hold in registers.
  int64_t threads;
  int64_t load_elements;
  // Smallest program size of a stage interval.
  int64_t min_elements;
  // Registers per thread for residues loaded ahead of their use.
  int64_t held_registers;
  int64_t max_warps;
  // Index-role tables one generated coefficient gather reads: 1 is an
  // unsigned permutation; 2 adds the sign table of a signed permutation.
  int64_t gather_tables;
  // Endpoints per generated kernel, 0 for no bound.
  int64_t max_endpoints = 0;
  // Smallest transform extent of generated endpoints.
  int64_t min_transform = 256;
  // Executed instructions per thread of a pointwise kernel and of a kernel
  // with transform endpoints: coefficients of its Montgomery sites, of its
  // input, output and table pointers and a constant.
  std::array<double, 3> pointwise_instructions{};
  std::array<double, 3> endpoint_instructions{};
};

// The Triton code generator. A full program runs on 256 threads, each holding
// 32 bytes of coefficients per register round; loads may hold 16384 values
// per program; a thread keeps half of its 255 addressable registers for
// residues loaded ahead of their use. The instruction coefficients are least
// squares of the PTX instructions per thread of 820 compiled kernels of
// ResNet-20, BERT-base and attention regions.
inline constexpr Capability kTriton = [] {
  Capability c{};
  c.montgomery_sites = 100;
  c.threads = 256;
  c.load_elements = 16384;
  c.min_elements = 512;
  c.held_registers = 128;
  c.max_warps = 8;
  c.gather_tables = 1;
  c.pointwise_instructions = {9.15, 81.81, -134.99};
  c.endpoint_instructions = {14.22, 60.67, 314.55};
  return c;
}();

// Expression nodes. `input`, `indexed_input` and `table_input` load a
// coefficient of a region input; `gather` evaluates its argument at the
// coefficient that an index table gives; `compact` evaluates argument 0 at
// the stored position of a compressed row and argument 1 at position 0;
// `loop` accumulates `count` iterations (data: count, component, width; args:
// width initial values, then width iteration values that read `carry`);
// `anchor` is component data[1] of the result of anchor data[0].
enum class Op : uint8_t {
  input,
  indexed_input,
  table_input,
  seeded,
  gather,
  compact,
  loop,
  carry,
  select,
  anchor,
  multiply,
  to_montgomery,
  from_montgomery,
  add_lazy,
  add,
  subtract,
  negate,
};

struct Node {
  Op op;
  std::vector<int32_t> args;
  std::vector<int64_t> data;
};

// Nodes in topological order; equal expressions are one node.
struct Graph {
  std::vector<Node> nodes;
};

struct Usage {
  int64_t sites = 0;  // Montgomery call sites
  int64_t loads = 0;  // coefficient loads at the program's index
};

inline bool montgomery_site(Op op) {
  return op == Op::multiply || op == Op::to_montgomery ||
         op == Op::from_montgomery;
}

// Sites and loads of expressions evaluated in one scope: an expression
// evaluated again at the same coefficient position is not emitted again.
class Scope {
 public:
  explicit Scope(const Graph& graph) : graph_(&graph) {}

  // Evaluates `node` at the coefficient index of register lane `lane`.
  void add(int32_t node, int64_t lane = 0) {
    visit(node, lane == 0 ? kIndex : derive({-2, lane}, kIndex, true));
  }
  const Usage& usage() const { return usage_; }

 private:
  // Coefficient positions: the program's index, a position derived from it
  // (loads count), a gathered position or position 0 (loads do not count).
  static constexpr int64_t kIndex = 0;
  static constexpr int64_t kConstant = -1;

  bool counted(int64_t context) const {
    return context == kIndex || derived_.count(context);
  }

  // The position named by `key` (the deriving node's identity) relative to
  // `context`.
  int64_t derive(std::vector<int64_t> key, int64_t context, bool loads) {
    key.push_back(context);
    auto [it, inserted] = contexts_.try_emplace(
        std::move(key), static_cast<int64_t>(contexts_.size()) + 1);
    if (inserted && loads) derived_.insert(it->second);
    return it->second;
  }

  void visit(int32_t id, int64_t context) {
    const Node& node = graph_->nodes[id];
    if (node.op == Op::anchor || node.op == Op::carry) return;
    if (!seen_.insert({id, context}).second) return;
    switch (node.op) {
      case Op::loop: {
        int64_t width = node.data[2];
        std::vector<int32_t> args(node.args);
        if (!loops_.insert({args, node.data[0], context}).second) return;
        for (int64_t c = 0; c < width; ++c) visit(node.args[c], context);
        Scope body(*graph_);
        body.contexts_ = contexts_;
        body.derived_ = derived_;
        for (int64_t c = 0; c < width; ++c)
          body.visit(node.args[width + c], context);
        usage_.sites += body.usage_.sites;
        usage_.loads += body.usage_.loads;
        return;
      }
      case Op::gather:
        usage_.loads += counted(context);
        // Each gather names its own gathered position.
        visit(node.args[0], derive({-1, id}, context, false));
        return;
      case Op::compact:
        // A compressed position depends only on the layout.
        visit(node.args[0], derive(node.data, context, counted(context)));
        if (node.args.size() > 1) visit(node.args[1], kConstant);
        return;
      default:
        break;
    }
    for (int32_t arg : node.args) visit(arg, context);
    usage_.sites += montgomery_site(node.op);
    switch (node.op) {
      case Op::input:
      case Op::indexed_input:
      case Op::table_input:
        usage_.loads += counted(context);
        break;
      default:
        break;
    }
  }

  const Graph* graph_;
  Usage usage_;
  std::set<std::pair<int32_t, int64_t>> seen_;
  std::set<std::tuple<std::vector<int32_t>, int64_t, int64_t>> loops_;
  std::map<std::vector<int64_t>, int64_t> contexts_;
  std::set<int64_t> derived_;
};

// Whether an anchor is reachable from `node`.
inline bool anchored(const Graph& graph, int32_t node) {
  std::vector<int32_t> stack{node};
  std::set<int32_t> seen;
  while (!stack.empty()) {
    int32_t id = stack.back();
    stack.pop_back();
    if (!seen.insert(id).second) continue;
    const Node& n = graph.nodes[id];
    if (n.op == Op::anchor) return true;
    stack.insert(stack.end(), n.args.begin(), n.args.end());
  }
  return false;
}

// The anchors (as anchor nodes) reachable from `roots`.
inline std::set<int32_t> anchors(const Graph& graph,
                                 const std::vector<int32_t>& roots) {
  std::set<int32_t> found, seen;
  std::vector<int32_t> stack(roots);
  while (!stack.empty()) {
    int32_t id = stack.back();
    stack.pop_back();
    if (!seen.insert(id).second) continue;
    const Node& n = graph.nodes[id];
    if (n.op == Op::anchor)
      found.insert(id);
    else
      stack.insert(stack.end(), n.args.begin(), n.args.end());
  }
  return found;
}

// One anchor's part of a step. `source` holds the component expressions the
// transform reads (evaluated when `prologue`); `stores` the component
// expressions of each value stored from its result (when `epilogue`);
// `reuse` the components of the value whose reused rows a forward transform
// returns unchanged.
struct Endpoint {
  int64_t anchor = 0;
  bool prologue = false;
  bool transform = false;
  bool epilogue = false;
  int64_t stages = 0;
  int64_t radix = 2;
  bool tiled = false;
  bool standard_input = false;  // coefficient standard to NTT Montgomery
  bool inverse = false;
  bool to_standard = false;  // NTT Montgomery to coefficient standard
  std::vector<int32_t> source;
  std::vector<std::vector<int32_t>> stores;
  std::vector<int32_t> reuse;
};

// Butterfly stages per register round for residues of `itemsize` bytes: a
// round holds 32 bytes.
inline int64_t round_bits(int64_t itemsize) {
  int64_t bits = 0;
  for (int64_t lanes = 32 / itemsize; lanes > 1; lanes >>= 1) ++bits;
  return bits;
}

// Montgomery multiplications of one component through `stages` radix-2
// stages held in 2^bits register vectors: each stage multiplies half of
// them by a twiddle.
inline int64_t butterflies(int64_t stages, int64_t bits) {
  int64_t held = std::min(bits, stages);
  return held > 0 ? stages << (held - 1) : 0;
}

// Montgomery multiplications of one radix-r digit (r = 4, 8, 16) on r
// values: r - 1 twiddle products and the products of the cyclic convolution
// (one per radix-4 kernel, and couplings by roots between radix-4 kernels).
inline int64_t digit(int64_t radix) {
  int64_t cyclic = radix == 4 ? 1 : radix == 8 ? 5 : 17;
  return radix - 1 + cyclic;
}

// Montgomery multiplications of one component through `stages` stages: a
// radix-2 interval multiplies half of its 2^bits register vectors per stage;
// a fixed-radix interval runs stages / log2(r) digits on every group of r of
// its `lanes` register lanes.
inline int64_t transform_sites(const Endpoint& e, int64_t bits, int64_t lanes) {
  if (e.radix == 2) return butterflies(e.stages, bits);
  int64_t log_radix = 0;
  for (int64_t r = e.radix; r > 1; r >>= 1) ++log_radix;
  return e.stages / log_radix * digit(e.radix) *
         std::max<int64_t>(1, lanes / e.radix);
}

// Register lanes of a step: a radix-2 or tiled program evaluates its
// expressions once at a vector index; an untiled fixed-radix program keeps one
// coefficient index per lane of its first transform's 2^stages lanes.
inline int64_t lanes(const Endpoint& first) {
  if (!first.transform || first.radix == 2 || first.tiled) return 1;
  return int64_t{1} << first.stages;
}

// Usage of one endpoint in a step whose programs have `lanes` register lanes.
// `block` is whether the step's first endpoint is a radix-2 transform, whose
// program covers one block of coefficients: stored values that read no anchor
// are then evaluated over that block in parts with their own scope and loads
// outside the program's index.
template <class MakeScope, class IsAnchored>
inline Usage endpoint_usage(const Graph& graph,
                            const Endpoint& e,
                            int64_t bits,
                            bool block,
                            int64_t lanes,
                            MakeScope makeScope,
                            IsAnchored isAnchored) {
  auto scope = makeScope();
  Usage own;
  int64_t components = static_cast<int64_t>(e.source.size());
  if (e.prologue) {
    for (int64_t lane = 0; lane < lanes; ++lane)
      for (int32_t node : e.source) scope.add(node, lane);
    if (e.transform && e.standard_input) own.sites += components * lanes;
  } else {
    own.loads += components * lanes;
  }
  if (e.transform) own.sites += components * transform_sites(e, bits, lanes);
  if (e.epilogue && e.transform && e.inverse)
    own.sites += components * lanes * (1 + e.to_standard);
  if (e.epilogue) {
    auto flat = makeScope();
    for (int64_t lane = 0; lane < lanes; ++lane)
      for (const auto& value : e.stores) {
        bool contiguous =
            block && !std::any_of(value.begin(), value.end(), [&](int32_t n) {
              return isAnchored(n);
            });
        for (int32_t node : value)
          contiguous ? flat.add(node) : scope.add(node, lane);
      }
    own.sites += flat.usage().sites;
    if (!e.reuse.empty()) {
      auto reader = makeScope();
      for (int64_t lane = 0; lane < lanes; ++lane)
        for (int32_t node : e.reuse) reader.add(node, lane);
      own.sites += reader.usage().sites;
      own.loads += reader.usage().loads;
    }
  }
  own.sites += scope.usage().sites;
  own.loads += scope.usage().loads;
  return own;
}

inline Usage endpoint(const Graph& graph,
                      const Endpoint& e,
                      int64_t bits,
                      bool block,
                      int64_t lanes = 1) {
  return endpoint_usage(
      graph,
      e,
      bits,
      block,
      lanes,
      [&] { return Scope(graph); },
      [&](int32_t node) { return anchored(graph, node); });
}

// Usage of a generated step: its endpoints and the loads of the earlier
// anchors its prologues and epilogues read.
inline Usage step(const Graph& graph,
                  const std::vector<Endpoint>& endpoints,
                  int64_t bits) {
  Usage total;
  if (endpoints.empty()) return total;
  const Endpoint& first = endpoints.front();
  bool block = first.transform && first.radix == 2;
  int64_t count = lanes(first);
  std::set<int64_t> present;
  std::vector<int32_t> read;
  for (const Endpoint& e : endpoints) {
    present.insert(e.anchor);
    if (e.prologue) read.insert(read.end(), e.source.begin(), e.source.end());
    if (e.epilogue)
      for (const auto& value : e.stores)
        read.insert(read.end(), value.begin(), value.end());
    Usage u = endpoint(graph, e, bits, block, count);
    total.sites += u.sites;
    total.loads += u.loads;
  }
  for (int32_t node : anchors(graph, read))
    total.loads += count * !present.count(graph.nodes[node].data[0]);
  return total;
}

// Usage of a pointwise kernel that evaluates `roots` in one scope.
inline Usage pointwise(const Graph& graph, const std::vector<int32_t>& roots) {
  Scope scope(graph);
  for (int32_t node : roots) scope.add(node);
  return scope.usage();
}

// Program size, at most `elements` (default: a full program), whose `loads`
// coefficient loads fit the load budget.
inline int64_t radix2_elements(int64_t loads,
                               int64_t bits,
                               int64_t elements = 0,
                               const Capability& c = kTriton) {
  if (elements == 0) elements = c.threads << bits;
  while (elements > 128 && elements * loads > c.load_elements) elements /= 2;
  return elements;
}

// Smallest program size of one `stages`-stage interval: a column interval
// keeps at least 2^bits lanes so that its loads span whole sectors.
inline int64_t radix2_program(int64_t stages,
                              bool tiled,
                              int64_t bits,
                              const Capability& c = kTriton) {
  int64_t ceiling = c.threads << bits;
  if (tiled) return std::min(c.min_elements, ceiling);
  return std::min(ceiling,
                  std::max(c.min_elements, int64_t{1} << (bits + stages)));
}

// Programs and lanes of one radix-2 interval of `stages` stages; a lane is a
// tile or column of 2^stages coefficients.
inline std::pair<int64_t, int64_t> radix2_geometry(int64_t n,
                                                   int64_t stages,
                                                   int64_t elements) {
  int64_t groups = n >> stages;
  int64_t lanes = std::max<int64_t>(1, std::min(elements >> stages, groups));
  return {groups / lanes, lanes};
}

// Warps of one program: every thread holds at least one register slot, and
// the residues its loads may hold ahead of use, 2^(3-bits) registers each,
// stay within the held registers per thread.
inline int64_t radix2_warps(int64_t n,
                            int64_t stages,
                            int64_t elements,
                            int64_t bits,
                            int64_t loads,
                            const Capability& c = kTriton) {
  int64_t lanes = radix2_geometry(n, stages, elements).second;
  int64_t slots = lanes << (stages - std::min(bits, stages));
  int64_t held = ((elements * loads << (3 - bits)) + c.held_registers - 1) /
                 c.held_registers;
  int64_t warps = (std::max(slots, held) + 31) / 32;
  int64_t power = 1;
  while (power < warps) power <<= 1;
  return std::min(c.max_warps, power);
}

// Program size of a step whose first endpoint is a radix-2 interval of
// `stages` stages (or no transform, `stages` < 0) with `loads` loads.
inline int64_t step_elements(int64_t stages,
                             bool tiled,
                             int64_t bits,
                             int64_t loads,
                             const Capability& c = kTriton) {
  int64_t elements = radix2_elements(
      1, bits, stages < 0 ? 0 : radix2_program(stages, tiled, bits, c), c);
  return radix2_elements(loads, bits, elements, c);
}

}  // namespace fhelium::fusion

#pragma once

// Access patterns of RNS and NTT operations.
//
// Residue values are stored as [component?, *batch, row, coefficient]. For
// every operand, an operation declares how its result reads that operand on
// each of the four axes, and, when every result component is an expression
// of operand components at one coefficient, row and batch position, that
// expression (the body). The compiler derives fusion legality from these
// declarations and a code generator's capability (fhelium/fusion.h); code
// generation reads the bodies. Depends only on the C++ standard library.

#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace fhelium::access {

enum class Axis : uint8_t { component, batch, row, coefficient };

// How result position i of one axis reads an operand on that axis.
enum class Class : uint8_t {
  // Position i; an operand extent of 1 broadcasts.
  elementwise,
  // Position i + offset of a larger operand axis: a component selection, the
  // reused rows of a transform, a key digit's consecutive Q rows, or result
  // component j of a pack read from operand j.
  view,
  // Every position of the axis at the same other indices: components of a
  // tensor product, rows of a basis conversion, batch entries of a sum.
  mix,
  // Coefficient axis only: every coefficient of the row through a staged
  // butterfly network.
  transform,
  // Position pi(i): coefficients through an index table or a compression
  // layout, rows through a non-consecutive row list.
  gather,
  // The operand has no such axis (a plaintext row has no component axis,
  // RNS parameters have no coefficient axis).
  absent,
};

// `data` residue bundles, `compact` compressed plaintext rows, `key` digits
// of an evaluation key, `parameters` per-row modulus constants, `table`
// transform tables, `index` per-coefficient index or sign tables, `seed` the
// seed rows of a seeded key, `reuse` an NTT value whose rows give result rows
// of a forward transform.
enum class Role : uint8_t {
  data,
  compact,
  key,
  parameters,
  table,
  index,
  seed,
  reuse
};

struct Operand {
  Role role;
  std::array<Class, 4> axes;   // by Axis
  int32_t index_operand = -1;  // operand holding pi of a coefficient gather
};

// Result layouts named by their access: `same` keeps the first data
// operand's layout; `select` removes the component axis; `pack` stacks
// single-component operands; `key_product` forms two components from one
// digit row; `component_product` forms three components from two
// two-component operands; `transform`, `permute` and `reduce_rows` transform,
// gather and mix along the coefficient and row axes.
enum class Layout : uint8_t {
  same,
  select,
  pack,
  key_product,
  component_product,
  transform,
  permute,
  reduce_rows,
};

// Residue expressions. Arithmetic is modulo the row's prime q: `add` and
// `subtract` give residues in [0, q), `add_lazy` adds without the final
// reduction, `multiply` is the Montgomery product x y R^-1 and
// `to_montgomery`/`from_montgomery` multiply by R and R^-1. `load` reads
// component data[1] of operand data[0]; `compact` reads the compressed
// plaintext entry of the current coefficient from its arguments, with
// data[0] the compression layout (cyclic, contiguous, strided sparse).
enum class Op : uint8_t {
  load,
  compact,
  multiply,
  to_montgomery,
  from_montgomery,
  add_lazy,
  add,
  subtract,
  negate,
};

struct Expr {
  Op op;
  std::vector<Expr> args;
  std::vector<int64_t> data;
};

// Result components.
using Body = std::vector<Expr>;

// Attribute values that select an operation instance's access and body.
struct Facts {
  int64_t component = -1;            // extract_component
  std::string compression_layout;    // compressed plaintexts
  std::string polynomial_domain;     // plaintext sums
  int64_t reuse_start = -1;          // forward transforms with reused rows
  int64_t parameter_names = -1;      // row-mixing operations
  bool key_rows_consecutive = true;  // key digit products
};

struct Access {
  std::vector<Operand> operands;
  Layout layout = Layout::same;
  // The result is component `component` of operand 0.
  int64_t component = -1;
  // Every result component as a residue expression of operand components;
  // empty when the layout is computed otherwise (transform, permute,
  // reduce_rows) or the instance's attributes select semantics that a body
  // does not express.
  bool expressed = false;
  // Whether the data operands after the first are plaintext rows without a
  // component axis.
  bool plaintext = false;

  std::vector<int32_t> operands_of(std::initializer_list<Role> roles) const {
    std::vector<int32_t> found;
    for (size_t i = 0; i < operands.size(); ++i)
      for (Role role : roles)
        if (operands[i].role == role) found.push_back(static_cast<int32_t>(i));
    return found;
  }
};

inline constexpr std::array<std::string_view, 3> kCompressionLayouts{
    "cyclic", "contiguous", "strided_sparse"};

namespace detail {

constexpr Class E = Class::elementwise, V = Class::view, M = Class::mix,
                T = Class::transform, G = Class::gather, A = Class::absent;

inline Operand data(Class component = E, Class row = E, Class coefficient = E) {
  return {Role::data, {component, E, row, coefficient}};
}
inline Operand parameters() { return {Role::parameters, {A, A, E, A}}; }
inline Operand mixed_parameters() { return {Role::parameters, {A, A, M, A}}; }
inline Operand table() { return {Role::table, {A, A, E, T}}; }
inline Operand index() { return {Role::index, {A, A, A, E}}; }

inline Expr load(int64_t operand, int64_t component = 0) {
  return {Op::load, {}, {operand, component}};
}
inline Expr apply(Op op, std::vector<Expr> args) {
  return {op, std::move(args), {}};
}

inline bool starts(std::string_view name, std::string_view prefix) {
  return name.substr(0, prefix.size()) == prefix;
}

}  // namespace detail

// Access of one instance of operation `name` with `operand_count` operands,
// or nullopt when the operation declares none.
inline std::optional<Access> of(std::string_view name,
                                int64_t operand_count,
                                const Facts& facts) {
  using namespace detail;
  Access a;
  auto elementwise = [&](int64_t arity) {
    for (int64_t i = 0; i < arity; ++i) a.operands.push_back(data());
    a.operands.push_back(parameters());
    a.expressed = true;
    return a;
  };
  if (name == "fhelium_rns.add_standard" ||
      name == "fhelium_rns.subtract_standard" ||
      name == "fhelium_rns.montgomery_multiply" ||
      name == "fhelium_rns.add_montgomery_lazy")
    return elementwise(2);
  if (name == "fhelium_rns.negate_standard" ||
      name == "fhelium_rns.standard_to_montgomery" ||
      name == "fhelium_rns.montgomery_to_standard")
    return elementwise(1);
  if (name == "fhelium_rns.multiply_plaintext" ||
      name == "fhelium_rns.add_plaintext") {
    a.operands = {data(), data(A), parameters()};
    a.plaintext = true;
    // A generated plaintext sum adds NTT/Montgomery rows only.
    a.expressed = name == "fhelium_rns.multiply_plaintext" ||
                  facts.polynomial_domain == "ntt";
    return a;
  }
  if (name == "fhelium_rns.add_compressed_plaintext" ||
      name == "fhelium_rns.multiply_compressed_plaintext") {
    a.operands.push_back(data());
    for (int64_t i = 1; i + 1 < operand_count; ++i)
      a.operands.push_back({Role::compact, {A, E, E, G}});
    a.operands.push_back(parameters());
    a.plaintext = true;
    // The strided-sparse layout reads its implicit entries from a second
    // compact operand.
    a.expressed =
        (facts.compression_layout == "strided_sparse") == (operand_count == 4);
    return a;
  }
  if (name == "fhelium_rns.key_switch_digit_product") {
    Class rows = facts.key_rows_consecutive ? V : G;
    a.operands = {data(A), {Role::key, {E, E, rows, E}}, parameters()};
    if (operand_count > 3) a.operands.push_back({Role::seed, {A, A, rows, E}});
    a.layout = Layout::key_product;
    a.expressed = true;
    return a;
  }
  if (name == "fhelium_rns.tensor_product") {
    a.operands = {data(M), data(M), parameters()};
    a.layout = Layout::component_product;
    a.expressed = true;
    return a;
  }
  if (name == "fhelium_rns.extract_component") {
    a.operands = {data(V)};
    a.layout = Layout::select;
    a.component = facts.component;
    a.expressed = true;
    return a;
  }
  if (name == "fhelium_rns.pack_two_components" ||
      name == "fhelium_rns.pack_three_components") {
    a.operands.assign(name == "fhelium_rns.pack_two_components" ? 2 : 3,
                      data(V));
    a.layout = Layout::pack;
    a.expressed = true;
    return a;
  }
  if (name == "fhelium_rns.rescale" || name == "fhelium_rns.moddown_qp_to_q" ||
      name == "fhelium_rns.moddown_ntt_qp_to_q" ||
      name == "fhelium_rns.moddown_add_rescale") {
    int64_t tables =
        facts.parameter_names >= 0 ? facts.parameter_names : operand_count - 1;
    for (int64_t i = 0; i < operand_count - tables; ++i)
      a.operands.push_back(data(E, M));
    for (int64_t i = 0; i < tables; ++i)
      a.operands.push_back(mixed_parameters());
    a.layout = Layout::reduce_rows;
    return a;
  }
  if (name == "fhelium_rns.coefficient_automorphism") {
    a.operands = {data(E, E, G), parameters(), index(), index()};
    a.operands[0].index_operand = 2;
    a.layout = Layout::permute;
    return a;
  }
  if (name == "fhelium_ntt.automorphism") {
    a.operands = {data(E, E, G), index()};
    a.operands[0].index_operand = 1;
    a.layout = Layout::permute;
    return a;
  }
  if (starts(name, "fhelium_ntt.")) {
    a.operands.push_back(data(E, E, T));
    if (facts.reuse_start >= 0)
      a.operands.push_back({Role::reuse, {E, E, V, E}});
    a.operands.push_back(parameters());
    while (static_cast<int64_t>(a.operands.size()) < operand_count)
      a.operands.push_back(table());
    a.layout = Layout::transform;
    return a;
  }
  return std::nullopt;
}

// Result components of an expressed instance; `counts` gives the component
// count of every operand position (0 for operands without data).
inline Body body(std::string_view name,
                 int64_t operand_count,
                 const Facts& facts,
                 const std::vector<int64_t>& counts) {
  using namespace detail;
  auto each = [&](auto component) {
    Body out;
    for (int64_t c = 0; c < counts[0]; ++c) out.push_back(component(c));
    return out;
  };
  // Single-component operands broadcast over the first operand's components.
  auto at = [&](int64_t operand, int64_t c) {
    return load(operand, counts[operand] > 1 ? c : 0);
  };
  auto elementwise = [&](Op op, int64_t arity) {
    return each([&](int64_t c) {
      std::vector<Expr> args;
      for (int64_t i = 0; i < arity; ++i) args.push_back(at(i, c));
      return apply(op, std::move(args));
    });
  };
  auto first_component = [&](Expr zero) {
    Body out{std::move(zero)};
    for (int64_t c = 1; c < counts[0]; ++c) out.push_back(load(0, c));
    return out;
  };
  if (name == "fhelium_rns.add_standard") return elementwise(Op::add, 2);
  if (name == "fhelium_rns.subtract_standard")
    return elementwise(Op::subtract, 2);
  if (name == "fhelium_rns.montgomery_multiply")
    return elementwise(Op::multiply, 2);
  if (name == "fhelium_rns.add_montgomery_lazy")
    return elementwise(Op::add_lazy, 2);
  if (name == "fhelium_rns.negate_standard") return elementwise(Op::negate, 1);
  if (name == "fhelium_rns.standard_to_montgomery")
    return elementwise(Op::to_montgomery, 1);
  if (name == "fhelium_rns.montgomery_to_standard")
    return elementwise(Op::from_montgomery, 1);
  // c'_j = c_j p R^-1.
  if (name == "fhelium_rns.multiply_plaintext")
    return each(
        [&](int64_t c) { return apply(Op::multiply, {load(0, c), load(1)}); });
  // c'_0 = c_0 + p, keeping the lazy range.
  if (name == "fhelium_rns.add_plaintext")
    return first_component(apply(Op::add_lazy, {load(0), load(1)}));
  if (name == "fhelium_rns.add_compressed_plaintext" ||
      name == "fhelium_rns.multiply_compressed_plaintext") {
    int64_t layout = 0;
    while (kCompressionLayouts[layout] != facts.compression_layout) ++layout;
    Expr expanded{Op::compact, {}, {layout}};
    for (int64_t i = 1; i + 1 < operand_count; ++i)
      expanded.args.push_back(load(i));
    // c'_j = c_j u R^-1.
    if (name == "fhelium_rns.multiply_compressed_plaintext")
      return each([&](int64_t c) {
        return apply(Op::multiply, {load(0, c), expanded});
      });
    // c'_0 = c_0 + u for an NTT/Montgomery plaintext, c_0 + u R^-1 otherwise.
    Expr term = facts.polynomial_domain == "ntt"
                    ? expanded
                    : apply(Op::from_montgomery, {expanded});
    return first_component(apply(Op::add, {load(0), term}));
  }
  // (d k_0 R^-1, d k_1 R^-1).
  if (name == "fhelium_rns.key_switch_digit_product")
    return {apply(Op::multiply, {load(0), load(1, 0)}),
            apply(Op::multiply, {load(0), load(1, 1)})};
  // (a_0 b_0, a_0 b_1 + a_1 b_0, a_1 b_1) with a lazy middle sum.
  if (name == "fhelium_rns.tensor_product") {
    auto product = [](int64_t i, int64_t j) {
      return apply(Op::multiply, {load(0, i), load(1, j)});
    };
    return {product(0, 0),
            apply(Op::add_lazy, {product(0, 1), product(1, 0)}),
            product(1, 1)};
  }
  if (name == "fhelium_rns.extract_component")
    return {load(0, facts.component)};
  if (name == "fhelium_rns.pack_two_components") return {load(0), load(1)};
  if (name == "fhelium_rns.pack_three_components")
    return {load(0), load(1), load(2)};
  return {};
}

}  // namespace fhelium::access

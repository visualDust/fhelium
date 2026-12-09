// Python extension for the cost model (fhelium-compiler/Cost/Model.h): work
// graphs from NumPy columns, prices of a compute device, estimates that run
// without the GIL, and the provider of operation work that compiler passes
// query (fhelium-compiler/Cost/Graph.h).

#include "fhelium-compiler/Cost/Graph.h"
#include "fhelium-compiler/Cost/Model.h"
#include "fhelium/access.h"
#include "fhelium/fusion.h"
#include "fhelium/fusion_plan.h"
#include "fhelium/key_layouts.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cmath>

namespace nanobind::detail {
// Providers come from the compiler library built without RTTI. Expose the
// registered interface type when converting its shared pointers to Python.
template <>
struct type_hook<fhelium::cost::Provider> {
  static const std::type_info* get(fhelium::cost::Provider*) {
    return &typeid(fhelium::cost::Provider);
  }
};
}  // namespace nanobind::detail

namespace nb = nanobind;
using namespace fhelium::cost;

namespace {

template <typename T>
using Column = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
std::vector<T> column(const nb::dict& columns, const char* key) {
  if (!columns.contains(key)) return {};
  const auto array = nb::cast<Column<T>>(columns[key]);
  return std::vector<T>(array.data(), array.data() + array.shape(0));
}

template <typename T>
nb::object array(std::vector<T>&& values) {
  auto* held = new std::vector<T>(std::move(values));
  nb::capsule owner(
      held, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
      held->data(), {held->size()}, owner));
}

WorkGraph graph_of(const nb::dict& c) {
  WorkGraph g;
  g.strings = nb::cast<std::vector<std::string>>(c["strings"]);
  g.kind = column<int8_t>(c, "kind");
  g.kernel = column<int64_t>(c, "kernel");
  g.variant = column<int64_t>(c, "variant");
  g.blocks = column<int64_t>(c, "blocks");
  g.threads = column<int64_t>(c, "threads");
  g.shared_bytes = column<int64_t>(c, "shared_bytes");
  g.registers = column<int64_t>(c, "registers");
  g.modmul32 = column<int64_t>(c, "modmul32");
  g.modmul64 = column<int64_t>(c, "modmul64");
  g.other_ops = column<int64_t>(c, "other_ops");
  g.instructions = column<int64_t>(c, "instructions");
  g.device = column<int64_t>(c, "device");
  g.stream = column<int64_t>(c, "stream");
  g.access_end = column<int64_t>(c, "access_end");
  g.role = column<int8_t>(c, "role");
  g.value = column<int64_t>(c, "value");
  g.address = column<int64_t>(c, "address");
  g.read = column<int64_t>(c, "read");
  g.write = column<int64_t>(c, "write");
  g.sectors = column<int64_t>(c, "sectors");
  g.requests = column<int64_t>(c, "requests");
  g.allocation_bytes = column<int64_t>(c, "allocation_bytes");
  g.edge_from = column<int64_t>(c, "edge_from");
  g.edge_to = column<int64_t>(c, "edge_to");
  g.life_bytes = column<int64_t>(c, "life_bytes");
  g.life_start = column<int64_t>(c, "life_start");
  g.life_end = column<int64_t>(c, "life_end");
  g.life_storage = column<int8_t>(c, "life_storage");
  return g;
}

nb::dict columns_of(WorkGraph&& g) {
  nb::dict c;
  c["strings"] = nb::cast(g.strings);
  c["kind"] = array(std::move(g.kind));
  c["kernel"] = array(std::move(g.kernel));
  c["variant"] = array(std::move(g.variant));
  c["blocks"] = array(std::move(g.blocks));
  c["threads"] = array(std::move(g.threads));
  c["shared_bytes"] = array(std::move(g.shared_bytes));
  c["registers"] = array(std::move(g.registers));
  c["modmul32"] = array(std::move(g.modmul32));
  c["modmul64"] = array(std::move(g.modmul64));
  c["other_ops"] = array(std::move(g.other_ops));
  c["instructions"] = array(std::move(g.instructions));
  c["access_end"] = array(std::move(g.access_end));
  c["role"] = array(std::move(g.role));
  c["value"] = array(std::move(g.value));
  c["address"] = array(std::move(g.address));
  c["read"] = array(std::move(g.read));
  c["write"] = array(std::move(g.write));
  c["sectors"] = array(std::move(g.sectors));
  c["requests"] = array(std::move(g.requests));
  c["allocation_bytes"] = array(std::move(g.allocation_bytes));
  c["edge_from"] = array(std::move(g.edge_from));
  c["edge_to"] = array(std::move(g.edge_to));
  c["life_bytes"] = array(std::move(g.life_bytes));
  c["life_start"] = array(std::move(g.life_start));
  c["life_end"] = array(std::move(g.life_end));
  c["life_storage"] = array(std::move(g.life_storage));
  return c;
}

using SlotRow =
    std::tuple<int, int64_t, int64_t, int64_t, int64_t, int64_t, std::string>;

// Expression nodes as (op, args, data) with `op` an index of fusion::Op.
using NodeTuple = std::tuple<int, std::vector<int32_t>, std::vector<int64_t>>;

fhelium::fusion::Graph fusion_graph(const std::vector<NodeTuple>& nodes) {
  fhelium::fusion::Graph graph;
  graph.nodes.reserve(nodes.size());
  for (const auto& [op, args, data] : nodes)
    graph.nodes.push_back({static_cast<fhelium::fusion::Op>(op), args, data});
  return graph;
}

using EndpointTuple = std::tuple<int64_t,
                                 bool,
                                 bool,
                                 bool,
                                 int64_t,
                                 int64_t,
                                 bool,
                                 bool,
                                 bool,
                                 bool,
                                 std::vector<int32_t>,
                                 std::vector<std::vector<int32_t>>,
                                 std::vector<int32_t>>;

// Access facts from Python attribute values.
fhelium::access::Facts access_facts(const nb::dict& attributes) {
  fhelium::access::Facts facts;
  auto get = [&](const char* key) -> nb::object {
    return attributes.contains(key) ? nb::object(attributes[key]) : nb::none();
  };
  if (nb::object v = get("component"); !v.is_none())
    facts.component = nb::cast<int64_t>(v);
  if (nb::object v = get("compression_layout"); !v.is_none())
    facts.compression_layout = nb::cast<std::string>(v);
  if (nb::object v = get("polynomial_domain"); !v.is_none())
    facts.polynomial_domain = nb::cast<std::string>(v);
  if (nb::object v = get("reuse_start"); !v.is_none())
    facts.reuse_start = nb::cast<int64_t>(v);
  if (nb::object v = get("parameter_names"); nb::isinstance<nb::tuple>(v))
    facts.parameter_names = static_cast<int64_t>(nb::len(v));
  facts.key_rows_consecutive = !attributes.contains("key_q_rows");
  return facts;
}

nb::object access_expr(const fhelium::access::Expr& expr) {
  nb::list args;
  for (const auto& arg : expr.args) args.append(access_expr(arg));
  return nb::make_tuple(static_cast<int>(expr.op),
                        nb::tuple(args),
                        nb::tuple(nb::cast(expr.data)));
}

}  // namespace

NB_MODULE(_fhelium_cost, m) {
  nb::list roles, storages;
  for (const auto* role : kRoles) roles.append(role);
  for (const auto* storage : kStorages) storages.append(storage);
  m.attr("ROLES") = nb::tuple(roles);
  m.attr("STORAGES") = nb::tuple(storages);
  m.attr("INTEGER_OPS_PER_CLOCK") = kIntegerOpsPerClock;
  m.attr("INFLIGHT_BYTES") = kInflightBytes;
  m.attr("CLEAN_FILL_WEIGHT") = kCleanFillWeight;
  m.attr("PAGE_BYTES") = kPageBytes;

  m.def("family",
        &family,
        nb::arg("name"),
        nb::arg("variant") = "",
        "The kernel family of a kernel name and implementation variant.");

  nb::class_<Prices>(m, "Prices")
      .def(nb::init<>())
      .def_rw("cpu", &Prices::cpu)
      .def_rw("modmul32", &Prices::modmul32)
      .def_rw("modmul64", &Prices::modmul64)
      .def_rw("integer_ops", &Prices::integer_ops)
      .def_rw("launch_seconds", &Prices::launch_seconds)
      .def_rw("graph_node_seconds", &Prices::graph_node_seconds)
      .def_rw("multiprocessors", &Prices::multiprocessors)
      .def_rw("warp_size", &Prices::warp_size)
      .def_rw("max_warps", &Prices::max_warps)
      .def_rw("max_blocks", &Prices::max_blocks)
      .def_rw("registers", &Prices::registers)
      .def_rw("shared_memory", &Prices::shared_memory)
      .def_rw("dram_read", &Prices::dram_read)
      .def_rw("dram_write", &Prices::dram_write)
      .def_rw("dram_copy", &Prices::dram_copy)
      .def_rw("l2_read", &Prices::l2_read)
      .def_rw("l2_write", &Prices::l2_write)
      .def_rw("l2_requests", &Prices::l2_requests)
      .def_rw("l2_sectors", &Prices::l2_sectors)
      .def_rw("reuse_capacity", &Prices::reuse_capacity)
      .def_rw("l2_latency", &Prices::l2_latency)
      .def_rw("dram_latency", &Prices::dram_latency)
      .def_rw("block_seconds", &Prices::block_seconds)
      .def(
          "set_family",
          [](Prices& prices,
             const std::string& name,
             double compute,
             double memory,
             double floor_seconds,
             double inflight_bytes) {
            prices.families[name] = {
                compute, memory, floor_seconds, inflight_bytes};
          },
          nb::arg("name"),
          nb::arg("compute"),
          nb::arg("memory"),
          nb::arg("floor_seconds"),
          nb::arg("inflight_bytes"));

  m.def(
      "evaluate",
      [](const Prices& prices,
         const nb::dict& columns,
         bool graph,
         bool families,
         const nb::dict& overrides) {
        const auto work = graph_of(columns);
        Options options;
        options.graph = graph;
        options.families = families;
        options.memory = column<double>(overrides, "memory");
        options.transfer = column<int8_t>(overrides, "transfer");
        options.hits = column<double>(overrides, "hits");
        Estimate e;
        {
          nb::gil_scoped_release release;
          e = evaluate(work, prices, options);
        }
        nb::dict result;
        result["seconds"] = array(std::move(e.seconds));
        result["compute_seconds"] = array(std::move(e.compute_seconds));
        result["memory_seconds"] = array(std::move(e.memory_seconds));
        result["peak_seconds"] = array(std::move(e.peak_seconds));
        result["latency_seconds"] = array(std::move(e.latency_seconds));
        result["inflight_bytes"] = array(std::move(e.inflight_bytes));
        result["dispatch_seconds"] = array(std::move(e.dispatch_seconds));
        result["dram_seconds"] = array(std::move(e.dram_seconds));
        result["l2_seconds"] = array(std::move(e.l2_seconds));
        result["transfer_seconds"] = array(std::move(e.transfer_seconds));
        result["floor_seconds"] = array(std::move(e.floor_seconds));
        result["overhead_seconds"] = array(std::move(e.overhead_seconds));
        result["dram_bytes"] = array(std::move(e.dram_bytes));
        result["l2_bytes"] = array(std::move(e.l2_bytes));
        result["waves"] = array(std::move(e.waves));
        result["resident_blocks"] = array(std::move(e.resident_blocks));
        result["peak_bytes"] = e.peak_bytes;
        result["persistent_bytes"] = e.persistent_bytes;
        result["live_bytes"] = array(std::move(e.live_bytes));
        return result;
      },
      nb::arg("prices"),
      nb::arg("graph"),
      nb::arg("replay_graph") = true,
      nb::arg("families") = true,
      nb::arg("overrides") = nb::dict(),
      "Estimates one execution of the nodes of a work graph in order. "
      "`graph` holds its columns (fhelium-compiler/Cost/Model.h) as "
      "contiguous NumPy arrays and `strings`; `overrides` optional `memory`, "
      "`transfer` and `hits` columns.");

  nb::class_<Provider>(m, "Provider")
      .def_prop_ro("calibrated",
                   [](const Provider& provider) {
                     return provider.pricing().calibrated;
                   })
      .def(
          "statistics",
          [](const Provider& provider) {
            ProviderStatistics found = statistics(provider);
            nb::dict result;
            result["signatures"] = found.signatures;
            result["process"] = found.process;
            result["disk"] = found.disk;
            result["lowered"] = found.lowered;
            result["lower_seconds"] = found.lower_seconds;
            return result;
          },
          "Lookups by signature, in the process and on disk, and lowerings "
          "with their host seconds.");

  m.def(
      "key_layout_candidates",
      [](const std::vector<int64_t>& moduli,
         int64_t ring_dimension,
         double error_stddev,
         int64_t p_count,
         const std::vector<int64_t>& q,
         const std::vector<int64_t>& following,
         const std::vector<int64_t>& prime_ids,
         const std::vector<std::vector<int64_t>>& digits) {
        namespace layouts = fhelium::key_layouts;
        size_t rows = 0;
        for (const auto& digit : digits) rows += digit.size();
        const int64_t support = layouts::support(error_stddev);
        const auto base =
            layouts::noise(moduli,
                           ring_dimension,
                           support,
                           digits,
                           {prime_ids.begin() + rows, prime_ids.end()},
                           layouts::Conversion::exact,
                           q);
        nb::list result;
        for (const auto& candidate : layouts::candidates(
                 moduli, p_count, q, following, prime_ids, digits)) {
          size_t count = 0;
          for (const auto& digit : candidate.digit_prime_ids)
            count += digit.size();
          const auto noise = layouts::noise(
              moduli,
              ring_dimension,
              support,
              candidate.digit_prime_ids,
              {candidate.prime_ids.begin() + count, candidate.prime_ids.end()},
              layouts::Conversion::exact,
              q);
          if (layouts::admissible(noise, base))
            result.append(nb::make_tuple(candidate.name,
                                         candidate.prime_ids,
                                         candidate.digit_prime_ids));
        }
        return result;
      },
      nb::arg("moduli"),
      nb::arg("ring_dimension"),
      nb::arg("error_stddev"),
      nb::arg("p_count"),
      nb::arg("q"),
      nb::arg("following"),
      nb::arg("prime_ids"),
      nb::arg("digits"),
      "Key-layout candidates admitted by the compiler's relative noise bound.");

  m.def(
      "cached_provider",
      [](nb::callable lower,
         const Prices& prices,
         std::map<std::string, double> uncertainty,
         int64_t residue_bytes,
         double error_stddev,
         std::string ntt_backend,
         std::string identity,
         std::string directory,
         bool calibrated) {
        return cachedProvider(
            [lower = std::move(lower)](MlirModule module) {
              nb::gil_scoped_acquire acquire;
              auto [graph, slots] =
                  nb::cast<std::tuple<nb::dict, std::vector<SlotRow>>>(
                      lower(module));
              OperationWork work{graph_of(graph), {}};
              for (const auto& [kind, index, part, bytes, start, end, token] :
                   slots)
                work.slots.push_back({static_cast<Slot::Kind>(kind),
                                      index,
                                      part,
                                      bytes,
                                      start,
                                      end,
                                      token});
              return work;
            },
            Pricing{prices,
                    std::move(uncertainty),
                    residue_bytes,
                    error_stddev,
                    std::move(ntt_backend),
                    calibrated},
            std::move(identity),
            std::move(directory));
      },
      nb::arg("lower"),
      nb::arg("prices"),
      nb::arg("uncertainty"),
      nb::arg("residue_bytes"),
      nb::arg("error_stddev"),
      nb::arg("ntt_backend"),
      nb::arg("identity"),
      nb::arg("directory") = "",
      nb::arg("calibrated") = false,
      "A provider of operation work, priced by `prices`, the relative "
      "uncertainty of predicted differences by decision kind, the residue "
      "bytes of its values, the error standard deviation of the Engine's "
      "keys and the NTT algorithm of generated transforms, that calls "
      "`lower(module)` with the "
      "isolated module of an operation it has not seen; `lower` returns the "
      "operation's work graph columns, whose access values index its slots "
      "and whose addresses are offsets in them, and the slots as tuples "
      "(kind, index, part, bytes, start, end, token) with kind 0 operand, 1 "
      "result, 2 workspace, 3 constant or 4 view (result `index` starting "
      "`start` bytes into operand `part`). Work is kept by `identity` and the "
      "module text in the process and, with `directory`, on disk.");

  m.def(
      "set_provider",
      [](MlirContext context, std::shared_ptr<Provider> provider) {
        setProvider(context, std::move(provider));
      },
      nb::arg("context"),
      nb::arg("provider").none(),
      "Registers the provider that compiler passes in `context` query, or "
      "none. While a provider is registered, `context` runs passes on the "
      "thread that runs the pass manager.");

  m.def(
      "function_graph",
      [](MlirOperation function,
         Provider& provider,
         std::optional<nb::callable> constants) {
        Constants found;
        if (constants)
          found = [constants = *constants](
                      const std::string& token) -> std::optional<Constant> {
            nb::object known = constants(token);
            if (known.is_none()) return std::nullopt;
            auto [storage, offset, bytes] =
                nb::cast<std::tuple<std::string, int64_t, int64_t>>(known);
            return Constant{storage, offset, bytes};
          };
        FunctionGraph graph = build(function, provider, found);
        return nb::make_tuple(columns_of(std::move(graph.graph)),
                              array(std::move(graph.operation)),
                              graph.arena_bytes);
      },
      nb::arg("function"),
      nb::arg("provider"),
      nb::arg("constants").none() = nb::none(),
      "(columns, operation, arena_bytes): the work graph of a function body "
      "from the work of its operations, the link-plan operation index of "
      "each node and the bytes of the arena of results and workspaces. "
      "`constants(token)` gives the storage of a constant as (storage, "
      "offset, storage bytes), or None: constants of one storage are ranges "
      "of one resident value.");

  m.def(
      "estimate",
      [](MlirOperation op, Provider& provider) {
        OperationCost cost = estimate(op, provider);
        return nb::make_tuple(cost.seconds, cost.workspace);
      },
      nb::arg("op"),
      nb::arg("provider"),
      "(seconds, workspace_bytes) of `op` executed alone: the estimate of "
      "its work and the bytes of the arena of its intermediate values and "
      "workspaces.");

  m.def(
      "access",
      [](std::string_view name,
         int64_t operand_count,
         const nb::dict& attributes) -> nb::object {
        auto access =
            fhelium::access::of(name, operand_count, access_facts(attributes));
        if (!access) return nb::none();
        nb::list operands;
        for (const auto& operand : access->operands) {
          std::vector<int> axes;
          for (auto c : operand.axes) axes.push_back(static_cast<int>(c));
          operands.append(nb::make_tuple(static_cast<int>(operand.role),
                                         nb::tuple(nb::cast(axes)),
                                         operand.index_operand));
        }
        return nb::make_tuple(nb::tuple(operands),
                              static_cast<int>(access->layout),
                              access->component,
                              access->expressed,
                              access->plaintext);
      },
      nb::arg("name"),
      nb::arg("operand_count"),
      nb::arg("attributes"),
      "(operands, layout, component, expressed, plaintext) of one operation "
      "instance (fhelium/access.h), or None. Each operand is (role, classes "
      "by axis, index operand); enums are given by their indices.");
  m.def(
      "access_body",
      [](std::string_view name,
         int64_t operand_count,
         const nb::dict& attributes,
         const std::vector<int64_t>& counts) {
        nb::list out;
        for (const auto& expr : fhelium::access::body(
                 name, operand_count, access_facts(attributes), counts))
          out.append(access_expr(expr));
        return nb::tuple(out);
      },
      nb::arg("name"),
      nb::arg("operand_count"),
      nb::arg("attributes"),
      nb::arg("counts"),
      "Result components of an expressed instance as (op, args, data) "
      "trees, op an index of fhelium::access::Op.");

  namespace fusion = fhelium::fusion;
  const fusion::Capability& triton = fusion::kTriton;
  nb::dict capability;
  capability["montgomery_sites"] = triton.montgomery_sites;
  capability["threads"] = triton.threads;
  capability["load_elements"] = triton.load_elements;
  capability["min_elements"] = triton.min_elements;
  capability["held_registers"] = triton.held_registers;
  capability["max_warps"] = triton.max_warps;
  capability["gather_tables"] = triton.gather_tables;
  m.attr("TRITON_CAPABILITY") = capability;

  m.def(
      "fusion_plan",
      [](const std::vector<
             std::tuple<int64_t, std::vector<int64_t>, int64_t, int64_t>>&
             values,
         const std::vector<int32_t>& inputs,
         const std::vector<std::tuple<std::string,
                                      nb::dict,
                                      std::vector<int32_t>,
                                      std::vector<int32_t>,
                                      std::string>>& operations,
         const std::vector<int32_t>& outputs,
         int64_t itemsize,
         int64_t max_endpoints,
         int64_t montgomery_sites) {
        fusion::Region region;
        for (const auto& [components, batch, rows, n] : values)
          region.values.push_back({components, batch, rows, n});
        region.inputs = inputs;
        for (const auto& [name, attributes, operands, results, backend] :
             operations)
          region.operations.push_back(
              {name, access_facts(attributes), operands, results, backend});
        region.outputs = outputs;
        fusion::Capability capability = fusion::kTriton;
        capability.max_endpoints = max_endpoints;
        capability.montgomery_sites = montgomery_sites;
        fusion::Plan plan = fusion::plan(region, itemsize, capability);
        nb::list kernels;
        for (const fusion::Kernel& k : plan.kernels) {
          nb::dict d;
          d["native"] = k.native;
          d["sites"] = k.sites;
          d["loads"] = k.loads;
          d["elements"] = k.elements;
          d["warps"] = k.warps;
          d["grid"] = nb::make_tuple(k.grid[0], k.grid[1], k.grid[2]);
          d["reads"] = k.reads;
          d["writes"] = k.writes;
          d["scratch_reads"] = k.scratch_reads;
          d["scratch_writes"] = k.scratch_writes;
          d["endpoints"] = k.endpoints;
          d["stored_components"] = k.stored_components;
          d["modmuls"] = k.modmuls;
          d["tables"] = k.tables;
          kernels.append(d);
        }
        return nb::make_tuple(plan.error, kernels, plan.stores);
      },
      nb::arg("values"),
      nb::arg("inputs"),
      nb::arg("operations"),
      nb::arg("outputs"),
      nb::arg("itemsize"),
      nb::arg("max_endpoints") = 0,
      nb::arg("montgomery_sites") = 72,
      "(error, kernels, stores) of the generated kernels of a fused region "
      "(fhelium/fusion_plan.h). `values` are (components, batch, rows, n); "
      "operations are (name, attributes, operands, results, ntt_backend).");
  m.def(
      "fusion_step",
      [](const std::vector<NodeTuple>& nodes,
         const std::vector<EndpointTuple>& endpoints,
         int64_t bits) {
        fusion::Graph graph = fusion_graph(nodes);
        std::vector<fusion::Endpoint> parts;
        for (const auto& [anchor,
                          prologue,
                          transform,
                          epilogue,
                          stages,
                          radix,
                          tiled,
                          standard,
                          inverse,
                          to_standard,
                          source,
                          stores,
                          reuse] : endpoints)
          parts.push_back({anchor,
                           prologue,
                           transform,
                           epilogue,
                           stages,
                           radix,
                           tiled,
                           standard,
                           inverse,
                           to_standard,
                           source,
                           stores,
                           reuse});
        fusion::Usage usage = fusion::step(graph, parts, bits);
        return nb::make_tuple(usage.sites, usage.loads);
      },
      nb::arg("nodes"),
      nb::arg("endpoints"),
      nb::arg("bits"),
      "(sites, loads) of a generated NTT step: Montgomery call sites and "
      "coefficient loads at the program index. `nodes` are (op, args, data) "
      "with op an index of fhelium::fusion::Op; each endpoint is (anchor, "
      "prologue, transform, epilogue, stages, radix, tiled, standard_input, "
      "inverse, to_standard, source, stores, reuse).");
  m.def(
      "fusion_pointwise",
      [](const std::vector<NodeTuple>& nodes,
         const std::vector<int32_t>& roots) {
        fusion::Usage usage = fusion::pointwise(fusion_graph(nodes), roots);
        return nb::make_tuple(usage.sites, usage.loads);
      },
      nb::arg("nodes"),
      nb::arg("roots"),
      "(sites, loads) of a pointwise kernel evaluating `roots`.");
  m.def(
      "radix2_elements",
      [](int64_t loads, int64_t bits, int64_t elements) {
        return fusion::radix2_elements(loads, bits, elements);
      },
      nb::arg("loads"),
      nb::arg("bits"),
      nb::arg("elements") = 0,
      "Program size, at most `elements` (0: a full program), whose loads "
      "fit the load budget.");
  m.def(
      "radix2_program",
      [](int64_t stages, bool tiled, int64_t bits) {
        return fusion::radix2_program(stages, tiled, bits);
      },
      nb::arg("stages"),
      nb::arg("tiled"),
      nb::arg("bits"),
      "Smallest program size of one radix-2 stage interval.");
  m.def(
      "radix2_geometry",
      [](int64_t n, int64_t stages, int64_t elements) {
        return fusion::radix2_geometry(n, stages, elements);
      },
      nb::arg("n"),
      nb::arg("stages"),
      nb::arg("elements"),
      "(programs, lanes) of one radix-2 stage interval.");
  m.def(
      "radix2_warps",
      [](int64_t n,
         int64_t stages,
         int64_t elements,
         int64_t bits,
         int64_t loads) {
        return fusion::radix2_warps(n, stages, elements, bits, loads);
      },
      nb::arg("n"),
      nb::arg("stages"),
      nb::arg("elements"),
      nb::arg("bits"),
      nb::arg("loads"),
      "Warps of one radix-2 program.");
  m.def("round_bits",
        &fusion::round_bits,
        nb::arg("itemsize"),
        "Butterfly stages per register round for residues of `itemsize` "
        "bytes.");
}

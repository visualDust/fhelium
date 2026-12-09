#pragma once

// Time and peak memory of a work graph on one compute device.
//
// A work graph holds nodes (kernel launches, memsets, copies or operations)
// with their L1 work (fhelium/cost/work.h): launch configuration, modular
// multiplications by residue width, other integer operations and the operand
// accesses, each with its role, the value and device address it accesses and
// the bytes it reads and writes. Edges are data and resource dependencies;
// lifetime rows hold the bytes of storage over node intervals. Descriptions of
// linked programs and, later, compiler IR produce work graphs; this library
// evaluates them. It depends only on the C++ standard library.

#include "mlir-c/Support.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fhelium::cost {

// Integer instructions per clock and multiprocessor for operations other than
// modular multiplications (32-bit add, logic, compare and shift).
inline constexpr double kIntegerOpsPerClock = 64;
// Bytes that one thread of a kernel family without a calibrated value keeps
// in flight: four independent 32-bit loads.
inline constexpr double kInflightBytes = 16;
// Weight of the bytes of a clean (read-only) fill in the reuse distance of a
// page whose previous access wrote it: the L2 keeps written lines in
// preference to lines filled by reads.
inline constexpr double kCleanFillWeight = 0.3;
// Granularity of reuse tracking: the 2 MiB segments in which the caching
// allocator places allocations of 1 MiB and more.
inline constexpr int64_t kPageBytes = int64_t{1} << 21;

enum class NodeKind : int8_t { kernel, memset, copy, other };

// Access roles: those of L1 work (fhelium::work::Role) and the local memory
// of register spills.
enum class Role : int8_t {
  ciphertext,
  plaintext,
  key,
  table,
  workspace,
  random,
  local,
};
inline constexpr const char* kRoles[] = {
    "ciphertext", "plaintext", "key", "table", "workspace", "random", "local"};

// Storage of lifetime rows. Input and resident rows that start at node 0
// exist before the graph.
enum class Storage : int8_t {
  input,
  output,
  arena,
  resident,
  allocation,
  pinned,
};
inline constexpr const char* kStorages[] = {
    "input", "output", "arena", "resident", "allocation", "pinned"};

struct WorkGraph {
  // Strings that nodes name kernels and variants by.
  std::vector<std::string> strings;

  // Nodes.
  std::vector<int8_t> kind;      // NodeKind
  std::vector<int64_t> kernel;   // kernel name, index into strings or -1
  std::vector<int64_t> variant;  // implementation variant, or -1
  std::vector<int64_t> blocks;   // thread blocks of the grid
  std::vector<int64_t> threads;  // threads per block
  std::vector<int64_t> shared_bytes;
  std::vector<int64_t> registers;  // per thread, 0 unknown
  std::vector<int64_t> modmul32;
  std::vector<int64_t> modmul64;
  std::vector<int64_t> other_ops;
  // Executed instructions of generated kernels, which include their modular
  // multiplications.
  std::vector<int64_t> instructions;
  std::vector<int64_t> device;  // -1 host or unknown
  std::vector<int64_t> stream;  // -1 unknown

  // Accesses of node i: [access_end[i - 1], access_end[i]).
  std::vector<int64_t> access_end;
  std::vector<int8_t> role;      // Role
  std::vector<int64_t> value;    // value id, -1 unknown
  std::vector<int64_t> address;  // device address, 0 unknown
  std::vector<int64_t> read;
  std::vector<int64_t> write;
  // Bytes of the 32-byte sectors that the reads move from L2 to the
  // multiprocessors (the read bytes for plain reads) and the 128-byte line
  // requests of gathers (0 for plain reads).
  std::vector<int64_t> sectors;
  std::vector<int64_t> requests;
  // Bytes of the allocation that holds the access; for local accesses the
  // stack bytes of the grid.
  std::vector<int64_t> allocation_bytes;

  // Dependencies (before, after).
  std::vector<int64_t> edge_from;
  std::vector<int64_t> edge_to;

  // Lifetime rows: bytes over nodes [start, end).
  std::vector<int64_t> life_bytes;
  std::vector<int64_t> life_start;
  std::vector<int64_t> life_end;
  std::vector<int8_t> life_storage;  // Storage

  size_t size() const { return kind.size(); }
};

// Kernel-family factors (fhelium.compile.cost.kernel_families): compute and
// memory factors, latency floor and bytes in flight per thread.
struct Factors {
  double compute = 1;
  double memory = 1;
  double floor_seconds = 0;
  double inflight_bytes = kInflightBytes;
};

// Prices of the compute device that runs a work graph.
struct Prices {
  bool cpu = false;
  double modmul32 = 0;  // modular multiplications per second
  double modmul64 = 0;
  double integer_ops = 0;  // other integer operations per second
  double launch_seconds = 0;
  double graph_node_seconds = 0;
  double multiprocessors = 1;
  double warp_size = 32;
  double max_warps = 0;  // per multiprocessor
  double max_blocks = 0;
  double registers = 0;
  double shared_memory = 0;
  double dram_read = 0;  // bytes per second
  double dram_write = 0;
  double dram_copy = 0;
  double l2_read = 0;
  double l2_write = 0;
  double l2_requests = 0;  // line requests per second
  double l2_sectors = 0;   // gathered sector bytes per second
  double reuse_capacity = 0;
  double l2_latency = 0;
  double dram_latency = 0;
  double block_seconds = 0;
  std::unordered_map<std::string, Factors> families;
};

struct Options {
  // Replay as a CUDA Graph (node interval) or as launches.
  bool graph = true;
  // Apply the compute, memory and floor factors of kernel families.
  bool families = true;
  // Per node: memory seconds that replace the modeled ones (NaN for none),
  // such as CPU memory routes, and whether the node is a transfer, whose
  // memory seconds are its time without overhead.
  std::vector<double> memory;
  std::vector<int8_t> transfer;
  // Per access: L2 hit fraction of reads that replaces the reuse model (NaN
  // for none).
  std::vector<double> hits;
};

// Per-node terms of an estimate (seconds unless named otherwise) and the
// bytes live at every node.
struct Estimate {
  std::vector<double> seconds;
  std::vector<double> compute_seconds;
  std::vector<double> memory_seconds;
  std::vector<double> peak_seconds;
  std::vector<double> latency_seconds;
  std::vector<double> inflight_bytes;
  std::vector<double> dispatch_seconds;
  std::vector<double> dram_seconds;
  std::vector<double> l2_seconds;
  std::vector<double> transfer_seconds;
  std::vector<double> floor_seconds;
  std::vector<double> overhead_seconds;
  std::vector<double> dram_bytes;
  std::vector<double> l2_bytes;
  std::vector<double> waves;
  std::vector<double> resident_blocks;
  // Largest live bytes, largest bytes of storage that exists before the
  // graph, and bytes of the other storage at every node.
  int64_t peak_bytes = 0;
  int64_t persistent_bytes = 0;
  std::vector<int64_t> live_bytes;
};

// The kernel family of a kernel name and implementation variant: the function
// name without return type, anonymous namespaces, template arguments and
// parameters, and without the content hash of generated kernels, followed by
// "/variant".
MLIR_CAPI_EXPORTED std::string family(const std::string& name,
                                      const std::string& variant);

// Estimates one execution of the nodes of `graph` in order.
//
// A node takes t = max(a t_c, b t_m, t_b + t_l, f) + t_o. The compute term is
// t_c = (m32/R32 + m64/R64 + o/R_o) u for modular multiplications m by
// residue width and other integer operations o (a generated kernel takes
// I u/R_o for its executed instructions I); u is the inverse fraction of
// multiprocessors covered by a launch of less than one wave of resident
// blocks. The bandwidth term is
// t_m = max(sum_s r_s(1-h_s)/B_dr + r_s h_s/B_2r + w_s v_s/B_dw
//           + w_s (1-v_s)/B_2w, sum_s c_s/B_2r + sum_g q_g/Q + c_g/B_c)
// over accesses s with read and written bytes r, w, the L2 hit fraction h of
// their pages from the reuse distance (bytes of distinct pages accessed since
// the page's previous access; read-only fills count with weight
// kCleanFillWeight against a page last written) against the reuse capacity,
// the written-back fraction v, the sector bytes c of reads and the line
// requests q of gathers g. Local accesses hit L2 when the stacks of the
// threads resident at once fit in the reuse capacity. The issue term follows
// Little's law, t_l = sum_s r_s (h_s L_2 + (1-h_s) L_d) / (T m/m_0) for the
// threads resident at once T and bytes in flight per thread m; t_b is the
// block-dispatch time. The kernel family supplies a, b, m and the floor f;
// t_o is the Graph node interval, or the launch interval without Graphs.
// Peak memory is the largest sum of lifetime bytes whose interval contains a
// node.
MLIR_CAPI_EXPORTED Estimate evaluate(const WorkGraph& graph,
                                     const Prices& prices,
                                     const Options& options);

}  // namespace fhelium::cost

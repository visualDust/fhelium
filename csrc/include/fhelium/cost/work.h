#pragma once

// L1 work of FHElium's native kernel launches. One function per kernel family
// computes, from operand shapes, residue width, implementation variant and
// device properties, the launch configuration (grid, block, dynamic shared
// bytes), the modular multiplications by residue width, other integer
// operations, and the operand streams: for each stream the operand slot it
// accesses, its role and the bytes it reads and writes. Launch code sizes its
// launches from these functions and binds the slots to its Tensors when it
// describes a launch (fhelium/describe.h); the compiler binds them to IR
// values. Operands whose extent is not a function of the shape parameters,
// such as broadcast plaintexts, enter as their byte counts (`bytes[slot]`).
//
// The header depends only on the C++ standard library.

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fhelium::work {

// Operand stream roles, in the order of their codes.
enum class Role : int8_t {
  ciphertext,
  plaintext,
  key,
  table,
  workspace,
  random,
};

struct Dim {
  int64_t x = 1;
  int64_t y = 1;
  int64_t z = 1;
};

// One operand stream: the operand slot it accesses, its role and the bytes it
// reads and writes. A gather reads `slot` at the positions that the int32
// index operand `index` gives along its last axis, `block` threads per thread
// block, elements of `element` bytes.
struct Flow {
  int slot = 0;
  Role role = Role::ciphertext;
  int64_t read = 0;
  int64_t write = 0;
  int index = -1;
  int64_t element = 0;
  int64_t block = 0;
};

// Launch configuration: thread blocks, threads per block and dynamic shared
// memory bytes per block.
struct Config {
  Dim grid;
  Dim block;
  int64_t shared_bytes = 0;
};

// The work of one launch.
struct Launch {
  Config config;
  std::string variant;
  int64_t modmul32 = 0;
  int64_t modmul64 = 0;
  // Integer operations other than modular multiplications.
  int64_t other_ops = 0;
  std::vector<Flow> flows;

  void modmul(int64_t element_bytes, int64_t count) {
    (element_bytes > 4 ? modmul64 : modmul32) += count;
  }
  void read(int slot, Role role, int64_t bytes) {
    flows.push_back({slot, role, bytes, 0});
  }
  void write(int slot, Role role, int64_t bytes) {
    flows.push_back({slot, role, 0, bytes});
  }
  void update(int slot, Role role, int64_t bytes) {
    flows.push_back({slot, role, bytes, bytes});
  }
  void stream(int slot, Role role, int64_t read_bytes, int64_t write_bytes) {
    flows.push_back({slot, role, read_bytes, write_bytes});
  }
  void gather(int slot,
              Role role,
              int64_t bytes,
              int index,
              int64_t element,
              int64_t block_threads) {
    flows.push_back({slot, role, bytes, 0, index, element, block_threads});
  }
};

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Threads per block of the elementwise kernels.
inline constexpr int kBlockSize = 256;

// A [batch, rows, n] operand of residues.
struct Planes {
  int64_t batch = 1;
  int64_t rows = 1;
  int64_t n = 1;

  int64_t count() const { return batch * rows * n; }
};

// One thread per coefficient: grid (batch, coefficient tiles, rows).
inline Config tiled(const Planes& p, int64_t block = kBlockSize) {
  return {{p.batch, ceil_div(p.n, block), p.rows}, {block}};
}

// Elementwise kernels --------------------------------------------------------

enum class Mode { read, write, update };

struct Access {
  Role role;
  Mode mode;
};

// One thread per coefficient of `p` with `modmuls` modular multiplications
// and `ops` other integer operations per coefficient. Operand slot i makes
// `accesses[i]` over its bytes.
inline Launch elementwise(const Planes& p,
                          int64_t element,
                          int64_t modmuls,
                          int64_t ops,
                          std::initializer_list<Access> accesses,
                          const int64_t* bytes) {
  Launch l;
  l.config = tiled(p);
  l.modmul(element, modmuls * p.count());
  l.other_ops = ops * p.count();
  int slot = 0;
  for (const auto& access : accesses) {
    const auto b = bytes[slot];
    l.stream(slot,
             access.role,
             access.mode == Mode::write ? 0 : b,
             access.mode == Mode::read ? 0 : b);
    ++slot;
  }
  return l;
}

// Sum of `terms` [batch, rows, n] planes `p` along a batch axis, each output
// plane one thread per coefficient. Slots: 0 source, 1 output.
inline Launch sum_batch(const Planes& p, int64_t terms, const int64_t* bytes) {
  Launch l;
  l.config = tiled(p);
  l.other_ops = 3 * terms * p.count();
  l.read(0, Role::ciphertext, bytes[0]);
  l.write(1, Role::ciphertext, bytes[1]);
  return l;
}

// ModDown rescale numerator over the QP rows `p`, of which `q_rows` are scaled
// and added. Slots: 0 base, 1 products, 2 row scalars, 3 numerator,
// 4 dropped rows.
inline Launch moddown_rescale_numerator(const Planes& p,
                                        int64_t q_rows,
                                        int64_t element,
                                        const int64_t* bytes) {
  Launch l;
  l.config = tiled(p);
  const auto scaled = p.batch * q_rows * p.n;
  l.modmul(element, scaled);
  l.other_ops = 3 * scaled;
  l.read(0, Role::ciphertext, bytes[0]);
  l.read(1, Role::ciphertext, bytes[1]);
  l.read(2, Role::table, bytes[2]);
  l.write(3, Role::ciphertext, bytes[3]);
  l.write(4, Role::ciphertext, bytes[4]);
  return l;
}

// Rescale of the output rows `p`: a gather of the dropped rows, or the
// addition of `kept` scaled source rows into them. Slots: 0 source,
// 1 output, 2 parameters.
inline Launch rescale_rows(bool gather,
                           bool restore,
                           const Planes& p,
                           int64_t kept,
                           int64_t element,
                           const int64_t* bytes) {
  Launch l;
  l.config = tiled(p);
  const auto elements = gather ? p.count() : p.batch * kept * p.n;
  l.read(0, Role::ciphertext, elements * element);
  l.write(1, Role::ciphertext, bytes[1]);
  if (!gather) l.read(1, Role::ciphertext, bytes[1]);
  l.modmul(element, elements * (int{restore} + int{!gather}));
  l.read(2, Role::table, bytes[2]);
  return l;
}

// A generated kernel reads each of its `buffers` buffer parameters (slot i);
// which of them it writes follows from its source.
inline Launch generated(int64_t buffers, const int64_t* bytes) {
  Launch l;
  l.variant = "generated";
  for (int i = 0; i < buffers; ++i) l.read(i, Role::workspace, bytes[i]);
  return l;
}

// Read traffic of a gather -------------------------------------------------

// L2 read traffic of a gather of `count` elements of `element` bytes at the
// positions `index`, in thread blocks of `block` threads: the 32-byte sectors
// that it moves from L2 to the multiprocessors and the 128-byte line requests
// that carry them. A warp requests the lines of the sectors that its 32 index
// entries select and that no earlier warp of its thread block read.
struct Traffic {
  int64_t sectors = 0;
  int64_t requests = 0;
};

template <typename Index>
Traffic gather_traffic(const Index* index,
                       int64_t count,
                       int64_t element,
                       int64_t block) {
  Traffic traffic;
  std::unordered_set<int64_t> seen;
  std::vector<int64_t> warp;
  std::vector<int64_t> lines;
  for (int64_t first = 0; first < count; first += block) {
    seen.clear();
    for (int64_t lane = first; lane < std::min(count, first + block);
         lane += 32) {
      warp.clear();
      lines.clear();
      for (int64_t j = lane; j < std::min(count, lane + 32); ++j)
        warp.push_back(static_cast<int64_t>(index[j]) * element / 32);
      std::sort(warp.begin(), warp.end());
      warp.erase(std::unique(warp.begin(), warp.end()), warp.end());
      for (const auto sector : warp)
        if (seen.insert(sector).second) {
          ++traffic.sectors;
          lines.push_back(sector / 4);
        }
      traffic.requests +=
          std::unique(lines.begin(), lines.end()) - lines.begin();
    }
  }
  return traffic;
}

inline uint64_t bit_reverse(uint64_t value, int64_t bits) {
  uint64_t result = 0;
  for (int64_t i = 0; i < bits; ++i)
    result = (result << 1) | ((value >> i) & 1);
  return result;
}

// Source position of NTT evaluation `i` under the Galois automorphism
// X -> X^g of a ring of degree 2^log_n, in bit-reversed evaluation order.
inline int64_t ntt_galois_source(int64_t log_n, int64_t g, int64_t i) {
  const int64_t order = int64_t{2} << log_n;
  g = ((g % order) + order) % order;
  const auto r = static_cast<int64_t>(bit_reverse(i, log_n));
  const int64_t position = ((2 * r + 1) * g % order - 1) / 2;
  return static_cast<int64_t>(bit_reverse(position, log_n));
}

// Destination of coefficient `source` under X -> X^g, and whether it is
// negated (X^n = -1).
inline std::pair<int64_t, bool> coefficient_galois_destination(int64_t log_n,
                                                               int64_t g,
                                                               int64_t source) {
  const int64_t n = int64_t{1} << log_n;
  const int64_t order = 2 * n;
  g = ((g % order) + order) % order;
  const int64_t mapped = g * source % order;
  return {mapped % n, ((mapped / n) & 1) != 0};
}

// Gather traffic of one row of the Galois automorphism with element `g` in
// the NTT or coefficient domain.
inline Traffic galois_traffic(int64_t log_n,
                              int64_t g,
                              bool ntt,
                              int64_t element,
                              int64_t block = kBlockSize) {
  const int64_t n = int64_t{1} << log_n;
  std::vector<int64_t> index(n);
  for (int64_t i = 0; i < n; ++i) {
    if (ntt)
      index[i] = ntt_galois_source(log_n, g, i);
    else
      index[coefficient_galois_destination(log_n, g, i).first] = i;
  }
  return gather_traffic(index.data(), n, element, block);
}

// NTT ---------------------------------------------------------------------
//
// The NTT kernels choose their configurations from tuned tile sizes at the
// launch site; these functions give their work only.

// `stages` butterfly stages in place on `p`, reading `twiddle_words` twiddle
// words per row. Slots: 0 values, 1 twiddles.
inline Launch ntt_stages(const Planes& p,
                         int64_t stages,
                         int64_t twiddle_words,
                         int64_t element) {
  Launch l;
  const auto bytes = p.count() * element;
  l.modmul(element, p.batch * p.rows * (p.n / 2) * stages);
  l.update(0, Role::ciphertext, bytes);
  l.read(1, Role::table, p.rows * twiddle_words * element);
  return l;
}

// A coefficient-wise kernel with `modmuls` modular multiplications per
// coefficient, in place or from a source. Slots: 0 values, 1 source.
inline Launch coefficients(const Planes& p,
                           int64_t modmuls,
                           bool source,
                           int64_t element) {
  Launch l;
  const auto bytes = p.count() * element;
  l.modmul(element, p.count() * modmuls);
  if (source) {
    l.read(1, Role::ciphertext, bytes);
    l.write(0, Role::ciphertext, bytes);
  } else {
    l.update(0, Role::ciphertext, bytes);
  }
  return l;
}

// Compact NTT passes: each pass applies `m` stages in shared memory, a
// column pass over strided coefficients and a contiguous pass over runs of
// 2^m coefficients; threads handle 2^kNttRoundBits coefficients per round.
inline constexpr int kNttRoundBits = 3;
inline constexpr int kNttPassThreads = 256;

struct NttPass {
  int64_t log_n = 0;
  int64_t m = 0;
  bool column = false;
  bool inverse = false;
  bool to_montgomery = false;  // the pass loads into Montgomery form
  bool shoup32 = false;        // twiddles with 32-bit Shoup companions
};

// Log2 of the coefficient columns (column pass) or runs (contiguous pass)
// that one thread block of a pass handles.
inline int64_t ntt_pass_log_columns(const NttPass& pass) {
  const auto lanes_per_block =
      int64_t{kNttPassThreads} >> (pass.m - kNttRoundBits);
  const auto groups = int64_t{1} << (pass.log_n - pass.m);
  const auto lanes = std::min(lanes_per_block, groups);
  int64_t log_columns = 0;
  while ((int64_t{1} << log_columns) < lanes) ++log_columns;
  return log_columns;
}

// Configuration of a pass over `p`, whose rows are the rows it transforms.
inline Config ntt_pass_config(const NttPass& pass,
                              const Planes& p,
                              int64_t element) {
  const auto log_columns = ntt_pass_log_columns(pass);
  const auto lanes = int64_t{1} << log_columns;
  const auto tile = (int64_t{1} << pass.m) << log_columns;
  return {
      {p.batch, (int64_t{1} << (pass.log_n - pass.m)) >> log_columns, p.rows},
      {lanes << (pass.m - kNttRoundBits)},
      (tile + tile / 32 + 1) * element};
}

// Output of the final pass (column pass of an inverse, contiguous pass of a
// forward transform); other passes store to their destination.
enum class NttOutput {
  store,               // the transform
  scale,               // `modmuls` per coefficient (inverse normalization)
  add_scaled,          // plus a scaled addend
  key_products,        // times two key components into two accumulators
  indexed_add_scaled,  // plus scaled rows of a source, `modmuls` per element
};

// Slots: 0 source, 1 twiddles, 2 destination or output data (first
// accumulator of key products), 3 addend, key or indexed source, 4 second
// accumulator.
inline Launch ntt_pass(const NttPass& pass,
                       NttOutput output,
                       int64_t modmuls,
                       const Planes& p,
                       int64_t element,
                       const int64_t* bytes) {
  Launch l;
  l.config = ntt_pass_config(pass, p, element);
  l.variant = pass.column ? "column" : "contiguous";
  if (pass.shoup32) l.variant += "/shoup32";
  const auto count = p.count();
  const auto values = count * element;
  l.modmul(element, count / 2 * pass.m + (pass.to_montgomery ? count : 0));
  l.read(0, Role::ciphertext, values);
  l.read(1,
         Role::table,
         p.rows * (pass.column ? int64_t{1} << pass.m : p.n) *
             (pass.shoup32 ? 2 : 1) * element);
  if (pass.column != pass.inverse) output = NttOutput::store;
  switch (output) {
    case NttOutput::store:
      l.write(2, Role::ciphertext, values);
      break;
    case NttOutput::scale:
      l.modmul(element, count * modmuls);
      l.write(2, Role::ciphertext, values);
      break;
    case NttOutput::add_scaled:
      l.modmul(element, count);
      l.read(3, Role::ciphertext, values);
      l.write(2, Role::ciphertext, values);
      break;
    case NttOutput::key_products:
      l.modmul(element, 2 * count);
      l.read(3, Role::key, 2 * values);
      l.update(2, Role::ciphertext, values);
      l.update(4, Role::ciphertext, values);
      break;
    case NttOutput::indexed_add_scaled:
      l.modmul(element, bytes[3] / element * modmuls);
      l.read(3, Role::ciphertext, bytes[3]);
      l.write(2, Role::ciphertext, values);
      break;
  }
  return l;
}

// Seeded key-switch keys store b; the kernels expand the uniform component a
// `kSeededKeyCoefficientsPerCall` coefficients per call, `kSeededBlockSize`
// threads per block.
inline constexpr int kSeededKeyCoefficientsPerCall = 8;
inline constexpr int kSeededBlockSize = 128;

// Configuration of the digit-product kernels; seeded keys (`rounds` > 0)
// expand one call per thread.
// RNS basis conversion -----------------------------------------------------

// The CRT kernel converts `kCrtColumnsPerThread` coefficients per thread and
// `kCrtBlockColumns` per thread block, into blocks of crt_targets()
// destination rows.
inline constexpr int kCrtColumnsPerThread = 2;
inline constexpr int kCrtBlockColumns = 256;
inline int64_t crt_targets(int64_t destinations) {
  return destinations <= 4 ? 4 : 16;
}

inline Config crt_config(const Planes& p,
                         int64_t destinations,
                         int64_t written) {
  const auto targets = crt_targets(destinations);
  return {
      {p.batch, ceil_div(p.n, kCrtBlockColumns), ceil_div(written, targets)},
      {kCrtBlockColumns / kCrtColumnsPerThread},
      p.rows * targets * 4};
}

// CRT basis extension of the int32 [batch, width, n] source `p` to `written`
// of `destinations` rows. Slots: 0 source, 1 matrix, 2 target parameters,
// 3 output.
inline Launch crt_basis_extend(bool normalize,
                               const Planes& p,
                               int64_t destinations,
                               int64_t written,
                               const int64_t* bytes) {
  Launch l;
  l.config = crt_config(p, destinations, written);
  l.variant = normalize ? "normalized_crt" : "crt";
  const auto columns = p.batch * p.n;
  l.modmul(4, columns * (written + (normalize ? p.rows : 0)));
  l.other_ops = 2 * columns * p.rows * written;
  l.read(0, Role::ciphertext, bytes[0]);
  l.read(1, Role::table, bytes[1]);
  l.read(2, Role::table, bytes[2]);
  l.write(3, Role::ciphertext, p.batch * written * p.n * 4);
  return l;
}

// Coefficients per thread block of tiled ModUp with residues of `element`
// bytes.
constexpr int modup_tiled_columns(int64_t element) {
  return element == 4 ? 128 : 64;
}

inline Config modup_tiled_config(const Planes& p,
                                 int64_t destinations,
                                 int64_t parameter_count,
                                 int64_t element) {
  const auto width = p.rows;
  const int64_t columns = modup_tiled_columns(element);
  return {{p.batch, 1, ceil_div(p.n, columns)},
          {256},
          (width * columns + width + width * width + 4 * width +
           (width + parameter_count) * destinations) *
              element};
}

inline Config mixed_radix_decompose_config(const Planes& p) {
  return {{p.batch, 1, ceil_div(p.n, kBlockSize)}, {kBlockSize}};
}

// Mixed-radix digits of the [batch, width, n] source `p`. Slots: 0 source,
// 1 propagation table, 2 digits.
inline Launch mixed_radix_decompose(const Planes& p,
                                    int64_t element,
                                    const int64_t* bytes) {
  Launch l;
  l.config = mixed_radix_decompose_config(p);
  l.modmul(element, p.batch * p.n * p.rows * (p.rows - 1) / 2);
  l.read(0, Role::ciphertext, bytes[0]);
  l.read(1, Role::table, bytes[1]);
  l.write(2, Role::workspace, bytes[2]);
  return l;
}

// Evaluation of the mixed-radix digits of `width` rows on the `p.rows`
// destination rows `p`. Slots: 0 digits, 1 extension table, 2 parameters,
// 3 output.
inline Launch mixed_radix_basis_extend(const Planes& p,
                                       int64_t width,
                                       int64_t element,
                                       const int64_t* bytes) {
  Launch l;
  l.config = tiled(p);
  l.modmul(element, p.count() * width);
  l.read(0, Role::workspace, bytes[0]);
  l.read(1, Role::table, bytes[1]);
  l.read(2, Role::table, bytes[2]);
  l.write(3, Role::ciphertext, bytes[3]);
  return l;
}

// Tiled ModUp of the [batch, width, n] digit `p` to `destinations` rows,
// modup_tiled_columns coefficients per thread block; `parameter_count`
// parameter rows
// per destination stay in shared memory. Slots: 0 source, 1 extension table,
// 2 parameters, 3 output, 4-9 decomposition tables (width > 1).
inline Launch modup_tiled(const Planes& p,
                          int64_t destinations,
                          int64_t parameter_count,
                          int64_t element,
                          const int64_t* bytes) {
  Launch l;
  const auto width = p.rows;
  l.config = modup_tiled_config(p, destinations, parameter_count, element);
  l.variant =
      "modup_tiled<" + std::to_string(modup_tiled_columns(element)) + ">";
  l.modmul(element,
           p.batch * p.n * (width * (width - 1) / 2 + width * destinations));
  l.read(0, Role::ciphertext, bytes[0]);
  l.read(1, Role::table, bytes[1]);
  l.read(2, Role::table, bytes[2]);
  if (width > 1)
    for (int s = 4; s < 10; ++s) l.read(s, Role::table, bytes[s]);
  l.write(3, Role::ciphertext, bytes[3]);
  return l;
}

// Weighted sums -------------------------------------------------------------

// Writes `count` 64-bit words of a table. Slot 0: table.
inline Launch write_table(int64_t count) {
  Launch l;
  l.config = {{1}, {kBlockSize}};
  l.write(0, Role::table, count * 8);
  return l;
}

// Tile of a weighted-sum launch: a thread owns `groups` output groups,
// `coefficients` adjacent coefficients and `shared` batch entries that read
// the same plaintext row, and loads `terms` terms before they accumulate.
struct WeightedSumTile {
  int64_t groups = 1;
  int64_t coefficients = 1;
  int64_t terms = 1;
  int64_t shared = 1;
};

// Tiles of the weighted-sum kernels. The paired tile serves two batch entries,
// batches / 2 apart, that read the same plaintext row.
inline constexpr WeightedSumTile kPairedTile{4, 2, 2, 2};
inline constexpr WeightedSumTile kSingleTile{4, 4, 4, 1};

// Largest grid z extent; launches over more rows split into several.
inline constexpr int64_t kMaximumGridZ = 65535;

// Tile of weighted sums over `batches` batch entries of a ring of `ring`
// coefficients with plaintexts of `plaintext_batch` entries. Cyclic
// plaintexts are read at every ring index, so batch entries that share
// plaintext rows in pairs use the paired tile, which loads each plaintext
// value once per pair; other layouts use the single tile. Rings smaller than
// one block of the tile's coefficients use one coefficient per thread.
inline WeightedSumTile weighted_sums_tile(bool cyclic,
                                          int64_t batches,
                                          int64_t plaintext_batch,
                                          int64_t ring) {
  auto tile = cyclic && batches % 2 == 0 && (batches / 2) % plaintext_batch == 0
                  ? kPairedTile
                  : kSingleTile;
  if (ring < kBlockSize * tile.coefficients) tile.coefficients = 1;
  return tile;
}

// Configuration of `groups` output groups over `rows` (batch, limb) row
// tiles of a ring of `ring` coefficients.
inline Config weighted_sums_config(const WeightedSumTile& tile,
                                   int64_t groups,
                                   int64_t ring,
                                   int64_t rows) {
  return {{ceil_div(groups, tile.groups),
           ceil_div(ring, kBlockSize * tile.coefficients),
           rows},
          {kBlockSize}};
}

// Weighted sums of `terms` terms into `groups` groups over `rows` row tiles.
// Each of the `ciphertexts` term ciphertexts is read once from memory; the
// grid.x blocks that cover other output groups read it again. Plaintexts are
// `plaintexts` operands of `plaintext_bytes` each, or one table of
// groups * terms * `plaintext_bytes` when `plaintexts` is 0. Slots:
// ciphertext i at i, plaintext j at ciphertexts + j, output last.
inline Launch weighted_sums(const WeightedSumTile& tile,
                            int64_t groups,
                            int64_t terms,
                            int64_t ring,
                            int64_t rows,
                            int64_t ciphertexts,
                            int64_t plaintexts,
                            int64_t plaintext_bytes,
                            int64_t element) {
  Launch l;
  l.config = weighted_sums_config(tile, groups, ring, rows);
  l.variant = tile.shared == 2 ? "paired" : "single";
  const auto outputs = rows * tile.shared * ring * groups;
  l.modmul(element, 2 * outputs);
  l.other_ops = 2 * outputs * terms;
  const auto term_bytes = rows * tile.shared * ring * element;
  for (int c = 0; c < ciphertexts; ++c) {
    l.read(c, Role::ciphertext, term_bytes);
    if (l.config.grid.x > 1)
      l.read(c, Role::ciphertext, (l.config.grid.x - 1) * term_bytes);
  }
  const int first = static_cast<int>(ciphertexts);
  if (plaintexts == 0)
    l.read(first, Role::plaintext, groups * terms * plaintext_bytes);
  for (int j = 0; j < plaintexts; ++j)
    l.read(first + j, Role::plaintext, plaintext_bytes);
  l.write(static_cast<int>(first + std::max<int64_t>(plaintexts, 1)),
          Role::ciphertext,
          outputs * element);
  return l;
}

// Random sampling -----------------------------------------------------------
//
// Threads per block of the sampling kernels; each thread computes one
// ChaCha20 block.
inline constexpr int kRandomThreads = 128;

struct Sampling {
  Config config;
  int64_t limbs_per_group = 1;
};

// Sampling of `count` values into `limbs` limbs, `samples_per_thread` per
// thread, on a device with `multiprocessors` multiprocessors. The kernel
// splits limbs across grid.y until the grid has about four blocks per
// multiprocessor; each split recomputes the tile's stream blocks.
inline Sampling sampling(int64_t count,
                         int64_t limbs,
                         int64_t samples_per_thread,
                         int64_t multiprocessors) {
  const auto tiles = ceil_div(count, kRandomThreads * samples_per_thread);
  const auto groups = std::min<int64_t>(
      limbs, std::max<int64_t>(1, ceil_div(4 * multiprocessors, tiles)));
  const auto per_group = ceil_div(limbs, groups);
  return {{{tiles, ceil_div(limbs, per_group)}, {kRandomThreads}}, per_group};
}

inline Launch random_sample(const Sampling& sampling,
                            int64_t count,
                            int64_t limbs) {
  Launch l;
  l.config = sampling.config;
  l.variant = "sample";
  l.other_ops = 20 * count * limbs;
  return l;
}

// `blocks` ChaCha20 keystream blocks. Slot 0: output.
inline Config random_keystream_config(int64_t blocks) {
  return {{ceil_div(blocks, kRandomThreads)}, {kRandomThreads}};
}
inline Launch random_keystream(int64_t blocks) {
  Launch l;
  l.config = random_keystream_config(blocks);
  l.variant = "keystream";
  l.other_ops = 1000 * blocks;
  l.write(0, Role::random, 64 * blocks);
  return l;
}

// Expansion of the uniform key component of `digits` digits of `p.rows` rows
// with `rounds` cipher rounds. Slot 0: output.
inline Config seeded_key_config(int64_t digits, const Planes& p) {
  return {{ceil_div(p.n / kSeededKeyCoefficientsPerCall, kRandomThreads),
           p.rows,
           digits},
          {kRandomThreads}};
}
inline Launch seeded_key(int64_t rounds,
                         int64_t digits,
                         const Planes& p,
                         int64_t element) {
  Launch l;
  l.config = seeded_key_config(digits, p);
  l.variant = "seeded_key";
  const auto coefficients = digits * p.rows * p.n;
  l.other_ops = 6 * rounds * coefficients;
  l.write(0, Role::key, coefficients * element);
  return l;
}

// CKKS --------------------------------------------------------------------

enum class Galois { coefficient, ntt, add_ntt };

// Slots: 0 output (target of add_ntt), 1 input, 2 source indices, 3 source
// signs (coefficient).
inline Launch galois_automorphism(Galois kind,
                                  const Planes& p,
                                  int64_t element,
                                  const int64_t* bytes) {
  Launch l;
  l.config = tiled(p);
  l.other_ops = (kind == Galois::add_ntt ? 2 : 1) * p.count();
  l.gather(1, Role::ciphertext, bytes[1], 2, element, kBlockSize);
  if (kind == Galois::add_ntt)
    l.update(0, Role::ciphertext, bytes[0]);
  else
    l.write(0, Role::ciphertext, bytes[0]);
  l.read(2, Role::table, bytes[2]);
  if (kind == Galois::coefficient) l.read(3, Role::table, bytes[3]);
  return l;
}

inline Config moddown_prepare_config(const Planes& p) {
  return {{p.batch, ceil_div(p.n, kBlockSize), 1}, {kBlockSize}};
}

// Key-switch moddown, prepare kernel: the P rows `p` of the QP value scaled by
// the dropped-prime inverses. Slots: 0 P source, 1 P scratch, 2 inverse
// table.
inline Launch moddown_prepare(bool nearest,
                              const Planes& p,
                              int64_t element,
                              const int64_t* bytes) {
  Launch l;
  l.config = moddown_prepare_config(p);
  l.variant = nearest ? "nearest" : "floor";
  l.modmul(element, p.count() * (nearest ? 2 : 1));
  l.read(0, Role::ciphertext, bytes[0]);
  l.write(1, Role::ciphertext, bytes[1]);
  l.read(2, Role::table, bytes[2]);
  return l;
}

// Q rows that one moddown thread block handles.
inline constexpr int kModDownRows = 4;
inline int64_t moddown_rows_per_block(int64_t q_rows) {
  return std::max<int64_t>(1, std::min<int64_t>(kModDownRows, q_rows / 4));
}

inline Config moddown_config(const Planes& q, int64_t p_rows, int64_t element) {
  const auto rows = moddown_rows_per_block(q.rows);
  return {{q.batch, ceil_div(q.n, kBlockSize), ceil_div(q.rows, rows)},
          {kBlockSize},
          rows * p_rows * element};
}

// Key-switch moddown of `q` Q rows with `p_rows` P rows. Slots: 0 Q, 1 P
// scratch, 2 inverse table, 3 addend (when `addend`), 4 output.
inline Launch moddown(bool nearest,
                      const Planes& q,
                      int64_t p_rows,
                      bool addend,
                      int64_t element,
                      const int64_t* bytes) {
  Launch l;
  l.config = moddown_config(q, p_rows, element);
  l.variant = nearest ? "nearest" : "floor";
  l.modmul(element, q.count() * (p_rows + 1));
  l.other_ops = 2 * q.count();
  l.read(0, Role::ciphertext, bytes[0]);
  l.read(1, Role::ciphertext, bytes[1]);
  l.read(2, Role::table, bytes[2]);
  if (addend) l.read(3, Role::ciphertext, bytes[3]);
  l.write(4, Role::ciphertext, bytes[4]);
  return l;
}

inline Config products_config(int64_t rounds, const Planes& p) {
  if (rounds == 0) return tiled(p);
  return {{p.batch,
           ceil_div(p.n / kSeededKeyCoefficientsPerCall, kSeededBlockSize),
           p.rows},
          {kSeededBlockSize}};
}

// Accumulation of one decomposition digit `p` times one key digit into two
// accumulators, with `rounds` cipher rounds per expanded coefficient for a
// seeded key (0 for a stored key). Slots: 0 digit, 1 accumulator 0,
// 2 accumulator 1, 3 source indices (when `permuted`), 4 key digit.
inline Launch digit_products(int64_t rounds,
                             bool permuted,
                             const Planes& p,
                             int64_t element,
                             const int64_t* bytes) {
  Launch l;
  const auto plane = p.rows * p.n * element;
  l.config = products_config(rounds, p);
  if (rounds > 0) l.variant = "seeded";
  l.modmul(element, 2 * p.count());
  l.read(0, Role::ciphertext, bytes[0]);
  l.update(1, Role::ciphertext, bytes[1]);
  l.update(2, Role::ciphertext, bytes[2]);
  if (permuted) l.read(3, Role::table, p.n * 4);
  l.other_ops = 6 * rounds * p.count();
  l.read(4, Role::key, (rounds > 0 ? 1 : 2) * plane);
  return l;
}

// Rotations of one hoisted decomposition that share a product launch.
inline constexpr int kMaximumGroupedRotations = 16;

// Accumulation of `digits` decomposition digits times the key digits of
// `count` rotations into their accumulator pairs. Slots: digit d at d; for
// rotation r, accumulator 0 at digits + 4r, accumulator 1 at digits + 4r + 1,
// source indices (when `permuted`) at digits + 4r + 2 and key at
// digits + 4r + 3.
inline Launch grouped_products(int64_t rounds,
                               bool permuted,
                               int64_t digits,
                               int64_t count,
                               const Planes& p,
                               int64_t element,
                               const int64_t* bytes) {
  Launch l;
  const auto plane = p.rows * p.n * element;
  l.config = products_config(rounds, p);
  if (rounds > 0) l.variant = "seeded";
  l.modmul(element, 2 * count * digits * p.count());
  for (int d = 0; d < digits; ++d) l.read(d, Role::ciphertext, bytes[d]);
  for (int r = 0; r < count; ++r) {
    const int slot = static_cast<int>(digits + 4 * r);
    l.update(slot, Role::ciphertext, p.batch * plane);
    l.update(slot + 1, Role::ciphertext, p.batch * plane);
    if (permuted) l.read(slot + 2, Role::table, p.n * 4);
  }
  l.other_ops = 6 * rounds * count * digits * p.count();
  for (int r = 0; r < count; ++r)
    l.read(static_cast<int>(digits + 4 * r + 3),
           Role::key,
           (rounds > 0 ? 1 : 2) * digits * plane);
  return l;
}

// Tensor product of two two-component ciphertexts. Slots: 0-3 lhs0, lhs1,
// rhs0, rhs1; 4-6 d0, d1, d2.
inline Launch tensor_product(const Planes& p,
                             int64_t element,
                             const int64_t* bytes) {
  Launch l;
  l.config = tiled(p);
  l.modmul(element, 4 * p.count());
  l.other_ops = p.count();
  for (int s = 0; s < 4; ++s) l.read(s, Role::ciphertext, bytes[s]);
  for (int s = 4; s < 7; ++s) l.write(s, Role::ciphertext, bytes[s]);
  return l;
}

// Addition of a plaintext to a ciphertext component; `plaintexts` operands
// (prepared, compressed, or strided and implicit). Slots: 0 ciphertext,
// 1 output, 2... plaintexts.
inline Launch add_plaintext(int plaintexts,
                            const Planes& p,
                            const int64_t* bytes) {
  Launch l;
  l.config = tiled(p);
  l.other_ops = 3 * p.count();
  l.read(0, Role::ciphertext, bytes[0]);
  l.write(1, Role::ciphertext, bytes[1]);
  for (int s = 2; s < 2 + plaintexts; ++s) l.read(s, Role::plaintext, bytes[s]);
  return l;
}

}  // namespace fhelium::work

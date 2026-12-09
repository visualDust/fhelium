#include "fhelium-compiler/Cost/Model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace fhelium::cost {
namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

// Accesses to pages of kPageBytes, ordered by page, node and
// access.
struct Pages {
  std::vector<int64_t> access;
  std::vector<int64_t> page;
  std::vector<int64_t> node;
  std::vector<int64_t> bytes;
  std::vector<char> read;
  std::vector<char> write;

  size_t size() const { return page.size(); }
};

Pages pages_of(const WorkGraph& g, const std::vector<int64_t>& node_of) {
  struct Entry {
    int64_t page, node, access, bytes;
  };
  std::vector<Entry> entries;
  for (size_t s = 0; s < g.address.size(); ++s) {
    const auto address = g.address[s];
    const auto extent = std::max(g.read[s], g.write[s]);
    if (address == 0 || extent <= 0) continue;
    const auto first = address / kPageBytes;
    const auto last = (address + extent - 1) / kPageBytes;
    for (auto page = first; page <= last; ++page) {
      const auto low = std::max(address, page * kPageBytes);
      const auto high = std::min(address + extent, (page + 1) * kPageBytes);
      entries.push_back(
          {page, node_of[s], static_cast<int64_t>(s), high - low});
    }
  }
  std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
    if (a.page != b.page) return a.page < b.page;
    if (a.node != b.node) return a.node < b.node;
    return a.access < b.access;
  });
  Pages p;
  const auto count = entries.size();
  p.access.resize(count);
  p.page.resize(count);
  p.node.resize(count);
  p.bytes.resize(count);
  p.read.resize(count);
  p.write.resize(count);
  for (size_t i = 0; i < count; ++i) {
    const auto& e = entries[i];
    p.access[i] = e.access;
    p.page[i] = e.page;
    p.node[i] = e.node;
    p.bytes[i] = e.bytes;
    p.read[i] = g.read[e.access] > 0;
    p.write[i] = g.write[e.access] > 0;
  }
  return p;
}

// Fenwick tree of two weights over times [0, size).
class Sums {
 public:
  explicit Sums(size_t size) : tree_(size + 1) {}
  void add(int64_t at, double written, double clean) {
    for (auto i = static_cast<size_t>(at) + 1; i < tree_.size(); i += i & -i) {
      tree_[i][0] += written;
      tree_[i][1] += clean;
    }
  }
  // Sums of times [0, end).
  std::array<double, 2> prefix(int64_t end) const {
    std::array<double, 2> sum{0, 0};
    for (auto i = static_cast<size_t>(end); i > 0; i -= i & -i) {
      sum[0] += tree_[i][0];
      sum[1] += tree_[i][1];
    }
    return sum;
  }

 private:
  std::vector<std::array<double, 2>> tree_;
};

// Per page access: whether a read hits L2, and whether a write reaches device
// memory.
//
// The reuse distance of an access is the bytes of distinct pages accessed
// since the previous access of its page (zero within one node); calls repeat,
// so a page's first access follows its last access of the previous call.
// Every page counts with its bytes, except that read-only fills count with
// weight kCleanFillWeight toward the distance of a page whose previous access
// wrote it. Accesses fall on average midway through their nodes. An access
// hits when its distance is below the reuse capacity. A write reaches device
// memory unless every later access of the page up to its next write hits, so
// a dirty page that is overwritten while cached is written back once.
void reuse(size_t n,
           const Pages& p,
           double capacity,
           std::vector<char>& hit,
           std::vector<char>& written_back) {
  const auto count = p.size();
  hit.assign(count, 0);
  written_back.assign(count, 0);
  if (count == 0) return;
  // Pages (groups of equal page) and their bytes.
  std::vector<int64_t> group(count), group_begin;
  std::vector<double> weight;
  for (size_t i = 0; i < count; ++i) {
    if (i == 0 || p.page[i] != p.page[i - 1]) {
      group_begin.push_back(static_cast<int64_t>(i));
      weight.push_back(0);
    }
    group[i] = static_cast<int64_t>(group_begin.size()) - 1;
    weight.back() = std::max(weight.back(), static_cast<double>(p.bytes[i]));
  }
  const auto groups = group_begin.size();
  // Distinct (node, page) entries in page order, whether the node writes the
  // page, and the bytes of the pages each node writes and only reads.
  std::vector<int64_t> distinct;
  std::vector<char> dirty;
  for (size_t i = 0; i < count; ++i) {
    if (i == 0 || group[i] != group[i - 1] || p.node[i] != p.node[i - 1]) {
      distinct.push_back(static_cast<int64_t>(i));
      dirty.push_back(0);
    }
    dirty.back() |= p.write[i];
  }
  const auto d = distinct.size();
  std::vector<std::array<double, 2>> footprint(n, {0, 0});
  for (size_t k = 0; k < d; ++k)
    footprint[p.node[distinct[k]]][dirty[k] ? 0 : 1] +=
        weight[group[distinct[k]]];
  // Entries over two calls: k at node t and d + k at n + t; each entry's
  // previous entry of its page. Distinct entries of a page are ordered by
  // node, so the first entry of a page in the second call follows its last
  // in the first.
  const auto entries = 2 * d;
  std::vector<int64_t> at(entries), previous(entries, -1);
  std::vector<char> previous_dirty(entries, 0);
  for (size_t k = 0; k < d; ++k) {
    at[k] = p.node[distinct[k]];
    at[d + k] = at[k] + static_cast<int64_t>(n);
  }
  for (size_t k = 0; k < d; ++k) {
    const bool first = k == 0 || group[distinct[k]] != group[distinct[k - 1]];
    if (!first) {
      previous[k] = at[k - 1];
      previous_dirty[k] = dirty[k - 1];
      previous[d + k] = at[d + k - 1];
      previous_dirty[d + k] = dirty[k - 1];
    } else {
      // Last entry of this page in the first call.
      auto last = k;
      while (last + 1 < d && group[distinct[last + 1]] == group[distinct[k]])
        ++last;
      previous[d + k] = at[last];
      previous_dirty[d + k] = dirty[last];
    }
  }
  // The distinct bytes accessed between the previous access p and now are the
  // weights of entries at times s in (p, now) whose previous entry is at or
  // before p. Queries in order of p add the entries with previous <= p.
  std::vector<int64_t> by_previous(entries), queries(d);
  std::iota(by_previous.begin(), by_previous.end(), 0);
  std::sort(by_previous.begin(), by_previous.end(), [&](int64_t a, int64_t b) {
    return previous[a] < previous[b];
  });
  std::iota(queries.begin(), queries.end(), int64_t(d));
  std::sort(queries.begin(), queries.end(), [&](int64_t a, int64_t b) {
    return previous[a] < previous[b];
  });
  Sums sums(2 * n);
  std::vector<double> distance(count, 0.0);
  size_t added = 0;
  for (const auto q : queries) {
    const auto before = previous[q];
    while (added < entries && previous[by_previous[added]] <= before) {
      const auto e = by_previous[added++];
      const auto w = weight[group[distinct[e % d]]];
      sums.add(at[e], dirty[e % d] ? w : 0.0, dirty[e % d] ? 0.0 : w);
    }
    const auto upper = sums.prefix(at[q]);
    const auto lower = sums.prefix(before + 1);
    std::array<double, 2> reach{upper[0] - lower[0], upper[1] - lower[1]};
    const auto& a = footprint[before % static_cast<int64_t>(n)];
    const auto& b = footprint[at[q] - static_cast<int64_t>(n)];
    reach[0] += 0.5 * (a[0] + b[0]);
    reach[1] += 0.5 * (a[1] + b[1]);
    const double fill = previous_dirty[q] ? kCleanFillWeight : 1.0;
    distance[distinct[q - d]] = reach[0] + fill * reach[1];
  }
  for (size_t i = 0; i < count; ++i) hit[i] = distance[i] < capacity;

  // Write-back: a write is absorbed when all accesses of its page up to and
  // including the next write hit. The owner of an access is the latest write
  // of its page before it, wrapping to the page's last write.
  std::vector<int64_t> last_write(groups, -1);
  for (size_t i = 0; i < count; ++i)
    if (p.write[i]) last_write[group[i]] = static_cast<int64_t>(i);
  std::vector<char> evicted(count, 0);
  int64_t latest = -1;
  for (size_t i = 0; i < count; ++i) {
    if (static_cast<int64_t>(i) == group_begin[group[i]]) latest = -1;
    const auto owner = latest >= 0 ? latest : last_write[group[i]];
    if (owner >= 0 && !hit[i]) evicted[owner] = 1;
    if (p.write[i]) latest = static_cast<int64_t>(i);
  }
  for (size_t i = 0; i < count; ++i) written_back[i] = p.write[i] && evicted[i];
}

}  // namespace

std::string family(const std::string& name, const std::string& variant) {
  std::string base = name;
  if (base.rfind("void ", 0) == 0) base.erase(0, 5);
  const std::string anonymous = "(anonymous namespace)::";
  for (auto at = base.find(anonymous); at != std::string::npos;
       at = base.find(anonymous, at))
    base.erase(at, anonymous.size());
  base = base.substr(0, base.find_first_of("<("));
  // Content hash of generated kernels: "_" and 12 hexadecimal digits.
  if (base.size() >= 13 && base[base.size() - 13] == '_' &&
      std::all_of(base.end() - 12, base.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
      }))
    base.erase(base.size() - 13);
  if (!variant.empty() && variant != "generated") base += "/" + variant;
  return base;
}

Estimate evaluate(const WorkGraph& g, const Prices& m, const Options& o) {
  const auto n = g.size();
  const auto streams = g.read.size();
  Estimate e;
  auto resize = [n](std::vector<double>& v) { v.assign(n, 0.0); };
  for (auto* v : {&e.seconds,
                  &e.compute_seconds,
                  &e.memory_seconds,
                  &e.peak_seconds,
                  &e.latency_seconds,
                  &e.inflight_bytes,
                  &e.dispatch_seconds,
                  &e.dram_seconds,
                  &e.l2_seconds,
                  &e.transfer_seconds,
                  &e.floor_seconds,
                  &e.overhead_seconds,
                  &e.dram_bytes,
                  &e.l2_bytes,
                  &e.waves,
                  &e.resident_blocks})
    resize(*v);

  // Compute, waves, threads resident at once and block dispatch per node.
  std::vector<double> concurrent(n, 1.0);
  for (size_t i = 0; i < n; ++i) {
    if (m.cpu) {
      e.compute_seconds[i] =
          g.modmul32[i] / m.modmul32 + g.modmul64[i] / m.modmul64;
      const auto integer = g.other_ops[i] + g.instructions[i];
      if (integer) e.compute_seconds[i] += integer / m.integer_ops;
      e.waves[i] = e.resident_blocks[i] = 1;
      continue;
    }
    const auto blocks = static_cast<double>(g.blocks[i]);
    const auto threads = static_cast<double>(g.threads[i]);
    const auto warps = std::ceil(std::max(threads, 1.0) / m.warp_size);
    double resident = std::min(m.max_blocks, std::floor(m.max_warps / warps));
    if (g.registers[i] > 0)
      resident = std::min(
          resident,
          std::floor(m.registers /
                     std::max(g.registers[i] * warps * m.warp_size, 1.0)));
    if (g.shared_bytes[i] > 0)
      resident = std::min(
          resident, std::floor(m.shared_memory / (g.shared_bytes[i] + 1024.0)));
    resident = std::max(resident, 1.0);
    const auto waves = blocks / (m.multiprocessors * resident);
    const auto coverage = std::min(1.0, blocks / m.multiprocessors);
    // Below one wave the uncovered multiprocessors idle; above it blocks of
    // the last wave overlap the tails of earlier ones.
    const auto scale = waves >= 1 ? 1.0 : 1 / std::max(coverage, 1e-30);
    e.compute_seconds[i] =
        ((g.instructions[i] > 0
              ? 0.0
              : g.modmul32[i] / m.modmul32 + g.modmul64[i] / m.modmul64) +
         g.other_ops[i] / m.integer_ops + g.instructions[i] / m.integer_ops) *
        scale;
    concurrent[i] =
        std::min(blocks, m.multiprocessors * resident) * std::max(threads, 1.0);
    e.dispatch_seconds[i] = blocks * m.block_seconds;
    e.waves[i] = waves;
    e.resident_blocks[i] = resident;
  }

  // L2 hits of reads and written-back fractions of writes per access.
  std::vector<int64_t> node_of(streams);
  for (size_t i = 0; i < n; ++i)
    for (auto s = i ? g.access_end[i - 1] : 0; s < g.access_end[i]; ++s)
      node_of[s] = static_cast<int64_t>(i);
  const auto pages = pages_of(g, node_of);
  std::vector<char> hit, written_back;
  reuse(n, pages, m.reuse_capacity, hit, written_back);
  std::vector<double> extent(streams, 0.0), hits(streams, 0.0),
      known(streams, 0.0), back(streams, 0.0);
  for (size_t i = 0; i < pages.size(); ++i) {
    const auto s = pages.access[i];
    const auto w = static_cast<double>(pages.bytes[i]);
    extent[s] += w * pages.read[i];
    hits[s] += w * (pages.read[i] && hit[i]);
    known[s] += w * pages.write[i];
    back[s] += w * written_back[i];
  }
  for (size_t s = 0; s < streams; ++s) {
    hits[s] /= std::max(extent[s], 1.0);
    back[s] = known[s] > 0 ? back[s] / std::max(known[s], 1.0) : 1.0;
  }
  // Local memory of register spills stays in L2 when the stacks of the
  // threads resident at once fit in the reuse capacity.
  for (size_t s = 0; s < streams; ++s) {
    if (g.role[s] != static_cast<int8_t>(Role::local)) continue;
    const auto i = node_of[s];
    const auto stack =
        g.allocation_bytes[s] /
        static_cast<double>(std::max<int64_t>(g.blocks[i] * g.threads[i], 1));
    const bool fits = stack * concurrent[i] <= m.reuse_capacity;
    hits[s] = fits;
    back[s] = !fits;
  }
  for (size_t s = 0; s < o.hits.size(); ++s)
    if (!std::isnan(o.hits[s])) hits[s] = o.hits[s];

  // Kernel-family factors per (kernel, variant).
  std::unordered_map<int64_t, Factors> factors_of;
  const bool priced = o.families && !m.families.empty();
  auto factors = [&](size_t i) {
    Factors f;
    if (g.kind[i] != static_cast<int8_t>(NodeKind::kernel) || g.kernel[i] < 0)
      return f;
    const auto key = g.kernel[i] * static_cast<int64_t>(g.strings.size() + 1) +
                     (g.variant[i] + 1);
    auto found = factors_of.find(key);
    if (found != factors_of.end()) return found->second;
    auto entry = m.families.find(
        family(g.strings[g.kernel[i]],
               g.variant[i] >= 0 ? g.strings[g.variant[i]] : ""));
    if (entry != m.families.end()) {
      f = entry->second;
      if (!priced) {
        f.compute = f.memory = 1;
        f.floor_seconds = 0;
      }
    }
    return factors_of[key] = f;
  };

  const auto overhead = o.graph ? m.graph_node_seconds : m.launch_seconds;
  for (size_t i = 0; i < n; ++i) {
    const bool copy = g.kind[i] == static_cast<int8_t>(NodeKind::copy);
    const bool kernel = g.kind[i] == static_cast<int8_t>(NodeKind::kernel);
    double dram_bytes = 0, l2_bytes = 0, dram = 0, l2 = 0, sector = 0,
           latency = 0;
    for (auto s = i ? g.access_end[i - 1] : 0; s < g.access_end[i]; ++s) {
      const auto read = static_cast<double>(g.read[s]);
      const auto write = static_cast<double>(g.write[s]);
      const auto h = hits[s];
      dram_bytes += read * (1 - h) + write * back[s];
      l2_bytes += read * h + write * (1 - back[s]);
      if (copy) {
        dram += (read + write) / m.dram_copy;
        continue;
      }
      dram += read * (1 - h) / m.dram_read + write * back[s] / m.dram_write;
      l2 += read * h / m.l2_read + write * (1 - back[s]) / m.l2_write;
      // Reads move whole 32-byte sectors from L2 to the multiprocessors; a
      // gather's line requests each cost L2 request processing.
      sector += g.requests[s] > 0 ? g.requests[s] / m.l2_requests +
                                        g.sectors[s] / m.l2_sectors
                                  : g.sectors[s] / m.l2_read;
      latency += read * (h * m.l2_latency + (1 - h) * m.dram_latency);
    }
    double memory = std::max(dram + l2, sector);
    const bool transfer = i < o.transfer.size() && o.transfer[i];
    if (i < o.memory.size() && !std::isnan(o.memory[i])) memory = o.memory[i];
    // Little's law: each resident thread keeps its in-flight bytes
    // outstanding for one load latency per round.
    latency /= kernel ? concurrent[i] : kInfinity;
    const auto f = factors(i);
    const auto compute = e.compute_seconds[i] * f.compute;
    latency /= f.inflight_bytes;
    const auto memory_factor = kernel ? f.memory : 1.0;
    e.peak_seconds[i] = memory;
    memory *= memory_factor;
    const auto issue =
        kernel ? std::max(e.dispatch_seconds[i] + latency, f.floor_seconds)
               : 0.0;
    const auto node_overhead = transfer ? 0.0 : overhead;
    e.seconds[i] = std::max(std::max(compute, memory), issue) + node_overhead;
    e.compute_seconds[i] = compute;
    e.memory_seconds[i] = memory;
    e.latency_seconds[i] = latency;
    e.inflight_bytes[i] = f.inflight_bytes;
    e.dram_seconds[i] = transfer ? 0.0 : dram * memory_factor;
    e.l2_seconds[i] = transfer ? 0.0 : l2 * memory_factor;
    e.transfer_seconds[i] = transfer ? memory : 0.0;
    e.floor_seconds[i] = kernel ? f.floor_seconds : 0.0;
    e.overhead_seconds[i] = node_overhead;
    e.dram_bytes[i] = dram_bytes;
    e.l2_bytes[i] = l2_bytes;
  }

  // Live bytes at every node: all rows, and rows of storage that exists
  // before the graph.
  std::vector<int64_t> total(n + 1, 0), before(n + 1, 0);
  const auto end = static_cast<int64_t>(n);
  for (size_t r = 0; n && r < g.life_bytes.size(); ++r) {
    const auto size = std::max<int64_t>(g.life_bytes[r], 0);
    const auto start = std::clamp<int64_t>(g.life_start[r], 0, end);
    const auto stop = std::clamp<int64_t>(g.life_end[r], 0, end);
    if (stop <= start) continue;
    total[start] += size;
    total[stop] -= size;
    const auto storage = static_cast<Storage>(g.life_storage[r]);
    if (start == 0 &&
        (storage == Storage::input || storage == Storage::resident)) {
      before[start] += size;
      before[stop] -= size;
    }
  }
  e.live_bytes.resize(n);
  int64_t live = 0, old = 0;
  for (size_t i = 0; i < n; ++i) {
    live += total[i];
    old += before[i];
    e.peak_bytes = std::max(e.peak_bytes, live);
    e.persistent_bytes = std::max(e.persistent_bytes, old);
    e.live_bytes[i] = live - old;
  }
  return e;
}

}  // namespace fhelium::cost

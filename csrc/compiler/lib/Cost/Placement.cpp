#include "fhelium-compiler/Cost/Placement.h"

#include <algorithm>
#include <numeric>
#include <utility>

namespace fhelium::cost {

namespace {

// Placed buffers indexed by lifetime: a segment tree over positions holds
// each placed interval at its canonical nodes, so a query visits only the
// nonempty subtrees that intersect its lifetime.
class Lifetimes {
 public:
  explicit Lifetimes(size_t positions) {
    while (width < positions) width <<= 1;
    items.resize(2 * width);
    counts.assign(2 * width, 0);
  }

  void insert(int64_t start, int64_t stop, int64_t offset, int64_t end) {
    int32_t item = placed.size();
    placed.push_back({offset, end});
    seen.push_back(0);
    add(1, 0, width - 1, start, stop, item);
  }

  // Append the (offset, end) of every placed interval meeting [start, stop].
  void overlapping(int64_t start,
                   int64_t stop,
                   std::vector<std::pair<int64_t, int64_t>>& out) {
    ++query;
    collect(1, 0, width - 1, start, stop, out);
  }

 private:
  size_t width = 1;
  std::vector<std::vector<int32_t>> items;
  std::vector<int32_t> counts;  // intervals stored in each subtree
  std::vector<std::pair<int64_t, int64_t>> placed;
  std::vector<uint32_t> seen;
  uint32_t query = 0;

  void add(size_t node,
           int64_t low,
           int64_t high,
           int64_t start,
           int64_t stop,
           int32_t item) {
    if (stop < low || high < start) return;
    ++counts[node];
    if (start <= low && high <= stop) {
      items[node].push_back(item);
      return;
    }
    int64_t middle = (low + high) / 2;
    add(2 * node, low, middle, start, stop, item);
    add(2 * node + 1, middle + 1, high, start, stop, item);
  }

  void collect(size_t node,
               int64_t low,
               int64_t high,
               int64_t start,
               int64_t stop,
               std::vector<std::pair<int64_t, int64_t>>& out) {
    if (!counts[node] || stop < low || high < start) return;
    for (int32_t item : items[node])
      if (seen[item] != query) {
        seen[item] = query;
        out.push_back(placed[item]);
      }
    if (low == high) return;
    int64_t middle = (low + high) / 2;
    collect(2 * node, low, middle, start, stop, out);
    collect(2 * node + 1, middle + 1, high, start, stop, out);
  }
};

}  // namespace

std::vector<int64_t> place(const std::vector<int64_t>& sizes,
                           const std::vector<int64_t>& first,
                           const std::vector<int64_t>& last,
                           int64_t positions,
                           int64_t alignment) {
  std::vector<size_t> order(sizes.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
    if (sizes[x] != sizes[y]) return sizes[x] > sizes[y];
    return first[x] < first[y];
  });
  Lifetimes placed(static_cast<size_t>(std::max<int64_t>(positions, 1)));
  std::vector<int64_t> offsets(sizes.size(), 0);
  std::vector<std::pair<int64_t, int64_t>> busy;
  for (size_t buffer : order) {
    busy.clear();
    placed.overlapping(first[buffer], last[buffer], busy);
    std::sort(busy.begin(), busy.end());
    int64_t offset = 0;
    for (auto [begin, end] : busy) {
      if (offset + sizes[buffer] <= begin) break;
      offset = std::max(offset, (end + alignment - 1) / alignment * alignment);
    }
    offsets[buffer] = offset;
    placed.insert(first[buffer], last[buffer], offset, offset + sizes[buffer]);
  }
  return offsets;
}

}  // namespace fhelium::cost

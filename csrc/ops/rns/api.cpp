#include <algorithm>

#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include "backends.h"
#include "weighted_sums.h"

#include <ATen/ops/from_blob.h>

#include "../common/backend_dispatch.h"
#include "../common/overlap.h"
#include "../common/rns_batch.h"
#include "../operations/composition.h"

#undef FHELIUM_DISPATCH_NAMESPACE
#define FHELIUM_DISPATCH_NAMESPACE "fhelium::rns::"

namespace fhelium::rns {

using detail::for_each_rns_batch_block;
using detail::rns_batch_collapses;

namespace {

// GPU weighted-sum kernels access four adjacent residues with one 16-byte
// aligned vector load or store.
bool vector_aligned(const at::Tensor& rows) {
  return rows.stride(-1) == 1 &&
         reinterpret_cast<uintptr_t>(rows.data_ptr()) % 16 == 0 &&
         rows.stride(0) % 4 == 0 && rows.stride(1) % 4 == 0;
}

WeightedSumLayout parse_layout(const std::string& name, bool& dense) {
  dense = name == "dense";
  if (dense || name == "cyclic") return WeightedSumLayout::kCyclic;
  if (name == "contiguous") return WeightedSumLayout::kContiguous;
  TORCH_CHECK_VALUE(name == "strided_sparse",
                    "montgomery_weighted_sums plaintext layout must be dense, "
                    "cyclic, contiguous or strided_sparse, got ",
                    name);
  return WeightedSumLayout::kStridedSparse;
}

// Ciphertext operands of a weighted-sum matrix whose result is `out`, a
// contiguous [component, group, *batch, limb, N] Tensor.
WeightedSumOperands ciphertext_operands(at::TensorList ciphertexts,
                                        int64_t group_count,
                                        const at::Tensor& rns_params,
                                        const at::Tensor& out) {
  constexpr const char* operation = "montgomery_weighted_sums";
  const auto terms = static_cast<int64_t>(ciphertexts.size());
  TORCH_CHECK_VALUE(terms > 0 && group_count > 0,
                    operation,
                    " requires a nonempty term list and at least one group");
  WeightedSumOperands sums;
  sums.group_count = group_count;
  sums.component_count = ciphertexts[0].size(0);
  const auto reference = view_rns_batch_3d(ciphertexts[0], "ciphertexts[0]");
  const int64_t ring = reference.size(2);
  TORCH_CHECK_VALUE((ring & (ring - 1)) == 0,
                    operation,
                    " requires a power-of-two ring dimension");
  check_rns_parameter_rows(reference, rns_params, operation);
  TORCH_CHECK_VALUE(rns_params.scalar_type() == reference.scalar_type(),
                    operation,
                    " requires RNS parameters with the residue dtype");
  sums.ciphertexts.reserve(terms);
  for (const auto& ciphertext : ciphertexts) {
    auto rows = view_rns_batch_3d(ciphertext, "ciphertext term");
    TORCH_CHECK_VALUE(rows.sizes() == reference.sizes() &&
                          rows.scalar_type() == reference.scalar_type() &&
                          rows.device() == reference.device() &&
                          detail::storage_disjoint(out, ciphertext),
                      operation,
                      " requires ciphertexts of one shape, dtype and device, "
                      "disjoint from the output");
    sums.ciphertexts.push_back(std::move(rows));
  }
  // Each term's vector loads require aligned adjacent residues.
  for (auto& rows : sums.ciphertexts)
    if (!vector_aligned(rows)) rows = rows.clone();
  sums.common_ciphertext_strides = std::all_of(
      sums.ciphertexts.begin(), sums.ciphertexts.end(), [&](const auto& rows) {
        return rows.strides() == sums.ciphertexts[0].strides();
      });
  return sums;
}

// Checks one stored plaintext item [plaintext_batch, limb, U] against the
// ciphertext terms and records its batch extent.
void check_plaintext_item(WeightedSumOperands& sums,
                          const at::Tensor& rows,
                          bool dense,
                          bool first) {
  const auto& reference = sums.ciphertexts[0];
  const int64_t extent = rows.size(2);
  const int64_t ring = reference.size(2);
  TORCH_CHECK_VALUE(
      rows.size(1) == reference.size(1) &&
          (reference.size(0) / sums.component_count) % rows.size(0) == 0 &&
          rows.scalar_type() == reference.scalar_type() &&
          rows.device() == reference.device() &&
          (first || rows.size(0) == sums.plaintext_batch) &&
          (dense ? extent == ring
                 : extent < ring && (extent & (extent - 1)) == 0),
      "montgomery_weighted_sums requires plaintexts [*batch, limb, U] of one "
      "batch extent that broadcasts over the ciphertext batch, with U = N for "
      "dense and a power of two U < N for compressed layouts, on the "
      "ciphertext device and dtype");
  sums.plaintext_batch = rows.size(0);
}

// Plaintexts given as one Tensor per (group, term) in row-major order.
void list_operands(WeightedSumOperands& sums,
                   at::TensorList plaintexts,
                   c10::ArrayRef<std::string> layouts,
                   at::TensorList implicit,
                   const at::Tensor& out) {
  constexpr const char* operation = "montgomery_weighted_sums";
  const int64_t limbs = sums.ciphertexts[0].size(1);
  TORCH_CHECK_VALUE(
      static_cast<int64_t>(plaintexts.size()) ==
          sums.group_count * static_cast<int64_t>(sums.ciphertexts.size()),
      operation,
      " requires group_count * term_count plaintexts");
  TORCH_CHECK_VALUE(layouts.size() <= 1 || layouts.size() == plaintexts.size(),
                    operation,
                    " requires no layout, one shared layout or one layout per "
                    "plaintext");
  sums.plaintexts.reserve(plaintexts.size());
  sums.implicit.resize(plaintexts.size());
  sums.layouts.reserve(plaintexts.size());
  size_t next_implicit = 0;
  for (size_t index = 0; index < plaintexts.size(); ++index) {
    bool dense = layouts.empty();
    const auto layout =
        layouts.empty()
            ? WeightedSumLayout::kCyclic
            : parse_layout(layouts[layouts.size() == 1 ? 0 : index], dense);
    auto rows = view_rns_batch_3d(plaintexts[index], "plaintext term");
    check_plaintext_item(sums, rows, dense, index == 0);
    TORCH_CHECK_VALUE(detail::storage_disjoint(out, plaintexts[index]),
                      operation,
                      " requires plaintexts disjoint from the output");
    if (layout == WeightedSumLayout::kStridedSparse) {
      TORCH_CHECK_VALUE(next_implicit < implicit.size(),
                        operation,
                        " requires one implicit Tensor per strided_sparse "
                        "plaintext");
      auto values = implicit[next_implicit++];
      TORCH_CHECK_VALUE(values.dim() >= 1 &&
                            values.numel() == sums.plaintext_batch * limbs &&
                            values.scalar_type() == rows.scalar_type() &&
                            values.device() == rows.device(),
                        operation,
                        " requires one implicit value per plaintext batch "
                        "element and limb");
      sums.implicit[index] = values.contiguous();
      sums.sparse = true;
    }
    rows = rows.contiguous();
    sums.plaintexts.push_back(vector_aligned(rows) ? rows : rows.clone());
    sums.layouts.push_back(layout);
  }
  TORCH_CHECK_VALUE(next_implicit == implicit.size(),
                    operation,
                    " received implicit Tensors without strided_sparse "
                    "plaintexts");
}

// Whether the items [*batch, limb, U] of a Tensor with `leading` item axes
// are contiguous and 16-byte aligned.
bool aligned_items(const at::Tensor& values, int64_t leading) {
  int64_t extent = 1;
  for (int64_t axis = values.dim() - 1; axis >= leading; --axis) {
    if (values.size(axis) != 1 && values.stride(axis) != extent) return false;
    extent *= values.size(axis);
  }
  bool aligned = reinterpret_cast<uintptr_t>(values.data_ptr()) % 16 == 0 &&
                 values.size(-1) % 4 == 0;
  for (int64_t axis = 0; axis < leading; ++axis)
    aligned = aligned && values.stride(axis) % 4 == 0;
  return aligned;
}

// One [group, term, *batch, limb, U] Tensor of plaintext items.
void stacked_operands(WeightedSumOperands& sums,
                      const at::Tensor& plaintexts,
                      const std::string& layout_name,
                      const std::optional<at::Tensor>& implicit,
                      const at::Tensor& out) {
  constexpr const char* operation = "montgomery_weighted_sums_stacked";
  const auto terms = static_cast<int64_t>(sums.ciphertexts.size());
  TORCH_CHECK_VALUE(plaintexts.dim() >= 4 &&
                        plaintexts.size(0) == sums.group_count &&
                        plaintexts.size(1) == terms,
                    operation,
                    " requires plaintexts [group, term, *batch, limb, U] with "
                    "one item per ciphertext term");
  bool dense = false;
  const auto layout = parse_layout(layout_name, dense);
  auto stacked = plaintexts;
  if (!aligned_items(stacked, 2)) stacked = stacked.contiguous().clone();
  check_plaintext_item(
      sums, view_rns_batch_3d(stacked[0][0], "plaintext item"), dense, true);
  TORCH_CHECK_VALUE(detail::storage_disjoint(out, stacked),
                    operation,
                    " requires plaintexts disjoint from the output");
  sums.stacked = stacked;
  sums.term_stride = stacked.stride(1);
  sums.group_stride = stacked.stride(0);
  sums.extent = stacked.size(-1);
  sums.layouts = {layout};
  if (layout == WeightedSumLayout::kStridedSparse) {
    TORCH_CHECK_VALUE(
        implicit.has_value() && implicit->dim() >= 3 &&
            implicit->size(0) == sums.group_count &&
            implicit->size(1) == terms &&
            implicit->numel() == sums.group_count * terms *
                                     sums.plaintext_batch *
                                     sums.ciphertexts[0].size(1) &&
            implicit->scalar_type() == stacked.scalar_type() &&
            implicit->device() == stacked.device(),
        operation,
        " requires implicit values [group, term, *batch, limb] for a "
        "strided_sparse layout");
    auto values = *implicit;
    if (!aligned_items(values, 2)) values = values.contiguous();
    sums.stacked_implicit = values;
    sums.implicit_term_stride = values.stride(1);
    sums.implicit_group_stride = values.stride(0);
    sums.sparse = true;
  }
}

// Plaintext words of a bound table whose items have `plaintext_batch` batch
// elements of `extent` stored values per limb.
void table_operands(WeightedSumOperands& sums,
                    const at::Tensor& table,
                    const std::string& layout_name,
                    int64_t extent,
                    int64_t plaintext_batch) {
  constexpr const char* operation = "montgomery_weighted_sums_table";
  bool dense = false;
  const auto layout = parse_layout(layout_name, dense);
  const auto& reference = sums.ciphertexts[0];
  const int64_t ring = reference.size(2);
  TORCH_CHECK_VALUE(
      plaintext_batch > 0 &&
          (reference.size(0) / sums.component_count) % plaintext_batch == 0 &&
          (dense ? extent == ring
                 : extent < ring && (extent & (extent - 1)) == 0),
      operation,
      " requires a plaintext batch extent that broadcasts over the "
      "ciphertext batch and U = N for dense and a power of two U < N for "
      "compressed layouts");
  const int64_t words = sums.group_count *
                        static_cast<int64_t>(sums.ciphertexts.size()) *
                        (layout == WeightedSumLayout::kStridedSparse ? 2 : 1);
  TORCH_CHECK_VALUE(table.scalar_type() == at::kLong && table.dim() == 1 &&
                        table.is_contiguous() && table.numel() == words &&
                        table.device() == reference.device(),
                    operation,
                    " requires a contiguous int64 table of ",
                    words,
                    " words on the ciphertext device");
  sums.table = table;
  sums.extent = extent;
  sums.plaintext_batch = plaintext_batch;
  sums.layouts = {layout};
  sums.sparse = layout == WeightedSumLayout::kStridedSparse;
}

// The CPU loop reads a Tensor per plaintext: the items of a stacked Tensor
// or of a table become views.
void list_items(WeightedSumOperands& sums) {
  const auto options = sums.ciphertexts[0].options();
  const auto terms = static_cast<int64_t>(sums.ciphertexts.size());
  const int64_t count = sums.group_count * terms;
  const auto layout = sums.layouts[0];
  const int64_t limbs = sums.ciphertexts[0].size(1);
  sums.plaintexts.resize(count);
  sums.implicit.resize(count);
  sums.layouts.assign(count, layout);
  for (int64_t group = 0; group < sums.group_count; ++group)
    for (int64_t term = 0; term < terms; ++term) {
      const int64_t index = group * terms + term;
      if (sums.stacked.defined()) {
        sums.plaintexts[index] =
            view_rns_batch_3d(sums.stacked[group][term], "plaintext item");
        if (sums.sparse)
          sums.implicit[index] =
              sums.stacked_implicit[group][term].reshape({-1});
        continue;
      }
      const int64_t* words = sums.table.data_ptr<int64_t>();
      const int64_t word = words[term * sums.group_count + group];
      sums.plaintexts[index] =
          at::from_blob(reinterpret_cast<void*>(static_cast<uintptr_t>(word) &
                                                weighted_sums::kAddressMask),
                        {sums.plaintext_batch, limbs, sums.extent},
                        options);
      if (sums.sparse)
        sums.implicit[index] =
            at::from_blob(reinterpret_cast<void*>(static_cast<intptr_t>(
                              words[count + term * sums.group_count + group])),
                          {sums.plaintext_batch * limbs},
                          options);
    }
  sums.stacked = at::Tensor();
  sums.stacked_implicit = at::Tensor();
  sums.table = at::Tensor();
}

std::vector<int64_t> weighted_sums_shape(at::TensorList ciphertexts,
                                         int64_t group_count) {
  TORCH_CHECK_VALUE(!ciphertexts.empty() && ciphertexts[0].dim() >= 3,
                    "montgomery_weighted_sums requires ciphertext terms of "
                    "layout [component, *batch, limb, N]");
  std::vector<int64_t> shape{ciphertexts[0].size(0), group_count};
  shape.insert(shape.end(),
               ciphertexts[0].sizes().begin() + 1,
               ciphertexts[0].sizes().end());
  return shape;
}

// Evaluates into `out` with the plaintext operands that `plaintexts` adds to
// the ciphertext operands.
template <typename Plaintexts>
void weighted_sums_into(at::TensorList ciphertexts,
                        int64_t group_count,
                        const at::Tensor& rns_params,
                        at::Tensor& out,
                        const Plaintexts& plaintexts) {
  // Ciphertext terms are flattened over [component, *batch]. A batch slice of
  // component-major terms does not merge with the component axis, so each
  // component then forms its own call.
  if (ciphertexts[0].size(0) > 1 && !rns_batch_collapses(ciphertexts, 0)) {
    for (int64_t component = 0; component < out.size(0); ++component) {
      std::vector<at::Tensor> terms;
      for (const auto& ciphertext : ciphertexts)
        terms.push_back(ciphertext.narrow(0, component, 1));
      auto part = out.narrow(0, component, 1);
      weighted_sums_into(terms, group_count, rns_params, part, plaintexts);
    }
    return;
  }
  auto sums = ciphertext_operands(ciphertexts, group_count, rns_params, out);
  plaintexts(sums, out);
  if (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0) {
    FHELIUM_DISPATCH_CPU_GPU(
        montgomery_weighted_sums_out, sums, rns_params, out);
    return;
  }
  auto aligned = at::empty_like(out);
  FHELIUM_DISPATCH_CPU_GPU(
      montgomery_weighted_sums_out, sums, rns_params, aligned);
  out.copy_(aligned);
}

void check_sums_out(at::TensorList ciphertexts,
                    int64_t group_count,
                    const at::Tensor& out,
                    const char* operation) {
  const auto shape = weighted_sums_shape(ciphertexts, group_count);
  TORCH_CHECK_VALUE(out.sizes() == c10::IntArrayRef(shape) &&
                        out.scalar_type() == ciphertexts[0].scalar_type() &&
                        out.device() == ciphertexts[0].device() &&
                        out.is_contiguous(),
                    operation,
                    " requires a contiguous output of shape ",
                    c10::IntArrayRef(shape),
                    " with the ciphertext dtype and device");
}

}  // namespace

void montgomery_weighted_sums_out(at::TensorList ciphertexts,
                                  at::TensorList plaintexts,
                                  c10::ArrayRef<std::string> layouts,
                                  at::TensorList implicit,
                                  int64_t group_count,
                                  const at::Tensor& rns_params,
                                  at::Tensor& out) {
  check_sums_out(ciphertexts, group_count, out, "montgomery_weighted_sums_out");
  weighted_sums_into(ciphertexts,
                     group_count,
                     rns_params,
                     out,
                     [&](WeightedSumOperands& sums, const at::Tensor& target) {
                       list_operands(
                           sums, plaintexts, layouts, implicit, target);
                     });
}

at::Tensor montgomery_weighted_sums(at::TensorList ciphertexts,
                                    at::TensorList plaintexts,
                                    c10::ArrayRef<std::string> layouts,
                                    at::TensorList implicit,
                                    int64_t group_count,
                                    const at::Tensor& rns_params) {
  auto out = at::empty(weighted_sums_shape(ciphertexts, group_count),
                       ciphertexts[0].options());
  montgomery_weighted_sums_out(
      ciphertexts, plaintexts, layouts, implicit, group_count, rns_params, out);
  return out;
}

void montgomery_weighted_sums_stacked_out(
    at::TensorList ciphertexts,
    const at::Tensor& plaintexts,
    const std::string& layout,
    const std::optional<at::Tensor>& implicit,
    const at::Tensor& rns_params,
    at::Tensor& out) {
  TORCH_CHECK_VALUE(plaintexts.dim() >= 4,
                    "montgomery_weighted_sums_stacked requires plaintexts "
                    "[group, term, *batch, limb, U]");
  const int64_t group_count = plaintexts.size(0);
  check_sums_out(
      ciphertexts, group_count, out, "montgomery_weighted_sums_stacked_out");
  weighted_sums_into(ciphertexts,
                     group_count,
                     rns_params,
                     out,
                     [&](WeightedSumOperands& sums, const at::Tensor& target) {
                       stacked_operands(
                           sums, plaintexts, layout, implicit, target);
                       if (sums.ciphertexts[0].is_cpu()) list_items(sums);
                     });
}

at::Tensor montgomery_weighted_sums_stacked(
    at::TensorList ciphertexts,
    const at::Tensor& plaintexts,
    const std::string& layout,
    const std::optional<at::Tensor>& implicit,
    const at::Tensor& rns_params) {
  TORCH_CHECK_VALUE(plaintexts.dim() >= 4,
                    "montgomery_weighted_sums_stacked requires plaintexts "
                    "[group, term, *batch, limb, U]");
  auto out = at::empty(weighted_sums_shape(ciphertexts, plaintexts.size(0)),
                       ciphertexts[0].options());
  montgomery_weighted_sums_stacked_out(
      ciphertexts, plaintexts, layout, implicit, rns_params, out);
  return out;
}

void montgomery_weighted_sums_table_out(at::TensorList ciphertexts,
                                        const at::Tensor& table,
                                        const std::string& layout,
                                        int64_t extent,
                                        int64_t plaintext_batch,
                                        int64_t group_count,
                                        const at::Tensor& rns_params,
                                        at::Tensor& out) {
  check_sums_out(
      ciphertexts, group_count, out, "montgomery_weighted_sums_table_out");
  weighted_sums_into(ciphertexts,
                     group_count,
                     rns_params,
                     out,
                     [&](WeightedSumOperands& sums, const at::Tensor&) {
                       table_operands(
                           sums, table, layout, extent, plaintext_batch);
                       if (sums.ciphertexts[0].is_cpu()) list_items(sums);
                     });
}

at::Tensor montgomery_weighted_sums_table(at::TensorList ciphertexts,
                                          const at::Tensor& table,
                                          const std::string& layout,
                                          int64_t extent,
                                          int64_t plaintext_batch,
                                          int64_t group_count,
                                          const at::Tensor& rns_params) {
  auto out = at::empty(weighted_sums_shape(ciphertexts, group_count),
                       ciphertexts[0].options());
  montgomery_weighted_sums_table_out(ciphertexts,
                                     table,
                                     layout,
                                     extent,
                                     plaintext_batch,
                                     group_count,
                                     rns_params,
                                     out);
  return out;
}

at::Tensor weighted_sum_plaintext_table(at::TensorList members,
                                        at::IntArrayRef items,
                                        const std::string& layout_name,
                                        at::TensorList implicit,
                                        int64_t group_count) {
  constexpr const char* operation = "weighted_sum_plaintext_table";
  const auto count = static_cast<int64_t>(items.size());
  TORCH_CHECK_VALUE(
      count > 0 && group_count > 0 && count % group_count == 0 &&
          static_cast<int64_t>(members.size()) == count,
      operation,
      " requires one member per item and a multiple of group_count items");
  bool dense = false;
  const auto layout = parse_layout(layout_name, dense);
  const bool sparse = layout == WeightedSumLayout::kStridedSparse;
  TORCH_CHECK_VALUE(!sparse || implicit.size() == members.size(),
                    operation,
                    " requires one implicit Tensor per member for a "
                    "strided_sparse layout");
  const int64_t terms = count / group_count;
  auto table = at::empty({count * (sparse ? 2 : 1)}, at::kLong);
  int64_t* words = table.data_ptr<int64_t>();
  const auto item_view = [&](const at::Tensor& member, int64_t item) {
    return item < 0 ? member : member.select(0, item);
  };
  const auto first = item_view(members[0], items[0]);
  for (int64_t index = 0; index < count; ++index) {
    const auto rows = item_view(members[index], items[index]);
    TORCH_CHECK_VALUE(rows.sizes() == first.sizes() &&
                          rows.scalar_type() == first.scalar_type() &&
                          rows.device() == first.device() &&
                          aligned_items(rows, 0),
                      operation,
                      " requires contiguous, 16-byte aligned plaintext items "
                      "of one shape, dtype and device");
    const int64_t group = index / terms;
    const int64_t term = index % terms;
    words[term * group_count + group] =
        weighted_sums::plaintext_word(rows.data_ptr(), rows.size(-1), layout);
    if (sparse) {
      const auto values = item_view(implicit[index], items[index]);
      TORCH_CHECK_VALUE(values.is_contiguous(),
                        operation,
                        " requires contiguous implicit rows");
      words[count + term * group_count + group] =
          static_cast<int64_t>(reinterpret_cast<intptr_t>(values.data_ptr()));
    }
  }
  return table;
}

void montgomery_weighted_sum_out(at::TensorList ciphertexts,
                                 at::TensorList plaintexts,
                                 c10::ArrayRef<std::string> layouts,
                                 at::TensorList implicit,
                                 const at::Tensor& rns_params,
                                 at::Tensor& out) {
  TORCH_CHECK_VALUE(!ciphertexts.empty() &&
                        out.sizes() == ciphertexts[0].sizes() &&
                        out.scalar_type() == ciphertexts[0].scalar_type() &&
                        out.device() == ciphertexts[0].device(),
                    "montgomery_weighted_sum_out requires an output with the "
                    "ciphertext shape, dtype and device");
  // One group is written through the group axis of a contiguous view.
  if (out.is_contiguous()) {
    auto grouped = out.unsqueeze(1);
    montgomery_weighted_sums_out(
        ciphertexts, plaintexts, layouts, implicit, 1, rns_params, grouped);
    return;
  }
  out.copy_(montgomery_weighted_sum(
      ciphertexts, plaintexts, layouts, implicit, rns_params));
}

at::Tensor montgomery_weighted_sum(at::TensorList ciphertexts,
                                   at::TensorList plaintexts,
                                   c10::ArrayRef<std::string> layouts,
                                   at::TensorList implicit,
                                   const at::Tensor& rns_params) {
  TORCH_CHECK_VALUE(!ciphertexts.empty(),
                    "montgomery_weighted_sum requires at least one term");
  auto out = at::empty_like(ciphertexts[0], at::MemoryFormat::Contiguous);
  montgomery_weighted_sum_out(
      ciphertexts, plaintexts, layouts, implicit, rns_params, out);
  return out;
}

namespace {

// Checks the output of an elementwise out form: the shape, dtype and device
// of `like`, and either `like` itself or storage-disjoint from it.
void check_elementwise_out(const at::Tensor& out,
                           const at::Tensor& like,
                           const char* operation) {
  TORCH_CHECK_VALUE(
      out.sizes() == like.sizes() && out.scalar_type() == like.scalar_type() &&
          out.device() == like.device() &&
          (detail::same_elements(out, like) ||
           detail::storage_disjoint(out, like)),
      operation,
      " requires an output with the operand shape, dtype and device that is "
      "the operand or disjoint from it");
}

}  // namespace

namespace {

// Out forms of two-operand elementwise operations. The batch shapes of `lhs`
// and `rhs` broadcast to the batch shape of `out`; both operands reach the
// backend as metadata-only views of that batch shape, with stride zero on
// repeated axes. `out` is the broadcast `lhs` itself or disjoint from it.
template <typename Dispatch>
void broadcast_binary_out(const at::Tensor& lhs,
                          const at::Tensor& rhs,
                          at::Tensor& out,
                          const char* operation,
                          Dispatch&& dispatch) {
  const auto batch = detail::broadcast_rns_batch(lhs, 0, rhs, 0, operation);
  const auto left = detail::expand_rns_batch(lhs, 0, batch);
  check_elementwise_out(out, left, operation);
  dispatch(left, detail::expand_rns_batch(rhs, 0, batch), out);
}

at::Tensor broadcast_binary_result(const at::Tensor& lhs,
                                   const at::Tensor& rhs,
                                   const char* operation) {
  const auto batch = detail::broadcast_rns_batch(lhs, 0, rhs, 0, operation);
  return at::empty(detail::rns_shape_with_batch(lhs, 0, batch), lhs.options());
}

}  // namespace

at::Tensor montgomery_mul(const at::Tensor& lhs,
                          const at::Tensor& rhs,
                          const at::Tensor& rns_params) {
  auto out = broadcast_binary_result(lhs, rhs, "montgomery_mul");
  montgomery_mul_out(lhs, rhs, rns_params, out);
  return out;
}

void montgomery_mul_cyclic_compressed_out(const at::Tensor& lhs,
                                          const at::Tensor& compressed_rhs,
                                          const at::Tensor& rns_params,
                                          at::Tensor& out) {
  TORCH_CHECK_VALUE(
      detail::storage_disjoint(out, compressed_rhs),
      "montgomery_mul_cyclic_compressed_out requires an output disjoint from "
      "compressed_rhs");
  broadcast_binary_out(
      lhs,
      compressed_rhs,
      out,
      "montgomery_mul_cyclic_compressed_out",
      [&](const auto& lhs, const auto& rhs, auto& out) {
        FHELIUM_DISPATCH_CPU_GPU(
            montgomery_mul_cyclic_compressed_out, lhs, rhs, rns_params, out);
      });
}

void montgomery_mul_contiguous_compressed_out(const at::Tensor& lhs,
                                              const at::Tensor& compressed_rhs,
                                              const at::Tensor& rns_params,
                                              at::Tensor& out) {
  TORCH_CHECK_VALUE(detail::storage_disjoint(out, compressed_rhs),
                    "montgomery_mul_contiguous_compressed_out requires an "
                    "output disjoint from "
                    "compressed_rhs");
  broadcast_binary_out(lhs,
                       compressed_rhs,
                       out,
                       "montgomery_mul_contiguous_compressed_out",
                       [&](const auto& lhs, const auto& rhs, auto& out) {
                         FHELIUM_DISPATCH_CPU_GPU(
                             montgomery_mul_contiguous_compressed_out,
                             lhs,
                             rhs,
                             rns_params,
                             out);
                       });
}

at::Tensor montgomery_mul_cyclic_compressed(const at::Tensor& lhs,
                                            const at::Tensor& compressed_rhs,
                                            const at::Tensor& rns_params) {
  auto out = broadcast_binary_result(
      lhs, compressed_rhs, "montgomery_mul_cyclic_compressed");
  montgomery_mul_cyclic_compressed_out(lhs, compressed_rhs, rns_params, out);
  return out;
}

at::Tensor montgomery_mul_contiguous_compressed(
    const at::Tensor& lhs,
    const at::Tensor& compressed_rhs,
    const at::Tensor& rns_params) {
  auto out = broadcast_binary_result(
      lhs, compressed_rhs, "montgomery_mul_contiguous_compressed");
  montgomery_mul_contiguous_compressed_out(
      lhs, compressed_rhs, rns_params, out);
  return out;
}

void montgomery_mul_row_scalars_(at::Tensor& residues,
                                 const at::Tensor& row_scalars,
                                 const at::Tensor& rns_params) {
  for_each_rns_batch_block(
      [&](auto& residues) {
        FHELIUM_DISPATCH_CPU_GPU(
            montgomery_mul_row_scalars_, residues, row_scalars, rns_params);
      },
      residues);
}

void to_montgomery_(at::Tensor& standard_residues,
                    const at::Tensor& rns_params) {
  for_each_rns_batch_block(
      [&](auto& residues) {
        FHELIUM_DISPATCH_CPU_GPU(to_montgomery_, residues, rns_params);
      },
      standard_residues);
}

void from_montgomery_(at::Tensor& montgomery_residues,
                      const at::Tensor& rns_params) {
  for_each_rns_batch_block(
      [&](auto& residues) {
        FHELIUM_DISPATCH_CPU_GPU(from_montgomery_, residues, rns_params);
      },
      montgomery_residues);
}

void montgomery_mul_out(const at::Tensor& lhs,
                        const at::Tensor& rhs,
                        const at::Tensor& rns_params,
                        at::Tensor& out) {
  broadcast_binary_out(lhs,
                       rhs,
                       out,
                       "montgomery_mul_out",
                       [&](const auto& lhs, const auto& rhs, auto& out) {
                         FHELIUM_DISPATCH_CPU_GPU(
                             montgomery_mul_out, lhs, rhs, rns_params, out);
                       });
}

void add_lazy_out(const at::Tensor& lhs,
                  const at::Tensor& rhs,
                  const at::Tensor& rns_params,
                  at::Tensor& out) {
  broadcast_binary_out(lhs,
                       rhs,
                       out,
                       "add_lazy_out",
                       [&](const auto& lhs, const auto& rhs, auto& out) {
                         FHELIUM_DISPATCH_CPU_GPU(
                             add_lazy_out, lhs, rhs, rns_params, out);
                       });
}

at::Tensor add_lazy(const at::Tensor& lhs,
                    const at::Tensor& rhs,
                    const at::Tensor& rns_params) {
  auto out = broadcast_binary_result(lhs, rhs, "add_lazy");
  add_lazy_out(lhs, rhs, rns_params, out);
  return out;
}

void add_lazy_with_twice_modulus_out(const at::Tensor& lhs,
                                     const at::Tensor& rhs,
                                     const at::Tensor& twice_modulus,
                                     at::Tensor& out) {
  broadcast_binary_out(
      lhs,
      rhs,
      out,
      "add_lazy_with_twice_modulus_out",
      [&](const auto& lhs, const auto& rhs, auto& out) {
        FHELIUM_DISPATCH_CPU_GPU(
            add_lazy_with_twice_modulus_out, lhs, rhs, twice_modulus, out);
      });
}

at::Tensor add_lazy_with_twice_modulus(const at::Tensor& lhs,
                                       const at::Tensor& rhs,
                                       const at::Tensor& twice_modulus) {
  auto out = broadcast_binary_result(lhs, rhs, "add_lazy_with_twice_modulus");
  add_lazy_with_twice_modulus_out(lhs, rhs, twice_modulus, out);
  return out;
}

void sub_lazy_out(const at::Tensor& lhs,
                  const at::Tensor& rhs,
                  const at::Tensor& rns_params,
                  at::Tensor& out) {
  broadcast_binary_out(lhs,
                       rhs,
                       out,
                       "sub_lazy_out",
                       [&](const auto& lhs, const auto& rhs, auto& out) {
                         FHELIUM_DISPATCH_CPU_GPU(
                             sub_lazy_out, lhs, rhs, rns_params, out);
                       });
}

at::Tensor sub_lazy(const at::Tensor& lhs,
                    const at::Tensor& rhs,
                    const at::Tensor& rns_params) {
  auto out = broadcast_binary_result(lhs, rhs, "sub_lazy");
  sub_lazy_out(lhs, rhs, rns_params, out);
  return out;
}

void add_standard_out(const at::Tensor& lhs,
                      const at::Tensor& rhs,
                      const at::Tensor& rns_params,
                      at::Tensor& out) {
  broadcast_binary_out(lhs,
                       rhs,
                       out,
                       "add_standard_out",
                       [&](const auto& lhs, const auto& rhs, auto& out) {
                         FHELIUM_DISPATCH_CPU_GPU(
                             add_standard_out, lhs, rhs, rns_params, out);
                       });
}

at::Tensor add_standard(const at::Tensor& lhs,
                        const at::Tensor& rhs,
                        const at::Tensor& rns_params) {
  auto out = broadcast_binary_result(lhs, rhs, "add_standard");
  add_standard_out(lhs, rhs, rns_params, out);
  return out;
}

void add_standard_(at::Tensor& lhs,
                   const at::Tensor& rhs,
                   const at::Tensor& rns_params) {
  add_standard_out(lhs, rhs, rns_params, lhs);
}

namespace {

// A batch that does not merge into one strided axis is iterated over its first
// axis other than `dim`.
void sum_standard_batch_into(const at::Tensor& source,
                             int64_t dim,
                             const at::Tensor& rns_params,
                             at::Tensor& out) {
  if (rns_batch_collapses(source, 0) && rns_batch_collapses(out, 0))
    FHELIUM_DISPATCH_CPU_GPU(
        sum_standard_batch_out, source, dim, rns_params, out);
  const int64_t axis = dim == 0 ? 1 : 0;
  for (int64_t index = 0; index < source.size(axis); ++index) {
    auto part = out.select(0, index);
    sum_standard_batch_into(
        source.select(axis, index), dim == 0 ? 0 : dim - 1, rns_params, part);
  }
}

}  // namespace

void sum_standard_batch_out(const at::Tensor& source,
                            int64_t dim,
                            const at::Tensor& rns_params,
                            at::Tensor& out) {
  TORCH_CHECK_VALUE(dim >= 0 && dim <= source.dim() - 3,
                    "sum_standard_batch dim must select a leading batch axis");
  auto sizes = source.sizes().vec();
  sizes.erase(sizes.begin() + dim);
  TORCH_CHECK_VALUE(out.sizes() == c10::IntArrayRef(sizes) &&
                        out.scalar_type() == source.scalar_type() &&
                        out.device() == source.device() &&
                        detail::storage_disjoint(out, source),
                    "sum_standard_batch_out requires an output of shape ",
                    c10::IntArrayRef(sizes),
                    " with the source dtype and device, disjoint from it");
  sum_standard_batch_into(source, dim, rns_params, out);
}

at::Tensor sum_standard_batch(const at::Tensor& source,
                              int64_t dim,
                              const at::Tensor& rns_params) {
  TORCH_CHECK_VALUE(dim >= 0 && dim <= source.dim() - 3,
                    "sum_standard_batch dim must select a leading batch axis");
  auto sizes = source.sizes().vec();
  sizes.erase(sizes.begin() + dim);
  auto out = at::empty(sizes, source.options());
  sum_standard_batch_out(source, dim, rns_params, out);
  return out;
}

void sub_standard_out(const at::Tensor& lhs,
                      const at::Tensor& rhs,
                      const at::Tensor& rns_params,
                      at::Tensor& out) {
  broadcast_binary_out(lhs,
                       rhs,
                       out,
                       "sub_standard_out",
                       [&](const auto& lhs, const auto& rhs, auto& out) {
                         FHELIUM_DISPATCH_CPU_GPU(
                             sub_standard_out, lhs, rhs, rns_params, out);
                       });
}

at::Tensor sub_standard(const at::Tensor& lhs,
                        const at::Tensor& rhs,
                        const at::Tensor& rns_params) {
  auto out = broadcast_binary_result(lhs, rhs, "sub_standard");
  sub_standard_out(lhs, rhs, rns_params, out);
  return out;
}

void sub_standard_(at::Tensor& lhs,
                   const at::Tensor& rhs,
                   const at::Tensor& rns_params) {
  sub_standard_out(lhs, rhs, rns_params, lhs);
}

void negate_standard_out(const at::Tensor& source,
                         const at::Tensor& rns_params,
                         at::Tensor& out) {
  check_elementwise_out(out, source, "negate_standard_out");
  for_each_rns_batch_block(
      [&](auto& source, auto& out) {
        FHELIUM_DISPATCH_CPU_GPU(negate_standard_out, source, rns_params, out);
      },
      source,
      out);
}

at::Tensor negate_standard(const at::Tensor& source,
                           const at::Tensor& rns_params) {
  auto out = at::empty_like(source);
  negate_standard_out(source, rns_params, out);
  return out;
}

void negate_standard_(at::Tensor& source, const at::Tensor& rns_params) {
  negate_standard_out(source, rns_params, source);
}

void montgomery_mul_row_scalars_standard_out(const at::Tensor& residues,
                                             const at::Tensor& row_scalars,
                                             const at::Tensor& rns_params,
                                             at::Tensor& out) {
  TORCH_CHECK_VALUE(
      out.sizes() == residues.sizes() &&
          out.scalar_type() == residues.scalar_type() &&
          out.device() == residues.device() &&
          (detail::same_elements(out, residues) ||
           detail::storage_disjoint(out, residues)),
      "montgomery_mul_row_scalars_standard_out requires an output with the "
      "residue "
      "shape, dtype and device that is the input or disjoint from it");
  for_each_rns_batch_block(
      [&](auto& residues, auto& out) {
        FHELIUM_DISPATCH_CPU_GPU(montgomery_mul_row_scalars_standard_out,
                                 residues,
                                 row_scalars,
                                 rns_params,
                                 out);
      },
      residues,
      out);
}

void moddown_rescale_numerator_out(const at::Tensor& base,
                                   const at::Tensor& products,
                                   const at::Tensor& p_times_base,
                                   const at::Tensor& q_parameters,
                                   int64_t drop_count,
                                   at::Tensor& numerator,
                                   at::Tensor& dropped) {
  const auto q_rows = base.size(-2);
  TORCH_CHECK_VALUE(
      products.size(-2) >= q_rows && drop_count >= 0 && drop_count <= q_rows &&
          numerator.sizes() == base.sizes() &&
          dropped.size(-2) == drop_count + products.size(-2) - q_rows &&
          dropped.sizes().slice(0, dropped.dim() - 2) ==
              base.sizes().slice(0, base.dim() - 2) &&
          products.sizes().slice(0, products.dim() - 2) ==
              base.sizes().slice(0, base.dim() - 2),
      "moddown_rescale_numerator_out requires base [*, Q, N], products "
      "[*, Q + P, N], numerator [*, Q, N] and dropped [*, drop + P, N]");
  TORCH_CHECK_VALUE(detail::storage_disjoint(numerator, dropped) &&
                        detail::storage_disjoint(numerator, products) &&
                        detail::storage_disjoint(dropped, products) &&
                        detail::storage_disjoint(dropped, base),
                    "moddown_rescale_numerator_out requires outputs disjoint "
                    "from each other and from products");
  for_each_rns_batch_block(
      [&](auto& base, auto& products, auto& numerator, auto& dropped) {
        FHELIUM_DISPATCH_CPU_GPU(moddown_rescale_numerator_out,
                                 base,
                                 products,
                                 p_times_base,
                                 q_parameters,
                                 drop_count,
                                 numerator,
                                 dropped);
      },
      base,
      products,
      numerator,
      dropped);
}

at::Tensor montgomery_mul_row_scalars_standard(const at::Tensor& residues,
                                               const at::Tensor& row_scalars,
                                               const at::Tensor& rns_params) {
  auto out = at::empty_like(residues);
  montgomery_mul_row_scalars_standard_out(
      residues, row_scalars, rns_params, out);
  return out;
}

void reduce_to_standard_(at::Tensor& lazy_residues,
                         const at::Tensor& rns_params) {
  for_each_rns_batch_block(
      [&](auto& residues) {
        FHELIUM_DISPATCH_CPU_GPU(reduce_to_standard_, residues, rns_params);
      },
      lazy_residues);
}

void center_residues_(at::Tensor& standard_residues,
                      const at::Tensor& rns_params) {
  for_each_rns_batch_block(
      [&](auto& residues) {
        FHELIUM_DISPATCH_CPU_GPU(center_residues_, residues, rns_params);
      },
      standard_residues);
}

void shift_residues_positive_(at::Tensor& centered_residues,
                              const at::Tensor& rns_params) {
  for_each_rns_batch_block(
      [&](auto& residues) {
        FHELIUM_DISPATCH_CPU_GPU(
            shift_residues_positive_, residues, rns_params);
      },
      centered_residues);
}

at::Tensor lift_integer_coefficients(const at::Tensor& coefficients,
                                     const at::Tensor& twice_modulus) {
  FHELIUM_DISPATCH_CPU_GPU(
      lift_integer_coefficients, coefficients, twice_modulus);
}

#if defined(FHELIUM_WITH_CUDA)
namespace {

// The CUDA kernel stages a 16-target int32 matrix chunk in 48 KiB of shared
// memory, which admits up to 768 source rows; other inputs use the portable
// sum.
bool crt_kernel_applies(const at::Tensor& source, const at::Tensor& matrix) {
  return fhelium::detail::on_gpu(source) && source.scalar_type() == at::kInt &&
         matrix.size(0) * 16 * source.element_size() <= 48 * 1024;
}

}  // namespace
#endif

void crt_basis_extend_out(const at::Tensor& source_residues,
                          const at::Tensor& source_parameters,
                          const at::Tensor& target_parameters,
                          const at::Tensor& matrix,
                          const at::Tensor& target_reciprocals,
                          const std::optional<at::Tensor>& source_normalizers,
                          const std::optional<at::Tensor>& source_reciprocals,
                          const std::optional<at::Tensor>& target_offsets,
                          at::Tensor& output,
                          int64_t skip_row_start,
                          int64_t skip_row_count) {
  TORCH_CHECK_VALUE(skip_row_start >= 0 && skip_row_count >= 0 &&
                        skip_row_start + skip_row_count <= matrix.size(1),
                    "crt_basis_extend_out skipped rows exceed the target rows");
#if defined(FHELIUM_WITH_CUDA)
  if (crt_kernel_applies(source_residues, matrix)) {
    for_each_rns_batch_block(
        [&](auto& source, auto& output) {
          gpu::crt_basis_extend_out(source,
                                    source_parameters,
                                    target_parameters,
                                    matrix,
                                    target_reciprocals,
                                    source_normalizers,
                                    source_reciprocals,
                                    target_offsets,
                                    output,
                                    skip_row_start,
                                    skip_row_count);
        },
        source_residues,
        output);
    return;
  }
#endif
  output.copy_(detail_operations::portable_crt_basis_extend(source_residues,
                                                            source_parameters,
                                                            target_parameters,
                                                            matrix,
                                                            source_normalizers,
                                                            target_offsets));
}

at::Tensor crt_basis_extend(const at::Tensor& source_residues,
                            const at::Tensor& source_parameters,
                            const at::Tensor& target_parameters,
                            const at::Tensor& matrix,
                            const at::Tensor& target_reciprocals,
                            const std::optional<at::Tensor>& source_normalizers,
                            const std::optional<at::Tensor>& source_reciprocals,
                            const std::optional<at::Tensor>& target_offsets) {
#if defined(FHELIUM_WITH_CUDA)
  if (crt_kernel_applies(source_residues, matrix) &&
      !rns_batch_collapses(source_residues, 0)) {
    auto shape = source_residues.sizes().vec();
    shape[shape.size() - 2] = matrix.size(1);
    auto output = at::empty(shape, source_residues.options());
    crt_basis_extend_out(source_residues,
                         source_parameters,
                         target_parameters,
                         matrix,
                         target_reciprocals,
                         source_normalizers,
                         source_reciprocals,
                         target_offsets,
                         output);
    return output;
  }
  if (crt_kernel_applies(source_residues, matrix)) {
    return gpu::crt_basis_extend(source_residues,
                                 source_parameters,
                                 target_parameters,
                                 matrix,
                                 target_reciprocals,
                                 source_normalizers,
                                 source_reciprocals,
                                 target_offsets);
  }
#endif
  return detail_operations::portable_crt_basis_extend(source_residues,
                                                      source_parameters,
                                                      target_parameters,
                                                      matrix,
                                                      source_normalizers,
                                                      target_offsets);
}

at::Tensor mixed_radix_modup_tiled(const at::Tensor& source_residues,
                                   at::TensorList decomposition_tables,
                                   const at::Tensor& extension,
                                   const at::Tensor& parameters) {
  if (rns_batch_collapses(source_residues, 0))
    FHELIUM_DISPATCH_CUDA(mixed_radix_modup_tiled,
                          source_residues,
                          decomposition_tables,
                          extension,
                          parameters);
  auto shape = source_residues.sizes().vec();
  shape[shape.size() - 2] = parameters.size(1);
  auto out = at::empty(shape, source_residues.options());
  mixed_radix_modup_tiled_out(
      source_residues, decomposition_tables, extension, parameters, out);
  return out;
}

void mixed_radix_modup_tiled_out(const at::Tensor& source_residues,
                                 at::TensorList decomposition_tables,
                                 const at::Tensor& extension,
                                 const at::Tensor& parameters,
                                 at::Tensor& out) {
  for_each_rns_batch_block(
      [&](auto& source, auto& out) {
        FHELIUM_DISPATCH_CUDA(mixed_radix_modup_tiled_out,
                              source,
                              decomposition_tables,
                              extension,
                              parameters,
                              out);
      },
      source_residues,
      out);
}

at::Tensor mixed_radix_decompose(
    const at::Tensor& source_residues,
    const at::Tensor& mixed_radix_normalizers,
    const at::Tensor& mixed_radix_propagation_coefficients,
    const at::Tensor& modulus_lo,
    const at::Tensor& modulus_hi,
    const at::Tensor& neg_inv_modulus_lo,
    const at::Tensor& neg_inv_modulus_hi) {
  if (rns_batch_collapses(source_residues, 0))
    FHELIUM_DISPATCH_CPU_GPU(mixed_radix_decompose,
                             source_residues,
                             mixed_radix_normalizers,
                             mixed_radix_propagation_coefficients,
                             modulus_lo,
                             modulus_hi,
                             neg_inv_modulus_lo,
                             neg_inv_modulus_hi);
  auto out = at::empty_like(source_residues);
  mixed_radix_decompose_out(source_residues,
                            mixed_radix_normalizers,
                            mixed_radix_propagation_coefficients,
                            modulus_lo,
                            modulus_hi,
                            neg_inv_modulus_lo,
                            neg_inv_modulus_hi,
                            out);
  return out;
}

at::Tensor mixed_radix_basis_extend_to_montgomery(
    const at::Tensor& mixed_radix_components,
    const at::Tensor& basis_extension_coefficients,
    const at::Tensor& rns_params,
    int64_t destination_row_count) {
  if (rns_batch_collapses(mixed_radix_components, 0))
    FHELIUM_DISPATCH_CPU_GPU(mixed_radix_basis_extend_to_montgomery,
                             mixed_radix_components,
                             basis_extension_coefficients,
                             rns_params,
                             destination_row_count);
  auto shape = mixed_radix_components.sizes().vec();
  shape[shape.size() - 2] = destination_row_count;
  auto out = at::empty(shape, mixed_radix_components.options());
  mixed_radix_basis_extend_to_montgomery_out(mixed_radix_components,
                                             basis_extension_coefficients,
                                             rns_params,
                                             destination_row_count,
                                             out);
  return out;
}

void mixed_radix_decompose_out(
    const at::Tensor& source_residues,
    const at::Tensor& mixed_radix_normalizers,
    const at::Tensor& mixed_radix_propagation_coefficients,
    const at::Tensor& modulus_lo,
    const at::Tensor& modulus_hi,
    const at::Tensor& neg_inv_modulus_lo,
    const at::Tensor& neg_inv_modulus_hi,
    at::Tensor& out) {
  for_each_rns_batch_block(
      [&](auto& source, auto& out) {
        FHELIUM_DISPATCH_CPU_GPU(mixed_radix_decompose_out,
                                 source,
                                 mixed_radix_normalizers,
                                 mixed_radix_propagation_coefficients,
                                 modulus_lo,
                                 modulus_hi,
                                 neg_inv_modulus_lo,
                                 neg_inv_modulus_hi,
                                 out);
      },
      source_residues,
      out);
}

void mixed_radix_basis_extend_to_montgomery_out(
    const at::Tensor& mixed_radix_components,
    const at::Tensor& basis_extension_coefficients,
    const at::Tensor& rns_params,
    int64_t destination_row_count,
    at::Tensor& out) {
  for_each_rns_batch_block(
      [&](auto& components, auto& out) {
        FHELIUM_DISPATCH_CPU_GPU(mixed_radix_basis_extend_to_montgomery_out,
                                 components,
                                 basis_extension_coefficients,
                                 rns_params,
                                 destination_row_count,
                                 out);
      },
      mixed_radix_components,
      out);
}

}  // namespace fhelium::rns

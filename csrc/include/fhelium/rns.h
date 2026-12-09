#pragma once

#include <ATen/core/ATen_fwd.h>
#include <ATen/core/Tensor.h>
#include <c10/util/string_view.h>
#include <fhelium/export.h>
#include <fhelium/rns_parameters.h>

#include <cstdint>
#include <optional>
#include <string>

//! Modular arithmetic, representation conversion, and basis conversion on RNS
//! residue Tensors.
//!
//! A residue operand has shape `[*batch, limb, index]`. Limb $j$ holds residues
//! modulo the prime $q_j$ described by column $j$ of `rns_params` (row layout
//! in `fhelium/rns_parameters.h`), and the final axis holds polynomial
//! coefficients or NTT evaluations. Arithmetic functions preserve that domain.
//! Two-operand elementwise functions broadcast batch shapes as in
//! `torch.broadcast_shapes`: right-aligned, with missing or size-one axes
//! repeated, and the result has the broadcast batch shape. Repeated operand
//! elements are read in place; out and in-place forms write an output of the
//! result shape. Other functions view `*batch` as one axis without copying. No
//! function broadcasts the limb axis or the final axis. All Tensors of one
//! call have one integral dtype (int32 or int64 residues) and one device.
//!
//! A standard residue represents $x$ directly; a Montgomery residue represents
//! $x$ by $xR \bmod q_j$ with the Montgomery radix $R$ of `rns_params`.
//! Residues are stored in one of three ranges: reduced $[0, q_j)$, lazy $[0,
//! 2q_j)$, or centered $[-\lfloor q_j/2 \rfloor, \lfloor q_j/2 \rfloor]$.
//!
//! Functions without a trailing underscore return newly allocated Tensors that
//! do not alias an input. A trailing underscore marks a function that mutates
//! its first Tensor argument in place and keeps its storage. An `_out_`
//! function writes into the caller-owned `out` or `output` Tensor without
//! resizing it; that Tensor needs the shape of the functional result, the input
//! dtype and device, disjoint element addresses, and no overlap with any input
//! or table. All other Tensor arguments are read-only.

namespace fhelium::rns {

/// Multiplies two residue Tensors elementwise in Montgomery form.
///
/// Computes $c_j = a_j b_j R^{-1} \bmod q_j$ in the lazy range. With both
/// operands in Montgomery form, the result is the Montgomery form of the
/// product. The batch shapes of `lhs` and `rhs` broadcast.
FHELIUM_API at::Tensor montgomery_mul(const at::Tensor& lhs,
                                      const at::Tensor& rhs,
                                      const at::Tensor& rns_params);

/// Out form of `montgomery_mul`; writes the product into `out`, which has the
/// result shape.
FHELIUM_API void montgomery_mul_out(const at::Tensor& lhs,
                                    const at::Tensor& rhs,
                                    const at::Tensor& rns_params,
                                    at::Tensor& out);

/// Evaluates the weighted sum $y = \sum_t c_t \tilde p_t R^{-1} \bmod q_j$ of
/// ciphertext and plaintext terms.
///
/// `ciphertexts` and `plaintexts` are non-empty lists of equal length. Every
/// ciphertext has shape `[component, *batch, limb, N]` with power-of-two $N$
/// and residues in $[0, 2q_j)$. Plaintext $t$ is stored as `[*batch, limb, U]`
/// and broadcast over the component axis; $\tilde p_t$ is its expansion to $N$
/// entries under `layouts[t]`:
///
/// - `dense` ($U = N$): $\tilde p[i] = p[i]$;
/// - `cyclic`: $\tilde p[i] = p[i \bmod U]$;
/// - `contiguous`: $\tilde p[i] = p[\lfloor iU/N \rfloor]$;
/// - `strided_sparse`: $\tilde p[i] = p[iU/N]$ when $N/U$ divides $i$, and
///   otherwise the per-batch, per-limb implicit value.
///
/// `layouts` holds one entry per plaintext, one entry shared by all
/// plaintexts, or no entry for dense plaintexts. `implicit` holds one
/// `[*batch, limb]` Tensor per strided-sparse plaintext in plaintext order.
/// Compressed $U$ is a power of two below $N$. The result has the shape of
/// `ciphertexts[0]` and reduced residues.
FHELIUM_API at::Tensor montgomery_weighted_sum(
    at::TensorList ciphertexts,
    at::TensorList plaintexts,
    c10::ArrayRef<std::string> layouts,
    at::TensorList implicit,
    const at::Tensor& rns_params);

/// Out form of `montgomery_weighted_sum`; `out` has the shape, dtype and
/// device of `ciphertexts[0]` and is disjoint from every term.
FHELIUM_API void montgomery_weighted_sum_out(at::TensorList ciphertexts,
                                             at::TensorList plaintexts,
                                             c10::ArrayRef<std::string> layouts,
                                             at::TensorList implicit,
                                             const at::Tensor& rns_params,
                                             at::Tensor& out);

/// Evaluates `group_count` weighted sums that share one list of ciphertext
/// terms: $y_g = \sum_t c_t \tilde p_{g,t} R^{-1} \bmod q_j$.
///
/// `plaintexts` is a row-major matrix of `group_count` groups with one
/// plaintext per ciphertext: group $g$ uses `plaintexts[g * T + t]` for term
/// $t$, where $T$ is the number of ciphertexts. `layouts` and `implicit`
/// describe the plaintexts in this order as in `montgomery_weighted_sum`.
/// The result has shape `[component, group, *batch, limb, N]` with
/// `out[:, g]` the weighted sum of group $g$.
FHELIUM_API at::Tensor montgomery_weighted_sums(
    at::TensorList ciphertexts,
    at::TensorList plaintexts,
    c10::ArrayRef<std::string> layouts,
    at::TensorList implicit,
    int64_t group_count,
    const at::Tensor& rns_params);

/// Output form of `montgomery_weighted_sums`; `out` is contiguous with shape
/// `[component, group, *rest]` of the ciphertext terms and their dtype and
/// device.
FHELIUM_API void montgomery_weighted_sums_out(
    at::TensorList ciphertexts,
    at::TensorList plaintexts,
    c10::ArrayRef<std::string> layouts,
    at::TensorList implicit,
    int64_t group_count,
    const at::Tensor& rns_params,
    at::Tensor& out);

/// Evaluates `montgomery_weighted_sums` for plaintexts stored in one Tensor.
///
/// `plaintexts` has shape `[group, term, *batch, limb, U]`: item `[g, t]` is
/// the plaintext of group $g$ and term $t$ under the shared `layout`, read in
/// place at the strides of the two leading axes. `implicit` holds the
/// `[group, term, *batch, limb]` implicit values of a `strided_sparse`
/// layout. The result has shape `[component, group, *batch, limb, N]`.
FHELIUM_API at::Tensor montgomery_weighted_sums_stacked(
    at::TensorList ciphertexts,
    const at::Tensor& plaintexts,
    const std::string& layout,
    const std::optional<at::Tensor>& implicit,
    const at::Tensor& rns_params);

/// Output form of `montgomery_weighted_sums_stacked`.
FHELIUM_API void montgomery_weighted_sums_stacked_out(
    at::TensorList ciphertexts,
    const at::Tensor& plaintexts,
    const std::string& layout,
    const std::optional<at::Tensor>& implicit,
    const at::Tensor& rns_params,
    at::Tensor& out);

/// Evaluates `montgomery_weighted_sums` for plaintexts listed in a table that
/// `weighted_sum_plaintext_table` built.
///
/// `table` is the table on the ciphertext device. Every listed item is a
/// `[*batch, limb, U]` Tensor with `plaintext_batch` batch elements and
/// `extent` = $U$ under the shared `layout`. The items stay in their own
/// storage, which must remain allocated while the table is used.
FHELIUM_API at::Tensor montgomery_weighted_sums_table(
    at::TensorList ciphertexts,
    const at::Tensor& table,
    const std::string& layout,
    int64_t extent,
    int64_t plaintext_batch,
    int64_t group_count,
    const at::Tensor& rns_params);

/// Output form of `montgomery_weighted_sums_table`.
FHELIUM_API void montgomery_weighted_sums_table_out(
    at::TensorList ciphertexts,
    const at::Tensor& table,
    const std::string& layout,
    int64_t extent,
    int64_t plaintext_batch,
    int64_t group_count,
    const at::Tensor& rns_params,
    at::Tensor& out);

/// Builds the host table of `montgomery_weighted_sums_table` for the
/// row-major `group_count` x $T$ plaintext items: item $i$ is `members[i]`
/// when `items[i]` is negative and its batch item `items[i]` otherwise.
/// Items are contiguous `[*batch, limb, U]` Tensors of one shape and dtype at
/// 16-byte aligned addresses. A `strided_sparse` layout reads the implicit
/// values of item $i$ from `implicit[i]` in the same way. The result is a CPU
/// int64 Tensor that the caller copies to the ciphertext device.
FHELIUM_API at::Tensor weighted_sum_plaintext_table(at::TensorList members,
                                                    at::IntArrayRef items,
                                                    const std::string& layout,
                                                    at::TensorList implicit,
                                                    int64_t group_count);

/// Multiplies by a compressed right operand whose values repeat cyclically
/// along the final axis.
///
/// `compressed_rhs` has shape `[*compressed_batch, limb, U]`, where $U$ is a
/// power of two smaller than the final extent $N$ of `lhs`. Index $k$ of `lhs`
/// is multiplied by index $k \bmod U$ of `compressed_rhs`, as `montgomery_mul`
/// would with the expanded operand. The batch shapes of `lhs` and
/// `compressed_rhs` broadcast.
FHELIUM_API at::Tensor montgomery_mul_cyclic_compressed(
    const at::Tensor& lhs,
    const at::Tensor& compressed_rhs,
    const at::Tensor& rns_params);

/// Multiplies by a compressed right operand whose values repeat in contiguous
/// runs along the final axis.
///
/// `compressed_rhs` has shape `[*compressed_batch, limb, U]`, where $U$ is a
/// power of two smaller than the final extent $N$ of `lhs`. Index $k$ of `lhs`
/// is multiplied by index $\lfloor kU/N \rfloor$ of `compressed_rhs`, as
/// `montgomery_mul` would with the expanded operand. The batch shapes of `lhs`
/// and `compressed_rhs` broadcast.
FHELIUM_API at::Tensor montgomery_mul_contiguous_compressed(
    const at::Tensor& lhs,
    const at::Tensor& compressed_rhs,
    const at::Tensor& rns_params);

/// Out form of `montgomery_mul_cyclic_compressed`. `out` has the shape, dtype
/// and device of `lhs`, is `lhs` itself or disjoint from it, and is disjoint
/// from `compressed_rhs`.
FHELIUM_API void montgomery_mul_cyclic_compressed_out(
    const at::Tensor& lhs,
    const at::Tensor& compressed_rhs,
    const at::Tensor& rns_params,
    at::Tensor& out);

/// Out form of `montgomery_mul_contiguous_compressed`, with the output
/// requirements of `montgomery_mul_cyclic_compressed_out`.
FHELIUM_API void montgomery_mul_contiguous_compressed_out(
    const at::Tensor& lhs,
    const at::Tensor& compressed_rhs,
    const at::Tensor& rns_params,
    at::Tensor& out);

/// Multiplies every limb row by one Montgomery scalar in place.
///
/// `row_scalars` is a vector with one entry per limb. Each residue of limb $j$
/// becomes $x \cdot s_j R^{-1} \bmod q_j$ in the lazy range.
FHELIUM_API void montgomery_mul_row_scalars_(at::Tensor& residues,
                                             const at::Tensor& row_scalars,
                                             const at::Tensor& rns_params);

/// Converts standard residues to Montgomery form in place.
///
/// Each residue $x$ of limb $j$ becomes $xR \bmod q_j$, computed as a
/// Montgomery product with the `RNS_PARAM_R2` row. The result is in the lazy
/// range.
FHELIUM_API void to_montgomery_(at::Tensor& standard_residues,
                                const at::Tensor& rns_params);

/// Converts Montgomery residues to standard residues in place.
///
/// Each residue $y$ of limb $j$ becomes the Montgomery reduction $yR^{-1} \bmod
/// q_j$, in the lazy range.
FHELIUM_API void from_montgomery_(at::Tensor& montgomery_residues,
                                  const at::Tensor& rns_params);

/// Adds two residue Tensors modulo $2q_j$.
///
/// Computes $a + b$ reduced to the lazy range for lazy inputs. The batch
/// shapes of `lhs` and `rhs` broadcast.
FHELIUM_API at::Tensor add_lazy(const at::Tensor& lhs,
                                const at::Tensor& rhs,
                                const at::Tensor& rns_params);

/// Out form of `add_lazy`; writes the sum into `out`, which has the result
/// shape.
FHELIUM_API void add_lazy_out(const at::Tensor& lhs,
                              const at::Tensor& rhs,
                              const at::Tensor& rns_params,
                              at::Tensor& out);

/// Adds two residue Tensors modulo $2q_j$, taking the moduli from a vector.
///
/// Equivalent to `add_lazy` with `twice_modulus[j]` $= 2q_j$ supplied as a
/// one-dimensional Tensor with one entry per limb in place of `rns_params`.
FHELIUM_API at::Tensor add_lazy_with_twice_modulus(
    const at::Tensor& lhs,
    const at::Tensor& rhs,
    const at::Tensor& twice_modulus);

/// Out form of `add_lazy_with_twice_modulus`; `out` has the result shape and
/// is `lhs` itself or disjoint from it.
FHELIUM_API void add_lazy_with_twice_modulus_out(
    const at::Tensor& lhs,
    const at::Tensor& rhs,
    const at::Tensor& twice_modulus,
    at::Tensor& out);

/// Subtracts two residue Tensors modulo $2q_j$.
///
/// Computes $a - b$ reduced to the lazy range for lazy inputs. The batch
/// shapes of `lhs` and `rhs` broadcast.
FHELIUM_API at::Tensor sub_lazy(const at::Tensor& lhs,
                                const at::Tensor& rhs,
                                const at::Tensor& rns_params);

/// Out form of `sub_lazy`; `out` has the result shape and is `lhs` itself or
/// disjoint from it.
FHELIUM_API void sub_lazy_out(const at::Tensor& lhs,
                              const at::Tensor& rhs,
                              const at::Tensor& rns_params,
                              at::Tensor& out);

/// Adds two standard residue Tensors and returns reduced residues.
///
/// Computes $(a + b) \bmod q_j$ in $[0, q_j)$ for inputs in $[0, q_j)$. The
/// batch shapes of `lhs` and `rhs` broadcast.
FHELIUM_API at::Tensor add_standard(const at::Tensor& lhs,
                                    const at::Tensor& rhs,
                                    const at::Tensor& rns_params);

/// In-place form of `add_standard`; the sum replaces `lhs`.
FHELIUM_API void add_standard_(at::Tensor& lhs,
                               const at::Tensor& rhs,
                               const at::Tensor& rns_params);

/// Out form of `add_standard`; `out` has the result shape and is `lhs`
/// itself or disjoint from it.
FHELIUM_API void add_standard_out(const at::Tensor& lhs,
                                  const at::Tensor& rhs,
                                  const at::Tensor& rns_params,
                                  at::Tensor& out);

/// Sums standard residues over one batch axis.
///
/// `dim` selects a batch axis of `source`, and the result keeps the remaining
/// axes. Each addition is reduced to $[0, q_j)$, so the result equals $\sum x
/// \bmod q_j$ for any association order.
FHELIUM_API at::Tensor sum_standard_batch(const at::Tensor& source,
                                          int64_t dim,
                                          const at::Tensor& rns_params);

/// Out form of `sum_standard_batch`; `out` has the shape of `source` without
/// axis `dim` and is disjoint from `source`.
FHELIUM_API void sum_standard_batch_out(const at::Tensor& source,
                                        int64_t dim,
                                        const at::Tensor& rns_params,
                                        at::Tensor& out);

/// Subtracts two standard residue Tensors and returns reduced residues.
///
/// Computes $(a - b) \bmod q_j$ in $[0, q_j)$ for inputs in $[0, q_j)$. The
/// batch shapes of `lhs` and `rhs` broadcast.
FHELIUM_API at::Tensor sub_standard(const at::Tensor& lhs,
                                    const at::Tensor& rhs,
                                    const at::Tensor& rns_params);

/// In-place form of `sub_standard`; the difference replaces `lhs`.
FHELIUM_API void sub_standard_(at::Tensor& lhs,
                               const at::Tensor& rhs,
                               const at::Tensor& rns_params);

/// Out form of `sub_standard`; `out` has the result shape and is `lhs`
/// itself or disjoint from it.
FHELIUM_API void sub_standard_out(const at::Tensor& lhs,
                                  const at::Tensor& rhs,
                                  const at::Tensor& rns_params,
                                  at::Tensor& out);

/// Negates standard residues: returns $(-x) \bmod q_j$ in $[0, q_j)$ for
/// inputs in $[0, q_j)$.
FHELIUM_API at::Tensor negate_standard(const at::Tensor& source,
                                       const at::Tensor& rns_params);

/// In-place form of `negate_standard`.
FHELIUM_API void negate_standard_(at::Tensor& source,
                                  const at::Tensor& rns_params);

/// Out form of `negate_standard`; `out` has the shape of `source` and is
/// `source` itself or disjoint from it.
FHELIUM_API void negate_standard_out(const at::Tensor& source,
                                     const at::Tensor& rns_params,
                                     at::Tensor& out);

/// Multiplies every limb row by one Montgomery scalar and returns reduced
/// residues.
///
/// Computes $x \cdot s_j R^{-1} \bmod q_j$ in $[0, q_j)$ for the per-limb
/// vector `row_scalars`. With a Montgomery scalar $s_j = cR \bmod q_j$, a
/// standard input stays standard and is multiplied by $c$.
FHELIUM_API at::Tensor montgomery_mul_row_scalars_standard(
    const at::Tensor& residues,
    const at::Tensor& row_scalars,
    const at::Tensor& rns_params);

/// Out form of `montgomery_mul_row_scalars_standard`: writes the product to
/// `out`, a Tensor with the shape, dtype and device of `residues` that is
/// `residues` itself or disjoint from it.
FHELIUM_API void montgomery_mul_row_scalars_standard_out(
    const at::Tensor& residues,
    const at::Tensor& row_scalars,
    const at::Tensor& rns_params,
    at::Tensor& out);

/// Numerator of a joint ModDown and rescale whose dropped Q rows are a prefix.
///
/// For each Q row $j$ computes $v_j = [s_j \cdot b_j]_{q_j} + a_j \bmod q_j$
/// in $[0, q_j)$, where $b$ is `base`, $a$ the first $Q$ rows of `products`
/// and $s_j$ the Montgomery scalar `p_times_base[j]` (so $v = P b + a$ for
/// $s_j = P R \bmod q_j$). Rows $j < d$ ($d$ = `drop_count`) are written to
/// rows $j$ of `dropped`, rows $j \ge d$ to rows $j$ of `numerator`, and the
/// P rows of `products` are copied to rows $d, d+1, \ldots$ of `dropped`.
/// Rows $j < d$ of `numerator` are not written.
FHELIUM_API void moddown_rescale_numerator_out(const at::Tensor& base,
                                               const at::Tensor& products,
                                               const at::Tensor& p_times_base,
                                               const at::Tensor& q_parameters,
                                               int64_t drop_count,
                                               at::Tensor& numerator,
                                               at::Tensor& dropped);

/// Reduces lazy residues to the reduced range in place.
///
/// Maps each residue in $[0, 2q_j)$ to $[0, q_j)$ by one conditional
/// subtraction of $q_j$.
FHELIUM_API void reduce_to_standard_(at::Tensor& lazy_residues,
                                     const at::Tensor& rns_params);

/// Maps reduced residues to centered representatives in place.
///
/// A residue $x \in [0, q_j)$ becomes $x$ when $x \le \lfloor q_j/2 \rfloor$
/// and $x - q_j$ otherwise. The result is signed and lies in $[-\lfloor q_j/2
/// \rfloor, \lfloor q_j/2 \rfloor]$.
FHELIUM_API void center_residues_(at::Tensor& standard_residues,
                                  const at::Tensor& rns_params);

/// Adds $q_j$ to centered residues in place.
///
/// The result of $x + q_j$ is a nonnegative standard residue in the lazy range
/// for centered input $x$.
FHELIUM_API void shift_residues_positive_(at::Tensor& centered_residues,
                                          const at::Tensor& rns_params);

/// Lifts signed integer coefficients to standard residues for every limb.
///
/// `coefficients` (int32, int64, or integer-valued float64) has shape
/// `[*batch, coefficient]`, and `twice_modulus` holds $2q_j$ for each output
/// limb. The result has the dtype of `twice_modulus`, shape
/// `[*batch, limb, coefficient]` and entry $c + q_j$ for $-q_j \le c < q_j$,
/// otherwise $c \bmod q_j$; both are standard residues in the lazy range
/// $[0, 2q_j)$. The caller orders `twice_modulus` to match the output limbs.
/// A float64 coefficient $c = \pm\mu 2^e$ with $|c| < 2^{63}$ yields the
/// residue of the equal int64 value; a larger one yields
/// $\pm\mu\,(2^e \bmod q_j) \bmod q_j$ in $[0, q_j)$, computed from its bit
/// pattern with integer arithmetic. The residues determine the coefficient
/// when $|c| < \prod_j q_j / 2$; the selection is made per element on the
/// device without reading coefficients back to the host.
FHELIUM_API at::Tensor lift_integer_coefficients(
    const at::Tensor& coefficients, const at::Tensor& twice_modulus);

/// Output form of `crt_basis_extend`; the result is written to `output`.
/// Output rows `[skip_row_start, skip_row_start + skip_row_count)` may be left
/// unwritten.
FHELIUM_API void crt_basis_extend_out(
    const at::Tensor& source_residues,
    const at::Tensor& source_parameters,
    const at::Tensor& target_parameters,
    const at::Tensor& matrix,
    const at::Tensor& target_reciprocals,
    const std::optional<at::Tensor>& source_normalizers,
    const std::optional<at::Tensor>& source_reciprocals,
    const std::optional<at::Tensor>& target_offsets,
    at::Tensor& output,
    int64_t skip_row_start = 0,
    int64_t skip_row_count = 0);

/// Extends standard residues to a target basis by a supplied CRT lift matrix.
///
/// `source_residues` has shape `[*batch, source_limb, coefficient]` with
/// standard residues $a_i$ in $[0, 2q_i)$ for the source primes described by
/// `source_parameters`. Let $D = \prod_i q_i$, $D_i = D/q_i$, and $u_i =
/// D_i^{-1} \bmod q_i$. Without normalizers, `matrix[i][t]` $= D_i u_i R \bmod
/// p_t$ and the result is $\sum_i a_i D_i u_i R \bmod p_t$. With
/// `source_normalizers` $u_i$, `source_reciprocals` and `target_offsets`, each
/// source row becomes the centered residue $c_i = [a_i u_i]_{q_i}$ in
/// $[-(q_i-1)/2, (q_i-1)/2]$, `matrix[i][t]` $= D_i R \bmod p_t$,
/// `target_offsets[t]` $= -\sum_i \frac{q_i-1}{2} D_i R \bmod p_t$, and the
/// result is $\sum_i c_i D_i R \bmod p_t$. The output has shape `[*batch,
/// target_limb, coefficient]` with reduced Montgomery residues for the target
/// primes described by `target_parameters`. Neither lift selects the least
/// nonnegative representative modulo $D$.
///
/// `target_reciprocals` and `source_reciprocals` are int64 vectors of $\lfloor
/// 2^{64}/q \rfloor$ for their primes. CUDA int32 inputs whose source rows and
/// matrix fit one 48 KiB coefficient tile use a fused kernel, which requires
/// primes below $2^{30}$; other inputs, on any device, accumulate the matrix
/// terms with Montgomery products and give the same residues.
FHELIUM_API at::Tensor crt_basis_extend(
    const at::Tensor& source_residues,
    const at::Tensor& source_parameters,
    const at::Tensor& target_parameters,
    const at::Tensor& matrix,
    const at::Tensor& target_reciprocals,
    const std::optional<at::Tensor>& source_normalizers = std::nullopt,
    const std::optional<at::Tensor>& source_reciprocals = std::nullopt,
    const std::optional<at::Tensor>& target_offsets = std::nullopt);

/// Extends source residues to a target basis through mixed-radix digits in one
/// fused pass.
///
/// Computes the result of `mixed_radix_decompose` followed by
/// `mixed_radix_basis_extend_to_montgomery` without writing the digits to
/// global memory. `decomposition_tables` holds, in order, the normalizers, the
/// propagation coefficients, and the source rows' `modulus_lo`, `modulus_hi`,
/// `neg_inv_modulus_lo`, and `neg_inv_modulus_hi`. `extension` holds the
/// basis-extension coefficients and `parameters` the target `rns_params`. The
/// output has shape `[*batch, target_limb, coefficient]`.
FHELIUM_API at::Tensor mixed_radix_modup_tiled(
    const at::Tensor& source_residues,
    at::TensorList decomposition_tables,
    const at::Tensor& extension,
    const at::Tensor& parameters);

/// Output form of `mixed_radix_modup_tiled`; the result is written to `out`.
FHELIUM_API void mixed_radix_modup_tiled_out(
    const at::Tensor& source_residues,
    at::TensorList decomposition_tables,
    const at::Tensor& extension,
    const at::Tensor& parameters,
    at::Tensor& out);

/// Decomposes residues into mixed-radix digits by Garner's algorithm.
///
/// For source primes $q_0, \ldots, q_{L-1}$ and $x$ the CRT value of the
/// residues of one coefficient, the result holds digits $d_0, \ldots, d_{L-1}$
/// with $x = d_0 + d_1 q_0 + d_2 q_0 q_1 + \cdots$, $d_0 = x \bmod q_0$, and
/// $d_r$ stored in limb row $r$. `mixed_radix_normalizers[r]` is $(q_0 \cdots
/// q_r)^{-1} R \bmod q_{r+1}$, and `mixed_radix_propagation_coefficients[r][c]`
/// is $(q_0 \cdots q_r) R \bmod q_c$ for $c \ge r+2$ and zero otherwise. The
/// four `modulus_*` vectors are the corresponding `rns_params` rows of the
/// source primes. The output has the shape of `source_residues`.
FHELIUM_API at::Tensor mixed_radix_decompose(
    const at::Tensor& source_residues,
    const at::Tensor& mixed_radix_normalizers,
    const at::Tensor& mixed_radix_propagation_coefficients,
    const at::Tensor& modulus_lo,
    const at::Tensor& modulus_hi,
    const at::Tensor& neg_inv_modulus_lo,
    const at::Tensor& neg_inv_modulus_hi);

/// Evaluates mixed-radix digits modulo target primes in Montgomery form.
///
/// `mixed_radix_components` holds digits $d_r$ in limb rows, as returned by
/// `mixed_radix_decompose`. `basis_extension_coefficients[r-1][t]` is $(q_0
/// \cdots q_{r-1}) R^2 \bmod p_t$ for digit $r \ge 1$. For each of the
/// `destination_row_count` target primes $p_t$ described by `rns_params`, the
/// function computes $\left(d_0 + \sum_{r \ge 1} d_r \prod_{s<r} q_s\right) R
/// \bmod p_t$ . The output has shape `[*batch, destination_row_count,
/// coefficient]`.
FHELIUM_API at::Tensor mixed_radix_basis_extend_to_montgomery(
    const at::Tensor& mixed_radix_components,
    const at::Tensor& basis_extension_coefficients,
    const at::Tensor& rns_params,
    int64_t destination_row_count);

/// Output form of `mixed_radix_decompose`; the digits are written to `out`.
FHELIUM_API void mixed_radix_decompose_out(
    const at::Tensor& source_residues,
    const at::Tensor& mixed_radix_normalizers,
    const at::Tensor& mixed_radix_propagation_coefficients,
    const at::Tensor& modulus_lo,
    const at::Tensor& modulus_hi,
    const at::Tensor& neg_inv_modulus_lo,
    const at::Tensor& neg_inv_modulus_hi,
    at::Tensor& out);

/// Output form of `mixed_radix_basis_extend_to_montgomery`; the result is
/// written to `out`.
FHELIUM_API void mixed_radix_basis_extend_to_montgomery_out(
    const at::Tensor& mixed_radix_components,
    const at::Tensor& basis_extension_coefficients,
    const at::Tensor& rns_params,
    int64_t destination_row_count,
    at::Tensor& out);

}  // namespace fhelium::rns

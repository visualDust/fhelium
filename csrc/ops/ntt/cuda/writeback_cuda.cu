#include <c10/cuda/CUDAGuard.h>
#include "../../common/cuda/device_guard.h"

#include "../../common/rns_batch.h"
#include "../writeback.h"
#include "compact_ntt_phases.cuh"

namespace fhelium::ntt::gpu {
namespace compact = fhelium::ntt::compact;
namespace {

template <typename T>
struct StoreIndexedAddScaled {
  T* data;
  int64_t batch_stride, row_stride;
  const T* source;
  int64_t source_batch_stride, source_row_stride, source_coefficient_stride;
  int64_t read_bytes;
  const int64_t* keep_positions;
  const int64_t* target_positions;
  int kept;
  const T* restore;
  const T* multiplier;
  int64_t multiplier_stride;

  struct Bound {
    T* out;
    const T* source;
    int64_t stride;
    T restore, multiplier;
    bool restoring;
    __device__ __forceinline__ T add(T v,
                                     T a,
                                     const compact::Modulus<T>& m) const {
      if (restoring) a = reduce_lazy_residue(m.mul(a, restore), m.twice);
      return add_lazy_residues(v, m.mul(a, multiplier), m.twice);
    }
    __device__ __forceinline__ void store(int c,
                                          T v,
                                          const compact::Modulus<T>& m) const {
      out[c] = source ? add(v, source[c * stride], m) : v;
    }
    template <int E>
    __device__ __forceinline__ void store_run(
        int c, T (&x)[E], const compact::Modulus<T>& m) const {
      if (source) {
        T a[E];
        if (stride == 1 && reinterpret_cast<uintptr_t>(source) % 16 == 0)
          compact::load_run<T, E>(a, source + c);
        else {
#pragma unroll
          for (int e = 0; e < E; ++e) a[e] = source[(c + e) * stride];
        }
#pragma unroll
        for (int e = 0; e < E; ++e) x[e] = add(x[e], a[e], m);
      }
      compact::store_run<T, E>(out + c, x);
    }
  };
  __device__ __forceinline__ Bound bind(int batch,
                                        int row,
                                        const T*,
                                        int64_t) const {
    int index = kept ? row : -1;
    if (target_positions) {
      index = -1;
      for (int k = 0; k < kept; ++k)
        if (target_positions[k] == row) {
          index = k;
          break;
        }
    }
    const int selected = index < 0 ? -1 : keep_positions[index];
    return {data + batch * batch_stride + row * row_stride,
            selected < 0 ? nullptr
                         : source + batch * source_batch_stride +
                               selected * source_row_stride,
            source_coefficient_stride,
            restore && selected >= 0 ? restore[selected] : T(0),
            multiplier[row * multiplier_stride],
            restore != nullptr};
  }
};

template <typename T>
compact::OutputWork output_work(const StoreIndexedAddScaled<T>& output,
                                const T*) {
  return {fhelium::work::NttOutput::indexed_add_scaled,
          output.restore ? 2 : 1,
          output.data,
          {output.source, output.read_bytes}};
}

template <typename F>
void dispatch(const at::Tensor& source, F&& f) {
  const c10::cuda::OptionalCUDAGuard guard(
      fhelium::gpu::cuda_device(source.device()));
  const auto stream = c10::cuda::getCurrentCUDAStream(source.device().index());
  if (source.scalar_type() == at::kInt)
    f(int32_t{}, stream.stream());
  else
    f(int64_t{}, stream.stream());
}
}  // namespace

void forward_compact_writeback(at::Tensor& correction,
                               const NttTables& forward,
                               const at::Tensor& parameters,
                               const IndexedAddScaled& addend) {
  fhelium::detail::for_each_rns_batch_block(
      [&](auto& input, auto& output) {
        const at::Tensor src = view_rns_batch_3d(input, "source");
        const at::Tensor dst = view_rns_batch_3d(output, "correction");
        dispatch(src, [&](auto zero, cudaStream_t stream) {
          using T = decltype(zero);
          const auto d = compact::operand<T>(dst);
          const StoreIndexedAddScaled<T> store{
              d.data,
              d.layout.batch_stride,
              d.layout.row_stride,
              src.const_data_ptr<T>(),
              src.stride(0),
              src.stride(1),
              src.stride(2),
              src.size(0) * addend.source_rows.numel() * src.size(2) *
                  int64_t(sizeof(T)),
              addend.source_rows.const_data_ptr<int64_t>(),
              addend.target_rows.defined()
                  ? addend.target_rows.const_data_ptr<int64_t>()
                  : nullptr,
              static_cast<int>(addend.source_rows.numel()),
              addend.source_multiplier.defined()
                  ? addend.source_multiplier.const_data_ptr<T>()
                  : nullptr,
              addend.multiplier.const_data_ptr<T>(),
              addend.multiplier.stride(0)};
          compact::forward<T, compact::Load::ToMontgomery>(
              d, d, store, forward.schedule[0], parameters, stream);
        });
      },
      addend.source,
      correction);
}
}  // namespace fhelium::ntt::gpu

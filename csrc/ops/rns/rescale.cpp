#include "rescale.h"
#include "../common/backend_dispatch.h"

#undef FHELIUM_DISPATCH_NAMESPACE
#define FHELIUM_DISPATCH_NAMESPACE "fhelium::rns::"

namespace fhelium::rns {
void rescale_gather(const at::Tensor& source,
                    const RescaleTables& tables,
                    at::Tensor& dropped) {
  FHELIUM_DISPATCH_CPU_GPU(rescale_gather, source, tables, dropped);
}
void rescale_finish(const at::Tensor& source,
                    const RescaleTables& tables,
                    bool coefficient,
                    at::Tensor& out) {
  FHELIUM_DISPATCH_CPU_GPU(rescale_finish, source, tables, coefficient, out);
}
}  // namespace fhelium::rns

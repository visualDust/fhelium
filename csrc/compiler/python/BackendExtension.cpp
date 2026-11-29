// Python extension for the FHElium Backend half of the compiler: RNS/NTT
// dialect registration, CKKS-to-RNS passes and link plans.

#include "fhelium-compiler-c/Analysis.h"
#include "fhelium-compiler-c/Dialect/NTT.h"
#include "fhelium-compiler-c/Dialect/RNS.h"
#include "fhelium-compiler-c/Passes.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <vector>

namespace nb = nanobind;

NB_MODULE(_fhelium_backend, m) {
  m.def(
      "register_dialects",
      [](MlirContext context) {
        for (MlirDialectHandle handle :
             {mlirGetDialectHandle__fhelium_rns__(),
              mlirGetDialectHandle__fhelium_ntt__()}) {
          mlirDialectHandleRegisterDialect(handle, context);
          mlirDialectHandleLoadDialect(handle, context);
        }
      },
      nb::arg("context"));
  m.def("register_passes", &fheliumRegisterBackendPasses);
  m.def(
      "link_plan",
      [](MlirOperation function) {
        FheliumLinkPlan plan = fheliumLinkPlanCreate(function);
        const int64_t* data;
        intptr_t size = fheliumLinkPlanCalls(plan, &data);
        nb::bytes calls(reinterpret_cast<const char*>(data),
                        size * sizeof(int64_t));
        size = fheliumLinkPlanOutputs(plan, &data);
        std::vector<int64_t> outputs(data, data + size);
        std::vector<MlirOperation> keys, roots;
        for (intptr_t i = 0, n = fheliumLinkPlanKeyCount(plan); i < n; ++i)
          keys.push_back(fheliumLinkPlanKey(plan, i));
        for (intptr_t i = 0, n = fheliumLinkPlanRootCount(plan); i < n; ++i)
          roots.push_back(fheliumLinkPlanRoot(plan, i));
        int64_t arguments = fheliumLinkPlanArguments(plan);
        fheliumLinkPlanDestroy(plan);
        return nb::make_tuple(calls, keys, roots, arguments, outputs);
      },
      nb::arg("function"),
      "(calls, keys, roots, argument_count, outputs): `calls` is int64 "
      "bytes holding per operation `key, operand count, operand ids, result "
      "count, result ids`; `keys` holds one representative operation per "
      "key and `roots` the material and table operations, whose results "
      "take the value ids after the arguments.");
}

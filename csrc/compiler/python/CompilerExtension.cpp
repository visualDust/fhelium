// Python extension for the FHElium compiler: dialect and pass registration
// and the key-use analysis.
// Type constructors live in _fhelium_ckks_types.

#include "fhelium-compiler-c/Analysis.h"
#include "fhelium-compiler-c/Dialect/CKKS.h"
#include "fhelium-compiler-c/Dialect/Dist.h"
#include "fhelium-compiler-c/Dialect/Logical.h"
#include "fhelium-compiler-c/Dialect/Memory.h"
#include "fhelium-compiler-c/Passes.h"
#include "mlir-c/Dialect/Func.h"
#include "mlir-c/Transforms.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <vector>

namespace nb = nanobind;

NB_MODULE(_fhelium_compiler, m) {
  m.def(
      "register_dialects",
      [](MlirContext context) {
        for (MlirDialectHandle handle :
             {mlirGetDialectHandle__func__(),
              mlirGetDialectHandle__fhelium_ckks__(),
              mlirGetDialectHandle__fhelium_logical__(),
              mlirGetDialectHandle__fhelium_dist__(),
              mlirGetDialectHandle__fhelium_memory__()}) {
          mlirDialectHandleRegisterDialect(handle, context);
          mlirDialectHandleLoadDialect(handle, context);
        }
      },
      nb::arg("context"));
  m.def("register_passes", [] {
    mlirRegisterTransformsPasses();
    fheliumRegisterCompilerPasses();
  });
  m.def(
      "key_uses",
      [](MlirOperation op) {
        std::vector<std::pair<std::string, int64_t>> found;
        fheliumKeyUses(
            op,
            [](MlirStringRef symbol, int64_t depth, void* data) {
              static_cast<std::vector<std::pair<std::string, int64_t>>*>(data)
                  ->emplace_back(std::string(symbol.data, symbol.length),
                                 depth);
            },
            &found);
        return found;
      },
      nb::arg("operation"),
      "(symbol, depth) pairs of the key materials nested in `operation` and "
      "the depths of the key switches that use them, sorted.");
}

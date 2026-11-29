// Python extension for the FHElium compiler: dialect and pass registration
// and the key-requirement analysis.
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
      "required_keys",
      [](MlirOperation op) {
        std::vector<std::string> found;
        fheliumRequiredKeys(
            op,
            [](MlirStringRef text, void* data) {
              static_cast<std::vector<std::string>*>(data)->emplace_back(
                  text.data, text.length);
            },
            &found);
        return found;
      },
      nb::arg("operation"),
      "Key requirements of the operations nested in `operation`: "
      "\"relinearization\", \"conjugation\", \"rotation:<step>\" and "
      "\"role:<role>\".");
}

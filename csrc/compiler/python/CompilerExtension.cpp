// Python extension for the FHElium compiler: dialect and pass registration
// and the key-use analysis.
// Type constructors live in _fhelium_ckks_types.

#include "fhelium-compiler-c/Analysis.h"
#include "fhelium-compiler-c/Dialect/CKKS.h"
#include "fhelium-compiler-c/Dialect/Dist.h"
#include "fhelium-compiler-c/Dialect/Logical.h"
#include "fhelium-compiler-c/Dialect/Memory.h"
#include "fhelium-compiler-c/Passes.h"
#include "mlir-c/Diagnostics.h"
#include "mlir-c/Dialect/Func.h"
#include "mlir-c/Pass.h"
#include "mlir-c/Transforms.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nb = nanobind;

namespace {

void append(MlirStringRef text, void* data) {
  static_cast<std::string*>(data)->append(text.data, text.length);
}

// Formats an error diagnostic and its notes as upstream MLIRError does.
MlirLogicalResult collect(MlirDiagnostic diagnostic, void* data) {
  if (mlirDiagnosticGetSeverity(diagnostic) != MlirDiagnosticError)
    return mlirLogicalResultFailure();
  auto& text = *static_cast<std::string*>(data);
  auto add = [&](const char* label, MlirDiagnostic item) {
    text += label;
    mlirLocationPrint(mlirDiagnosticGetLocation(item), append, &text);
    text += ": ";
    mlirDiagnosticPrint(item, append, &text);
  };
  add("\nerror: ", diagnostic);
  for (intptr_t i = 0, n = mlirDiagnosticGetNumNotes(diagnostic); i < n; ++i)
    add("\n note: ", mlirDiagnosticGetNote(diagnostic, i));
  return mlirLogicalResultSuccess();
}

}  // namespace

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
  m.def(
      "run_pass_manager",
      [](MlirPassManager manager, MlirOperation op) {
        std::string errors;
        MlirLogicalResult status;
        {
          nb::gil_scoped_release release;
          MlirContext context = mlirOperationGetContext(op);
          MlirDiagnosticHandlerID handler = mlirContextAttachDiagnosticHandler(
              context, collect, &errors, nullptr);
          status = mlirPassManagerRunOnOp(manager, op);
          mlirContextDetachDiagnosticHandler(context, handler);
        }
        if (mlirLogicalResultIsFailure(status))
          throw std::runtime_error("Failure while executing pass pipeline" +
                                   (errors.empty() ? "" : ":" + errors));
      },
      nb::arg("manager"),
      nb::arg("operation"),
      "Run `manager` on `operation` without holding the GIL, raising "
      "RuntimeError with the error diagnostics on failure. Passes that call "
      "Python must acquire the GIL themselves.");
  m.def("register_passes", [] {
    mlirRegisterTransformsPasses();
    fheliumRegisterCompilerPasses();
  });
  m.def(
      "key_uses",
      [](MlirOperation op) {
        using Uses = std::vector<std::pair<std::string, std::vector<int64_t>>>;
        Uses found;
        fheliumKeyUses(
            op,
            [](MlirStringRef symbol,
               const int64_t* primeIds,
               intptr_t count,
               void* data) {
              static_cast<Uses*>(data)->emplace_back(
                  std::string(symbol.data, symbol.length),
                  std::vector<int64_t>(primeIds, primeIds + count));
            },
            &found);
        return found;
      },
      nb::arg("operation"),
      "(symbol, prime ids) pairs of the key materials nested in `operation` "
      "and the source bases of the key switches that use them, sorted.");
  m.def(
      "operations",
      [](MlirOperation op, const std::string& name) {
        struct Found {
          const std::string& name;
          std::vector<MlirOperation> operations;
        } found{name, {}};
        mlirOperationWalk(
            op,
            [](MlirOperation nested, void* data) {
              auto& found = *static_cast<Found*>(data);
              MlirStringRef text =
                  mlirIdentifierStr(mlirOperationGetName(nested));
              if (std::string_view(text.data, text.length) == found.name)
                found.operations.push_back(nested);
              return MlirWalkResultAdvance;
            },
            &found,
            MlirWalkPostOrder);
        return found.operations;
      },
      nb::arg("operation"),
      nb::arg("name"),
      "The operations named `name` nested in `operation`, including itself, "
      "in post-order as `Operation.walk` visits them.");
}

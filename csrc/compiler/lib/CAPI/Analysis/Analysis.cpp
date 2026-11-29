#include "fhelium-compiler-c/Analysis.h"

#include "fhelium-compiler/Analysis/KeyRequirements.h"
#include "fhelium-compiler/Analysis/LinkPlan.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Support.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

using namespace mlir;

void fheliumRequiredKeys(MlirOperation op,
                         MlirStringCallback callback,
                         void* userData) {
  fhelium::KeyRequirements found = fhelium::requiredKeys(unwrap(op));
  auto emit = [&](const std::string& text) {
    callback(mlirStringRefCreate(text.data(), text.size()), userData);
  };
  if (found.relinearization) emit("relinearization");
  if (found.conjugation) emit("conjugation");
  for (int64_t step : found.rotationSteps)
    emit("rotation:" + std::to_string(step));
  for (const std::string& role : found.otherRoles) emit("role:" + role);
}

static fhelium::LinkPlan& plan(FheliumLinkPlan value) {
  return *static_cast<fhelium::LinkPlan*>(value.ptr);
}

FheliumLinkPlan fheliumLinkPlanCreate(MlirOperation function) {
  return {new fhelium::LinkPlan(
      fhelium::buildLinkPlan(cast<func::FuncOp>(unwrap(function))))};
}

void fheliumLinkPlanDestroy(FheliumLinkPlan value) { delete &plan(value); }

intptr_t fheliumLinkPlanCalls(FheliumLinkPlan value, const int64_t** data) {
  *data = plan(value).calls.data();
  return plan(value).calls.size();
}

intptr_t fheliumLinkPlanOutputs(FheliumLinkPlan value, const int64_t** data) {
  *data = plan(value).outputs.data();
  return plan(value).outputs.size();
}

int64_t fheliumLinkPlanArguments(FheliumLinkPlan value) {
  return plan(value).arguments;
}

intptr_t fheliumLinkPlanKeyCount(FheliumLinkPlan value) {
  return plan(value).keys.size();
}

MlirOperation fheliumLinkPlanKey(FheliumLinkPlan value, intptr_t index) {
  return wrap(plan(value).keys[index]);
}

intptr_t fheliumLinkPlanRootCount(FheliumLinkPlan value) {
  return plan(value).roots.size();
}

MlirOperation fheliumLinkPlanRoot(FheliumLinkPlan value, intptr_t index) {
  return wrap(plan(value).roots[index]);
}

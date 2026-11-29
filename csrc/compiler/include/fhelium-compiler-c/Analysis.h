// C API of the FHElium program analyses: evaluation-key requirements and link
// plans.
#ifndef FHELIUM_COMPILER_C_ANALYSIS_H
#define FHELIUM_COMPILER_C_ANALYSIS_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

// Key requirements of the operations nested in `op`, one `callback` per
// requirement: "relinearization", "conjugation", "rotation:<step>" for each
// normalized rotation step in ascending order, and "role:<role>" for each
// other key role.
MLIR_CAPI_EXPORTED void fheliumRequiredKeys(MlirOperation op,
                                            MlirStringCallback callback,
                                            void* userData);

typedef struct {
  void* ptr;
} FheliumLinkPlan;

// Group the operations of a `func.func` by lowering key (see
// `fhelium::LinkPlan`).
MLIR_CAPI_EXPORTED FheliumLinkPlan
fheliumLinkPlanCreate(MlirOperation function);
MLIR_CAPI_EXPORTED void fheliumLinkPlanDestroy(FheliumLinkPlan plan);
MLIR_CAPI_EXPORTED intptr_t fheliumLinkPlanCalls(FheliumLinkPlan plan,
                                                 const int64_t** data);
MLIR_CAPI_EXPORTED intptr_t fheliumLinkPlanOutputs(FheliumLinkPlan plan,
                                                   const int64_t** data);
MLIR_CAPI_EXPORTED int64_t fheliumLinkPlanArguments(FheliumLinkPlan plan);
MLIR_CAPI_EXPORTED intptr_t fheliumLinkPlanKeyCount(FheliumLinkPlan plan);
MLIR_CAPI_EXPORTED MlirOperation fheliumLinkPlanKey(FheliumLinkPlan plan,
                                                    intptr_t index);
MLIR_CAPI_EXPORTED intptr_t fheliumLinkPlanRootCount(FheliumLinkPlan plan);
MLIR_CAPI_EXPORTED MlirOperation fheliumLinkPlanRoot(FheliumLinkPlan plan,
                                                     intptr_t index);

#ifdef __cplusplus
}
#endif

#endif  // FHELIUM_COMPILER_C_ANALYSIS_H

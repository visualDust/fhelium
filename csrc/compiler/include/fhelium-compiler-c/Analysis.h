// C API of the FHElium program analyses: key-material uses and link plans.
#ifndef FHELIUM_COMPILER_C_ANALYSIS_H
#define FHELIUM_COMPILER_C_ANALYSIS_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

// Source bases on which the operations nested in `op` use its key
// materials, one `callback` per (material symbol, prime ids) pair in
// ascending order (see `fhelium::keyUses`).
MLIR_CAPI_EXPORTED void fheliumKeyUses(MlirOperation op,
                                       void (*callback)(MlirStringRef symbol,
                                                        const int64_t* primeIds,
                                                        intptr_t count,
                                                        void* userData),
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

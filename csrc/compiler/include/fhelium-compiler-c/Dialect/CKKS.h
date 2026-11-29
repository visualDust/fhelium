// C API of the FHElium CKKS dialect: registration, modulus-chain and value
// type constructors, and value-state queries.
#ifndef FHELIUM_COMPILER_C_DIALECT_CKKS_H
#define FHELIUM_COMPILER_C_DIALECT_CKKS_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(FHEliumCKKS, fhelium_ckks);

// `depths` counts depths; `basisOffsets` has `depths + 1` entries and
// `scales`/`rescaleDivisors` have `depths` entries.
MLIR_CAPI_EXPORTED MlirAttribute fheliumChainGet(MlirContext context,
                                                 intptr_t qCount,
                                                 const int64_t* qModuli,
                                                 intptr_t pCount,
                                                 const int64_t* pModuli,
                                                 intptr_t depths,
                                                 const int64_t* basisOffsets,
                                                 intptr_t idCount,
                                                 const int64_t* basisIds,
                                                 const double* scales,
                                                 const double* rescaleDivisors,
                                                 int64_t ringDimension,
                                                 int64_t galoisGenerator);

MLIR_CAPI_EXPORTED MlirType fheliumCiphertextTypeGet(MlirAttribute chain,
                                                     int64_t depth,
                                                     double scale,
                                                     int32_t domain,
                                                     int32_t residues,
                                                     int64_t components,
                                                     int32_t modulusBasis,
                                                     intptr_t batchRank,
                                                     const int64_t* batchShape);
MLIR_CAPI_EXPORTED MlirType fheliumPlaintextTypeGet(MlirAttribute chain,
                                                    int64_t depth,
                                                    double scale,
                                                    int32_t encoding,
                                                    int32_t domain,
                                                    int32_t residues,
                                                    int32_t modulusBasis,
                                                    intptr_t batchRank,
                                                    const int64_t* batchShape);
MLIR_CAPI_EXPORTED MlirType
fheliumCompressedPlaintextTypeGet(MlirAttribute chain,
                                  int64_t depth,
                                  double scale,
                                  int32_t domain,
                                  int32_t residues,
                                  int32_t layout,
                                  int64_t uniqueCount,
                                  int32_t modulusBasis,
                                  intptr_t batchRank,
                                  const int64_t* batchShape);
MLIR_CAPI_EXPORTED MlirType fheliumKeyTypeGet(MlirContext context,
                                              MlirStringRef role,
                                              intptr_t primeCount,
                                              const int64_t* primeIds,
                                              intptr_t offsetCount,
                                              const int64_t* digitOffsets,
                                              intptr_t digitIdCount,
                                              const int64_t* digitIds);

// Value state of a ciphertext (kind 1), plaintext (kind 2) or compressed
// plaintext (kind 3); kind 0 for other types. Fields that do not apply to a
// kind are zero. `batchShape` points into the uniqued type storage.
typedef struct {
  int32_t kind;
  int32_t domain;
  int32_t residues;
  int32_t encoding;
  int32_t modulusBasis;
  int32_t layout;
  int64_t depth;
  int64_t components;
  int64_t uniqueCount;
  double scale;
  intptr_t batchRank;
  const int64_t* batchShape;
} FheliumValueState;

MLIR_CAPI_EXPORTED FheliumValueState fheliumValueState(MlirType type);

#ifdef __cplusplus
}
#endif

#endif  // FHELIUM_COMPILER_C_DIALECT_CKKS_H

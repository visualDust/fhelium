// C API of the FHElium CKKS dialect: registration, prime-pool, chain and value
// type constructors, and value-state queries.
#ifndef FHELIUM_COMPILER_C_DIALECT_CKKS_H
#define FHELIUM_COMPILER_C_DIALECT_CKKS_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(FHEliumCKKS, fhelium_ckks);

// `#fhelium_ckks.primes`: prime id `i` names `moduli[i]`.
MLIR_CAPI_EXPORTED MlirAttribute fheliumPrimesGet(MlirContext context,
                                                  intptr_t count,
                                                  const int64_t* moduli,
                                                  int64_t ringDimension);

// `#fhelium_ckks.chain` of `size` bases: `basisOffsets` and
// `auxiliaryOffsets` have `size + 1` entries, `scales` and `rescaleDivisors`
// have `size`. `auxiliaryOffsets == NULL` omits the auxiliary primes.
MLIR_CAPI_EXPORTED MlirAttribute
fheliumChainGet(MlirContext context,
                intptr_t size,
                const int64_t* basisOffsets,
                intptr_t idCount,
                const int64_t* basisIds,
                const double* scales,
                const double* rescaleDivisors,
                const int64_t* auxiliaryOffsets,
                intptr_t auxiliaryCount,
                const int64_t* auxiliaryIds);

// Value types on the Q basis `primeIds`; an empty basis is unassigned.
MLIR_CAPI_EXPORTED MlirType fheliumCiphertextTypeGet(MlirContext context,
                                                     intptr_t primeCount,
                                                     const int64_t* primeIds,
                                                     double scale,
                                                     int32_t domain,
                                                     int32_t residues,
                                                     int64_t components,
                                                     int32_t modulusBasis,
                                                     intptr_t batchRank,
                                                     const int64_t* batchShape);
MLIR_CAPI_EXPORTED MlirType fheliumPlaintextTypeGet(MlirContext context,
                                                    intptr_t primeCount,
                                                    const int64_t* primeIds,
                                                    double scale,
                                                    int32_t encoding,
                                                    int32_t domain,
                                                    int32_t residues,
                                                    int32_t modulusBasis,
                                                    intptr_t batchRank,
                                                    const int64_t* batchShape);
MLIR_CAPI_EXPORTED MlirType
fheliumCompressedPlaintextTypeGet(MlirContext context,
                                  intptr_t primeCount,
                                  const int64_t* primeIds,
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
// kind are zero. `primeIds` and `batchShape` point into the uniqued type
// storage.
typedef struct {
  int32_t kind;
  int32_t domain;
  int32_t residues;
  int32_t encoding;
  int32_t modulusBasis;
  int32_t layout;
  intptr_t primeCount;
  const int64_t* primeIds;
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

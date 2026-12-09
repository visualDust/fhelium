// Rewriting helpers shared by the passes that create CKKS operations: result
// type reinference, function signature refresh, key materials and key-switch
// option queries.
#pragma once

#include "fhelium-compiler/Dialect/CKKS/IR/CKKSDialect.h"

#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace fhelium {
/// Infer `op`'s result types again from its operands; returns whether any
/// result type changed. An operation whose result type names its target
/// basis keeps that basis; a rescale whose result is unassigned moves to the
/// next chain basis.
bool reinferResultTypes(mlir::Operation* op);
/// Set the type of `function` from its entry block arguments and returned
/// values.
void updateSignature(mlir::func::FuncOp function);
}  // namespace fhelium

namespace fhelium::ckks {
/// The ciphertext type of `value`, or null.
CiphertextType ciphertextType(mlir::Value value);

/// The value type `source` with batch shape `batch`; `source` is a
/// ciphertext, plaintext or compressed plaintext type.
mlir::Type withBatch(mlir::Type source, llvm::ArrayRef<int64_t> batch);

/// The batch shape of a ciphertext, plaintext or compressed plaintext type.
llvm::ArrayRef<int64_t> batchOf(mlir::Type type);

/// The right-aligned broadcast of batch shapes `lhs` and `rhs`: a missing or
/// size-one axis takes the other shape's extent. Fails when two extents
/// differ and neither is one.
mlir::FailureOr<llvm::SmallVector<int64_t>> broadcastBatch(
    llvm::ArrayRef<int64_t> lhs, llvm::ArrayRef<int64_t> rhs);

/// Bytes of a value of `type` with `residueBytes`-byte residues: the
/// residues of a ciphertext, an RNS plaintext or a compressed plaintext over
/// its active rows and batch items, or the two polynomials per digit of a
/// key-switching key over its rows; zero for integer-coefficient plaintexts
/// and other types.
int64_t valueBytes(mlir::Type type,
                   int64_t residueBytes,
                   const Parameters& parameters);

/// Device-memory budget from fhelium.requirement: integer bytes or a
/// fraction of Target device capacity. Missing values use defaultFraction;
/// without capacity a fractional budget imposes no bound.
int64_t deviceMemoryLimit(mlir::Operation* op, double defaultFraction);

/// Whether key-switch operation `op` uses the default options: coefficient
/// output domain, nearest ModDown rounding and exact basis conversion.
bool defaultKeySwitch(mlir::Operation* op);

/// Key materials of a function, one `material` per symbol at the entry.
class Materials {
 public:
  explicit Materials(mlir::func::FuncOp function) : function(function) {}

  mlir::Value key(llvm::StringRef symbol, llvm::StringRef role);
  mlir::Value relinearization();
  mlir::Value rotation(int64_t step);

 private:
  mlir::func::FuncOp function;
  llvm::StringMap<mlir::Value> keys;
};
}  // namespace fhelium::ckks

#pragma once

// Work of regions of RNS and NTT operations executed by generated kernels.
//
// A region is a set of RNS and NTT operations in program order, the values it
// reads from outside and the results it returns. Its work is the work graph
// of the kernels that the code generator emits for it (fhelium/fusion_plan.h)
// with residues of the provider's width and its NTT algorithm: per kernel the
// launch configuration, executed Montgomery products and the bytes it reads
// and writes of the region's inputs, outputs, transform tables and the
// scratch of transform results that later kernels read, and the executed
// instructions that the coefficients of the Triton capability
// (fusion::kTriton) predict for its generated kernels.

#include "fhelium-compiler/Cost/Graph.h"

#include <memory>
#include <string>

#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/Value.h"

namespace mlir {
class Operation;
}  // namespace mlir

namespace fhelium::cost {

struct RegionWork {
  // The requirement of the code generator that the region does not meet
  // (fusion::bind, fusion::plan), or empty. Operand slots are the inputs,
  // result slots the outputs and workspaces the transform scratch.
  std::string error;
  OperationWork work;
};

RegionWork regionWork(llvm::ArrayRef<mlir::Operation*> ops,
                      llvm::ArrayRef<mlir::Value> inputs,
                      llvm::ArrayRef<mlir::Value> outputs,
                      const Pricing& pricing,
                      int64_t sites);

// A growing region's converted values, expression graph and feasibility.
// Failed additions leave the accepted region unchanged. finish() plans the
// completed region with the bound expressions and selected kernel site limit.
class RegionPlanner {
 public:
  RegionPlanner(const Pricing& pricing, int64_t sites);
  ~RegionPlanner();
  bool append(llvm::ArrayRef<mlir::Operation*> operations);
  std::string finish();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Whether a generated kernel can evaluate `op`.
bool generated(mlir::Operation* op);

}  // namespace fhelium::cost

// Link plans: the operations of one function grouped by lowering key.
#pragma once

#include <cstdint>
#include <vector>

namespace mlir {
class Operation;
namespace func {
class FuncOp;
}
}  // namespace mlir

namespace fhelium {
/// Operations of one function body grouped by lowering key: operation name,
/// properties, discardable attributes, operand and result types.
/// `calls` holds per operation `key, operand count, operand ids, result
/// count, result ids`. Value ids number the block arguments first, then the
/// results of `roots` (materials and tables), then operation results.
/// `operations` holds the operation of each call.
struct LinkPlan {
  std::vector<int64_t> calls;
  std::vector<mlir::Operation*> operations;
  std::vector<mlir::Operation*> keys;
  std::vector<mlir::Operation*> roots;
  std::vector<int64_t> outputs;
  int64_t arguments = 0;
};
LinkPlan buildLinkPlan(mlir::func::FuncOp function);
/// Lowering key of `op`: name, properties, discardable attributes, operand
/// and result types and, for a fused region, its body structure, as uniqued
/// pointers. Operations of equal keys lower alike for equal root operands.
std::vector<const void*> loweringKey(mlir::Operation& op);
}  // namespace fhelium

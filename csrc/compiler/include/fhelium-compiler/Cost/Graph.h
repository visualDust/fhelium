#pragma once

// Work graphs of compiler IR.
//
// The work of one operation is the work graph of the operation lowered and
// executed alone in record mode: its nodes, whose accesses name a slot of the
// operation (an operand Tensor, a result, a workspace or a table that its
// lowering adds) and the byte offset in it. A provider supplies the work of
// operations; the graph of a function body joins the work of its operations
// through value ids, places results and workspaces by lifetime as Runner
// schedule planning places arena buffers (Placement.h), and gives arguments,
// materials, tables and outputs storage of their own.

#include "fhelium-compiler/Cost/Model.h"
#include "mlir-c/IR.h"

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mlir {
class MLIRContext;
class Operation;
}  // namespace mlir

namespace fhelium::cost {

// A storage that the work of one operation accesses. A view is a result that
// is a range of an operand: result `index` starts `start` bytes into the
// operand in position `part`.
struct Slot {
  enum Kind : int8_t { operand, result, workspace, constant, view };
  Kind kind = workspace;
  // Operand or result position, else -1.
  int64_t index = -1;
  // Tensor of an operand that several Tensors make up, such as a key's data
  // and seed.
  int64_t part = 0;
  int64_t bytes = 0;
  // Nodes [start, end) of the operation over which a workspace is allocated.
  int64_t start = 0;
  int64_t end = 0;
  // A constant's recipe, from which a process obtains its Tensor (the JSON
  // text of a fhelium.compile.mlir constant recipe): operations whose
  // lowerings add constants of equal tokens read one storage.
  std::string token;
};

// Work of one operation lowered alone. Accesses of `graph` hold a slot index
// in `value` (-1 for none) and the byte offset in that slot in `address`.
struct OperationWork {
  WorkGraph graph;
  std::vector<Slot> slots;
};

// What prices the work of a provider: the prices of the device that runs it,
// the observed relative error of predicted differences by decision kind
// (fhelium.compile.cost operation_uncertainty), and the facts of the values
// that the IR does not carry: the bytes of one residue and the standard
// deviation of the error of the Engine's evaluation keys.
struct Pricing {
  Prices prices;
  std::map<std::string, double> uncertainty;
  int64_t residue_bytes = 4;
  double error_stddev = 0;
  // The NTT algorithm of transforms (fhelium.config.ntt policy name).
  std::string ntt_backend;
  // Calibrated prices permit implementation choices; work remains available.
  bool calibrated = false;
};

// Estimated seconds of an operation executed alone and the bytes of the arena
// that holds its intermediate values and workspaces.
struct OperationCost {
  double seconds = 0;
  int64_t workspace = 0;
};

// Source of the work of operations and of its pricing.
class Provider {
 public:
  virtual ~Provider() = default;
  // The work of `op` with the materials and tables that define its operands.
  virtual const OperationWork& work(mlir::Operation* op) = 0;
  // The cost of `op` executed alone, from its work and the pricing.
  virtual OperationCost cost(mlir::Operation* op) = 0;
  virtual const Pricing& pricing() const = 0;
};

// Lookups of a cached provider: by signature, in the process, on disk, and
// lowerings with their host seconds.
struct ProviderStatistics {
  int64_t signatures = 0;
  int64_t process = 0;
  int64_t disk = 0;
  int64_t lowered = 0;
  double lower_seconds = 0;
};

// A provider that obtains the work of an operation from `lower`, which
// receives the isolated module of the operation (`isolate`) and owns it. It
// keeps the work by signature for its lifetime, by `identity` and the generic
// text of the isolated module in the process and, with a nonempty
// `directory`, in files of that directory. `identity` names everything else
// that the work depends on: the build, the CKKS configuration, the residue
// dtype and the device whose launch code sizes the grids.
MLIR_CAPI_EXPORTED std::shared_ptr<Provider> cachedProvider(
    std::function<OperationWork(MlirModule module)> lower,
    Pricing pricing,
    std::string identity,
    std::string directory);
MLIR_CAPI_EXPORTED ProviderStatistics statistics(const Provider& provider);

// Registers the provider that compiler passes in `context` query, or none.
// While a provider is registered, `context` runs passes on the thread that
// runs the pass manager, since a provider may call back into Python, whose
// bindings hold the GIL while a pass manager runs.
MLIR_CAPI_EXPORTED void setProvider(MlirContext context,
                                    std::shared_ptr<Provider> provider);
// The provider registered for `context`, or null.
MLIR_CAPI_EXPORTED Provider* provider(mlir::MLIRContext* context);

// Identity of the work of `op`: its lowering key (Analysis/LinkPlan.h) and
// the attributes and types of the materials and tables that define its
// operands, as uniqued pointers.
std::vector<const void*> signature(mlir::Operation* op);

// A module with one function `entry` that takes the operands of `op` that no
// material or table defines, defines those materials and tables, applies a
// clone of `op` and returns its results, and clones of the symbols of the
// module of `op` that `op` references, such as the callee of a bootstrap,
// directly or through other referenced symbols.
MlirModule isolate(mlir::Operation* op);

// The work graph of a function body and, per node, the index of the
// operation (in link-plan call order) whose work it belongs to.
struct FunctionGraph {
  WorkGraph graph;
  std::vector<int64_t> operation;
  // Bytes of the arena that holds results and workspaces.
  int64_t arena_bytes = 0;
};

// The storage of a constant: its identity, the byte offset of the constant
// in it and its bytes.
struct Constant {
  std::string storage;
  int64_t offset = 0;
  int64_t bytes = 0;
};
// The storage of the constant of a token, if known.
using Constants =
    std::function<std::optional<Constant>(const std::string& token)>;

// Joins the work of the operations of `function` in link-plan order. Value
// ids follow the link plan: arguments and outputs are inputs and outputs,
// materials and tables and the constants of operation lowerings are resident,
// and results and workspaces share one arena whose offsets Runner placement
// assigns by lifetime: a result lives from the start of the operation that
// produces it to the end of the last operation that accesses it, a view of
// another value keeps that value alive, and a workspace lives over its nodes.
// A constant whose storage `constants` knows is a range of that storage,
// which constants of other tokens may share; other constants are storages of
// their own by token. Nodes depend on their predecessor.
FunctionGraph build(mlir::Operation* function,
                    Provider& provider,
                    const Constants& constants = {});
MLIR_CAPI_EXPORTED FunctionGraph build(MlirOperation function,
                                       Provider& provider,
                                       const Constants& constants = {});

// The cost of `op` executed alone (Provider::cost).
OperationCost estimate(mlir::Operation* op, Provider& provider);
MLIR_CAPI_EXPORTED OperationCost estimate(MlirOperation op, Provider& provider);

}  // namespace fhelium::cost

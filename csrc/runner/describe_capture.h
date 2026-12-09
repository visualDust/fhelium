#pragma once

// Reading a captured device graph for launch descriptions
// (fhelium/describe.h). A description captures the launches of an operation
// or program into a graph that is never instantiated; these functions read the
// graph that the current stream is capturing and the nodes of a finished
// capture.

#include <cstdint>
#include <string>
#include <vector>

namespace fhelium::exec::detail {

// Nodes of a captured graph in creation order, one array per field. `kind` is
// 0 for a kernel, 1 for a memset, 2 for a copy and 3 for any other node;
// `bytes` is the extent that a memset or copy writes.
struct GraphNodes {
  std::vector<int8_t> kind;
  std::vector<std::string> name;  // mangled kernel name
  std::vector<int64_t> grid;      // x, y, z per node
  std::vector<int64_t> block;     // x, y, z per node
  std::vector<int64_t> dynamic_shared;
  std::vector<int64_t> static_shared;
  std::vector<int64_t> registers;
  std::vector<int64_t> local_bytes;
  std::vector<int64_t> bytes;
  // Copy direction: 0 none, 1 HtoD, 2 DtoH, 3 DtoD, 4 PtoP.
  std::vector<int8_t> copy_kind;
  // CPU is -1, CUDA devices are nonnegative, non-copy nodes are -2.
  std::vector<int64_t> copy_source_device;
  std::vector<int64_t> copy_target_device;
  // Host allocation: -1 no host operand, 0 pageable, 1 pinned.
  std::vector<int8_t> copy_pinned;
  // NUMA node of the host operand's first page, -1 if absent or unknown.
  std::vector<int64_t> copy_host_numa;
  // CUDA device that runs a kernel or memset, the GPU of a copy (its source
  // device unless that is the host), -1 for other nodes.
  std::vector<int64_t> device;
  std::vector<uint64_t> handle;  // cudaGraphNode_t
  // Dependency edges (cudaGraphNode_t pairs, from before to).
  std::vector<uint64_t> edge_from;
  std::vector<uint64_t> edge_to;
};

// The nodes (cudaGraphNode_t) that the next work captured on the current
// stream of the current device will depend on; empty when the stream is not
// capturing or has captured nothing yet.
std::vector<uint64_t> capture_dependencies();

// The number of nodes in the graph that the current stream of the current
// device is capturing; 0 when the stream is not capturing.
int64_t captured_nodes();

// Program steps of a launch description. While a description is active,
// Runners note the program step (Runner::step) and instruction of each
// instruction they execute together with their call depth, 0 for a top-level
// run; a change of depth or step, or an instruction after launches, records
// (first node, depth, step, instruction), the first node being the
// captured_nodes() count before the instruction's work; otherwise the record
// takes the new instruction. A top-level run starts a new record; when it
// ends, end_steps drops its last records that have no launches. take_steps
// returns the records and resets the depth.
void note_step(int64_t depth, int64_t step, int64_t pc);
void restart_steps();
void end_steps();
std::vector<int64_t> take_steps();

// Allocations of a launch description. Between begin_allocations and
// end_allocations, the CUDA caching allocator's allocations and free requests
// made by the calling thread are rows (action: 1 allocation, 0 free request;
// device; address; bytes; captured_nodes() at the request).
// allocation_count returns the number of rows so far.
void begin_allocations();
std::vector<int64_t> end_allocations();
int64_t allocation_count();

// Capture a linear copy on the current stream of `device`. The stream must
// already be capturing; this function never submits an executing copy.
void capture_copy(void* target,
                  const void* source,
                  int64_t bytes,
                  int64_t device);

// The nodes of `graph`, a cudaGraph_t.
GraphNodes graph_nodes(uint64_t graph);
// The mangled name of the kernel whose host function is `function`.
std::string host_kernel_name(const void* function);
// Resources per thread and block of the compiled kernel whose host function
// is `function`.
struct KernelAttributes {
  int64_t registers = 0;
  int64_t static_shared = 0;
  int64_t local_bytes = 0;
};
KernelAttributes kernel_attributes(const void* function);
// Demangles a kernel name; names that are not mangled are returned unchanged.
std::string demangle(const std::string& name);

}  // namespace fhelium::exec::detail

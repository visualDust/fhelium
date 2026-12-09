#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <fhelium/runtime.h>

#if !defined(_MSC_VER)
#include <cxxabi.h>
#endif

#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../describe_capture.h"

namespace fhelium::exec::detail {
namespace {

// Driver entry points, resolved through the runtime so that the library does
// not link the driver.
struct Driver {
  CUresult (*node_params)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS_v2*) = nullptr;
  CUresult (*function_name)(const char**, CUfunction) = nullptr;
  CUresult (*function_attribute)(int*,
                                 CUfunction_attribute,
                                 CUfunction) = nullptr;
  CUresult (*kernel_name)(const char**, CUkernel) = nullptr;
  CUresult (*kernel_attribute)(int*,
                               CUfunction_attribute,
                               CUkernel,
                               CUdevice) = nullptr;
  CUresult (*context_device)(CUdevice*, CUcontext) = nullptr;
};

template <typename Function>
void resolve(const char* symbol, Function& function) {
  void* address = nullptr;
  cudaDriverEntryPointQueryResult status{};
  C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion(
      symbol, &address, CUDART_VERSION, cudaEnableDefault, &status));
  TORCH_CHECK(status == cudaDriverEntryPointSuccess && address != nullptr,
              "The CUDA driver has no entry point ",
              symbol);
  function = reinterpret_cast<Function>(address);
}

const Driver& driver() {
  static std::once_flag once;
  static Driver functions;
  std::call_once(once, [] {
    resolve("cuGraphKernelNodeGetParams", functions.node_params);
    resolve("cuFuncGetName", functions.function_name);
    resolve("cuFuncGetAttribute", functions.function_attribute);
    resolve("cuKernelGetName", functions.kernel_name);
    resolve("cuKernelGetAttribute", functions.kernel_attribute);
    resolve("cuCtxGetDevice", functions.context_device);  // _v2
  });
  return functions;
}

void check(CUresult result, const char* what) {
  TORCH_CHECK(result == CUDA_SUCCESS,
              "CUDA driver call ",
              what,
              " failed (",
              static_cast<int>(result),
              ")");
}

}  // namespace

std::string demangle(const std::string& name) {
#if defined(_MSC_VER)
  return name;
#else
  int status = 0;
  std::unique_ptr<char, void (*)(void*)> text(
      abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status), std::free);
  return status == 0 && text ? std::string(text.get()) : name;
#endif
}

std::string host_kernel_name(const void* function) {
  const char* name = nullptr;
  C10_CUDA_CHECK(cudaFuncGetName(&name, function));
  return name;
}

KernelAttributes kernel_attributes(const void* function) {
  cudaFuncAttributes attributes{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, function));
  return {attributes.numRegs,
          static_cast<int64_t>(attributes.sharedSizeBytes),
          static_cast<int64_t>(attributes.localSizeBytes)};
}

std::vector<uint64_t> capture_dependencies() {
  const auto stream = c10::cuda::getCurrentCUDAStream();
  cudaStreamCaptureStatus status{};
  const cudaGraphNode_t* dependencies = nullptr;
  size_t count = 0;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(
      stream, &status, nullptr, nullptr, &dependencies, nullptr, &count));
  if (status != cudaStreamCaptureStatusActive) return {};
  std::vector<uint64_t> result(count);
  for (size_t i = 0; i < count; ++i)
    result[i] = reinterpret_cast<uint64_t>(dependencies[i]);
  return result;
}

int64_t captured_nodes() {
  const auto stream = c10::cuda::getCurrentCUDAStream();
  cudaStreamCaptureStatus status{};
  cudaGraph_t graph = nullptr;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(
      stream, &status, nullptr, &graph, nullptr, nullptr, nullptr));
  if (status != cudaStreamCaptureStatusActive) return 0;
  size_t count = 0;
  C10_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
  return static_cast<int64_t>(count);
}

namespace {
thread_local std::vector<int64_t>* allocation_rows = nullptr;
}  // namespace

void begin_allocations() {
  static std::once_flag attached;
  std::call_once(attached, [] {
    c10::cuda::CUDACachingAllocator::attachAllocatorTraceTracker(
        [](const c10::CachingDeviceAllocator::TraceEntry& entry) {
          using Action = c10::CachingDeviceAllocator::TraceEntry::Action;
          auto* rows = allocation_rows;
          if (rows == nullptr || (entry.action_ != Action::ALLOC &&
                                  entry.action_ != Action::FREE_REQUESTED))
            return;
          // Runs under the allocator lock: errors must not propagate.
          int64_t position = 0;
          try {
            position = captured_nodes();
          } catch (...) {
          }
          rows->insert(rows->end(),
                       {entry.action_ == Action::ALLOC ? 1 : 0,
                        static_cast<int64_t>(entry.device_),
                        static_cast<int64_t>(entry.addr_),
                        static_cast<int64_t>(entry.size_),
                        position});
        });
  });
  static thread_local std::vector<int64_t> rows;
  rows.clear();
  allocation_rows = &rows;
}

std::vector<int64_t> end_allocations() {
  if (allocation_rows == nullptr) return {};
  auto rows = std::exchange(*allocation_rows, {});
  allocation_rows = nullptr;
  return rows;
}

int64_t allocation_count() {
  return allocation_rows == nullptr
             ? 0
             : static_cast<int64_t>(allocation_rows->size() / 5);
}

void capture_copy(void* target,
                  const void* source,
                  int64_t bytes,
                  int64_t device) {
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  const auto stream = c10::cuda::getCurrentCUDAStream();
  cudaStreamCaptureStatus status{};
  C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
  TORCH_CHECK(status == cudaStreamCaptureStatusActive,
              "capture_copy_ requires an active CUDA stream capture");
  C10_CUDA_CHECK(
      cudaMemcpyAsync(target, source, bytes, cudaMemcpyDefault, stream));
}

GraphNodes graph_nodes(uint64_t handle) {
  const auto& api = driver();
  auto graph = reinterpret_cast<cudaGraph_t>(handle);
  size_t count = 0;
  C10_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  C10_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  // Device of each kernel context.
  std::unordered_map<CUcontext, int64_t> contexts;
  const auto context_device = [&](CUcontext context) -> int64_t {
    if (context == nullptr) return device;
    auto found = contexts.find(context);
    if (found == contexts.end()) {
      CUdevice index = 0;
      check(api.context_device(&index, context), "cuCtxGetDevice");
      found = contexts.emplace(context, index).first;
    }
    return found->second;
  };
  GraphNodes result;
  result.kind.reserve(count);
  for (auto node : nodes) {
    int64_t node_device = -1;
    cudaGraphNodeType type{};
    C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    int64_t grid[3] = {0, 0, 0}, block[3] = {0, 0, 0};
    int64_t dynamic_shared = 0, bytes = 0;
    int static_shared = 0, registers = 0, local = 0;
    std::string name;
    int8_t kind = 3, copy_kind = 0, copy_pinned = -1;
    int64_t copy_source_device = -2, copy_target_device = -2;
    int64_t copy_host_numa = -1;
    if (type == cudaGraphNodeTypeKernel) {
      kind = 0;
      CUDA_KERNEL_NODE_PARAMS_v2 params{};
      check(api.node_params(reinterpret_cast<CUgraphNode>(node), &params),
            "cuGraphKernelNodeGetParams");
      grid[0] = params.gridDimX;
      grid[1] = params.gridDimY;
      grid[2] = params.gridDimZ;
      block[0] = params.blockDimX;
      block[1] = params.blockDimY;
      block[2] = params.blockDimZ;
      dynamic_shared = params.sharedMemBytes;
      node_device = context_device(params.ctx);
      const char* text = nullptr;
      if (params.func != nullptr) {
        check(api.function_name(&text, params.func), "cuFuncGetName");
        check(api.function_attribute(
                  &registers, CU_FUNC_ATTRIBUTE_NUM_REGS, params.func),
              "cuFuncGetAttribute");
        check(api.function_attribute(&static_shared,
                                     CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                                     params.func),
              "cuFuncGetAttribute");
        check(api.function_attribute(
                  &local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, params.func),
              "cuFuncGetAttribute");
      } else {
        check(api.kernel_name(&text, params.kern), "cuKernelGetName");
        check(api.kernel_attribute(
                  &registers, CU_FUNC_ATTRIBUTE_NUM_REGS, params.kern, device),
              "cuKernelGetAttribute");
        check(api.kernel_attribute(&static_shared,
                                   CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                                   params.kern,
                                   device),
              "cuKernelGetAttribute");
        check(api.kernel_attribute(&local,
                                   CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                                   params.kern,
                                   device),
              "cuKernelGetAttribute");
      }
      name = text == nullptr ? std::string() : std::string(text);
    } else if (type == cudaGraphNodeTypeMemset) {
      kind = 1;
      cudaMemsetParams params{};
      C10_CUDA_CHECK(cudaGraphMemsetNodeGetParams(node, &params));
      bytes = static_cast<int64_t>(params.width * params.height *
                                   params.elementSize);
      cudaPointerAttributes target{};
      C10_CUDA_CHECK(cudaPointerGetAttributes(
          &target, reinterpret_cast<void*>(params.dst)));
      node_device = target.device;
    } else if (type == cudaGraphNodeTypeMemcpy) {
      kind = 2;
      cudaMemcpy3DParms params{};
      C10_CUDA_CHECK(cudaGraphMemcpyNodeGetParams(node, &params));
      bytes = static_cast<int64_t>(params.extent.width * params.extent.height *
                                   params.extent.depth);
      cudaPointerAttributes source{}, target{};
      C10_CUDA_CHECK(cudaPointerGetAttributes(&source, params.srcPtr.ptr));
      C10_CUDA_CHECK(cudaPointerGetAttributes(&target, params.dstPtr.ptr));
      const bool source_host = source.type == cudaMemoryTypeHost ||
                               source.type == cudaMemoryTypeUnregistered;
      const bool target_host = target.type == cudaMemoryTypeHost ||
                               target.type == cudaMemoryTypeUnregistered;
      copy_source_device = source_host ? -1 : source.device;
      copy_target_device = target_host ? -1 : target.device;
      if (source_host && !target_host) {
        copy_kind = 1;
        copy_pinned = source.type == cudaMemoryTypeHost;
        copy_host_numa = fhelium::runtime::host_numa_node(params.srcPtr.ptr);
      } else if (!source_host && target_host) {
        copy_kind = 2;
        copy_pinned = target.type == cudaMemoryTypeHost;
        copy_host_numa = fhelium::runtime::host_numa_node(params.dstPtr.ptr);
      } else if (!source_host && !target_host) {
        copy_kind = source.device == target.device ? 3 : 4;
      }
    }
    result.kind.push_back(kind);
    result.name.push_back(std::move(name));
    result.grid.insert(result.grid.end(), grid, grid + 3);
    result.block.insert(result.block.end(), block, block + 3);
    result.dynamic_shared.push_back(dynamic_shared);
    result.static_shared.push_back(static_shared);
    result.registers.push_back(registers);
    result.local_bytes.push_back(local);
    result.bytes.push_back(bytes);
    result.copy_kind.push_back(copy_kind);
    result.copy_source_device.push_back(copy_source_device);
    result.copy_target_device.push_back(copy_target_device);
    result.copy_pinned.push_back(copy_pinned);
    result.copy_host_numa.push_back(copy_host_numa);
    if (kind == 2)
      node_device =
          copy_source_device >= 0 ? copy_source_device : copy_target_device;
    result.device.push_back(node_device);
    result.handle.push_back(reinterpret_cast<uint64_t>(node));
  }
  size_t edges = 0;
  C10_CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edges));
  std::vector<cudaGraphNode_t> from(edges), to(edges);
  std::vector<cudaGraphEdgeData> data(edges);
  C10_CUDA_CHECK(
      cudaGraphGetEdges(graph, from.data(), to.data(), data.data(), &edges));
  for (size_t i = 0; i < edges; ++i) {
    result.edge_from.push_back(reinterpret_cast<uint64_t>(from[i]));
    result.edge_to.push_back(reinterpret_cast<uint64_t>(to[i]));
  }
  return result;
}

}  // namespace fhelium::exec::detail

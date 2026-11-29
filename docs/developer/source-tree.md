# Source tree

This map identifies the current implementation owners for common development tasks. It emphasizes the Eager and Compile use models and the Backend execution layer they share. Generated files and private helpers may move within a release series.

## Repository map

```text
fhelium/
  config/          CKKS parameters and presets, NTT policy, security assessment
  values/          public CKKS values, keys, represented state, Tensor residency
  eager/           immediate Engine execution, key inventory, device-local dispatch
  ir/              operation catalog and CKKS state equations
  compile/         compiled callables, specializations, cache identity, export
    mlir/           MLIR capture, interpreter, pipelines, preparation, linking, disk cache
  _mlir/           MLIR Python bindings with the FHElium dialects and passes
  backend/         implementation registry, resources, lowering to exec, schedules, Runner
    ckks/           codec, cryptography, CKKS resources, and whole-operation algorithms
    rns/            modulus chains, layouts, parameters, resources, and RNS operations
    ntt/            device tables, resources, and configured NTT executors
    random/         cryptographic random streams over the native samplers
    memory/         registered placement-transfer operations and resources
    distributed/    registered process-group operations and resources
    triton/         selected RNS kernels and fusion-region code generation
    fusion.py       fused-region descriptions read by fusion implementations
  native/          extension loading, ABI diagnostics, CUDA inspection, typed wrappers
  runtime/         topology/memory observation, buffers, signatures, and CUDA Graphs
  distributed/     process setup, typed transport, and public value collectives
  serialization/   versioned public-value files
  store/           value store references, generations, and repository
  residency/       live-value ownership, accounting, admission, plans, and lifetimes
  algorithms/      polynomial evaluation and linear transforms over Eager arithmetic
  bootstrap/       CKKS full-slot bootstrapping plans, keys, preparation, and steps
  experimental/    opt-in multiparty CKKS
  benchmarks/      benchmark definitions, evidence schemas, and built-in runners
  utils/           narrowly shared algorithms such as rotation decomposition
  _cli/            command-line entry points
csrc/
  compiler/        MLIR dialects, passes, exec schedule translation and planning, Python extensions
  include/fhelium/ public libfhelium C++ headers
  ops/rns/         libfhelium residue arithmetic: public-function routing and CPU/CUDA/HIP implementations
  ops/ntt/         libfhelium NTT: public-function routing and CPU/CUDA/HIP implementations
  ops/ckks/        libfhelium CKKS Tensor primitives: public-function routing and CPU/CUDA/HIP implementations
  ops/random/      libfhelium ChaCha20 key streams and samplers: public-function routing and CPU/CUDA/HIP implementations
  ops/operations/  libfhelium whole RNS, NTT, and CKKS operations composed from the primitives
  ops/common/      shared native validation, device routing, and arithmetic helpers
  parameters/      libfhelium CKKS presets, prime catalog, security table, and key-digit partition
  tables/          libfhelium host construction of RNS, NTT, and CKKS tables
  keys/            libfhelium CKKS key generation composed from the primitives
  torchops/        PyTorch schemas and registrations of libfhelium functions (_ops module)
  runtime/         CUDA and HIP device/peer inspection implementations
examples/          numbered Eager, Compile, execution, distributed, and research workflows; cpp/ C++ library consumer
tests/             focused tests organized by owning package
packaging/         wheel, release, repository, and package-index tooling
docs/              user, concept, how-to, benchmark, developer, and API documentation
```

## Execution ownership at a glance

```mermaid
graph TB
    APP[Application]

    subgraph Eager
        ENG[fhelium.eager.Engine]
        ECALL[Immediate metadata transition<br/>and direct operation dispatch]
        ENG --> ECALL
    end

    subgraph Compile
        CALLABLE[fhelium.compile.compile]
        CAP[Capture as fhelium_ckks module]
        PASS[Pass pipeline]
        LOWER[Lowering stage: hoist, lower to RNS/NTT, fuse]
        LINK[Link fragments]
        SCHED[Exec schedule]
        CALLABLE --> CAP --> PASS --> LOWER --> LINK --> SCHED
    end

    IMPL[Registered Backend implementation]
    PY[CKKS, RNS, and NTT Python execution]
    NATIVE[Typed wrapper and torch.ops]
    RUNNER[libfhelium Runner]
    DEVICE[CPU C++, CUDA, or HIP kernel]
    GENERATED[Backend-generated kernels]

    APP --> ENG
    APP --> CALLABLE
    ECALL --> IMPL
    IMPL --> PY --> NATIVE --> DEVICE
    IMPL --> GENERATED
    IMPL -. lowered by .-> LINK
    SCHED --> RUNNER
    RUNNER --> NATIVE
    RUNNER --> GENERATED
```

Eager executes a requested operation without an SSA graph. Compile captures a function as an MLIR module, transforms and lowers it, and links it into one schedule before running it. Eager and Compile invoke the `OperationImplementation` interface with Tensor payloads and concrete resources.

## Public values and configuration

| Goal | First file(s) |
| --- | --- |
| Ciphertext payload and represented state | `fhelium/values/ciphertext.py` |
| Plaintext representations | `fhelium/values/plaintext.py` |
| Compressed plaintext representation | `fhelium/values/compressed_plaintext.py` |
| Key layouts and rotation-step identity | `fhelium/values/keys.py` |
| CKKS state vocabulary | `fhelium/values/state.py` |
| Tensor movement and value-local byte accounting | `fhelium/values/tensor_resident.py` |
| CKKS configuration and packaged primes | `fhelium/config/` |

Public value classes carry value state and Tensor storage. Execution services, process groups, stored-value names, and application cache policy remain with their own packages.

## Eager execution

| Goal | First file(s) |
| --- | --- |
| Public operations, factories, and metadata transitions | `fhelium/eager/_engine.py` |
| Device-local direct Backend dispatch | `fhelium/eager/_operation_dispatch.py` |
| Evaluation-key selection, replication and generation (`Engine._evaluation_key`) | `fhelium/eager/_engine.py` |
| Ciphertext operators, pending state and alignment | `fhelium/eager/_operators.py` |
| Rotation-key path selection | `fhelium/eager/_rotation.py` |
| Eager input checks | `fhelium/eager/_validation.py` |
| Device resource construction | `fhelium/backend/ckks/materialization.py` |

An `Engine` owns one CKKS configuration and creates per-device services lazily. Evaluator operations dispatch from operand placement. Cross-device key copying occurs only when the caller enables automatic key replication.

## Compiler

| Goal | First file(s) |
| --- | --- |
| Dialect, type, and pass definitions | `csrc/compiler/include/fhelium-compiler/Dialect/<Name>/IR/`, `csrc/compiler/include/fhelium-compiler/Dialect/<Name>/Transforms/Passes.td`, `csrc/compiler/include/fhelium-compiler/Conversion/Passes.td` |
| Type inference, verifiers, and folders | `csrc/compiler/lib/Dialect/<Name>/IR/` |
| CKKS depth and scale assignment, mod_switch sinking, rotation hoisting, preparation outlining | `csrc/compiler/lib/Dialect/CKKS/Transforms/` |
| Managed-value placement and rotation factoring | `csrc/compiler/lib/Dialect/Logical/Transforms/` |
| Logical-to-CKKS and CKKS-to-RNS lowering | `csrc/compiler/lib/Conversion/` |
| RNS fusion | `csrc/compiler/lib/Dialect/RNS/Transforms/FuseRns.cpp` |
| Key requirements and link plans | `csrc/compiler/lib/Analysis/` |
| `exec` schedule translation and planning | `csrc/compiler/lib/Schedule/` |
| C API | `csrc/compiler/lib/CAPI/`, `csrc/compiler/include/fhelium-compiler-c/` |
| Python extensions | `csrc/compiler/python/` |
| Python dialect modules | `fhelium/_mlir/dialects/` (`fhelium_ckks`, `fhelium_logical`, `fhelium_rns`, `fhelium_ntt`, `fhelium_dist`, `fhelium_memory`, `exec`) |
| Operation catalog and residue structures | `fhelium/ir/_operations.py` |
| CKKS state equations | `fhelium/ir/ckks_state.py` |
| Capture and traced values | `fhelium/compile/mlir/_capture.py` |
| Reference interpreter | `fhelium/compile/mlir/_interpret.py` |
| Pass pipelines | `fhelium/compile/mlir/_pipeline.py` |
| Preparation functions and material location | `fhelium/compile/mlir/_prepare.py` |
| Lowering stage and scheduling of a specialization | `fhelium/compile/mlir/_compile.py` |
| Linking | `fhelium/compile/mlir/_link.py` |

Captured functions carry the value state of every value in their types. `fc.compile` runs the caller's pipeline, outlines the preparation function, and runs the lowering stage, `default_lowering(signature)` unless `lowering=` replaces it, which lowers CKKS operations to registered RNS and NTT operations and fuses them, or keeps key switches whole with `key-switches=false`.

## Backend execution

| Goal | First file(s) |
| --- | --- |
| Built-in implementation assembly | `fhelium/backend/assembly.py` |
| Implementation protocol and registry | `fhelium/backend/implementation.py` |
| OperationBackend and direct dispatch | `fhelium/backend/execution.py` |
| Exec recording and fragments | `fhelium/backend/lowering.py` |
| Fused-region descriptions | `fhelium/backend/fusion.py` |
| Exec translation into Runner schedules | `fhelium/backend/schedule.py`, `fhelium/backend/runner.py` |
| Backend workspace | `fhelium/backend/workspace.py` |
| Resource requirements and linked bindings | `fhelium/backend/resources.py` |
| Whole CKKS arithmetic and key switching | `fhelium/backend/ckks/arithmetic.py`, `fhelium/backend/ckks/key_switch.py` |
| Batch stacking and selection | `fhelium/backend/ckks/batch.py` |
| Codec | `fhelium/backend/ckks/codec/` |
| Encryption, decryption, and key creation | `fhelium/backend/ckks/crypto/` |
| CKKS resource materialization | `fhelium/backend/ckks/materialization.py`, `fhelium/backend/ckks/crypto/_resources.py` |
| Rescale and key-switch arithmetic | `fhelium/backend/rns/rescale.py`, `fhelium/backend/rns/modup.py`, `fhelium/backend/rns/moddown.py`, `fhelium/backend/rns/key_product.py` |
| Scheduled hoisted rotation execution | `fhelium/backend/ckks/rotation/` |
| RNS chain, layout, parameters, and decomposition | `fhelium/backend/rns/` |
| NTT context, resources, plans, tables, and executors | `fhelium/backend/ntt/` |
| Placement-transfer operations | `fhelium/backend/memory/` |
| Process-group operations | `fhelium/backend/distributed/` |

`OperationBackend` owns an implementation registry and an immutable `BackendWorkspace`. Eager resolves and caches individual direct calls through that owner. Linking resolves the operations of a lowered function through the same registry and composes their fragments into one schedule.

## Native ABI and kernels

| Layer | Location |
| --- | --- |
| Torch operator loading and ABI checks | `fhelium/native/runtime.py`, `fhelium/native/_abi.py` |
| Compiled Torch extension and build manifest | `fhelium/native/torchops/` |
| Installed C++ SDK: libfhelium, headers, CMake package | `fhelium/native/lib/`, `fhelium/native/include/`, `fhelium/native/share/cmake/` in a wheel; `build/<wheel tag>/editable/sdk/` in an editable install |
| Generated typed wrappers | `fhelium/native/wrapper/{rns_ops,ntt_ops,ckks_ops}.py` |
| Wrapper generator | `scripts/generate_native_wrappers.py` |
| Public C++ declarations | `csrc/include/fhelium/{ckks,rns,ntt,ntt_diagnostic,rns_parameters}.h` |
| Public-function device routing | `csrc/ops/<family>/api.cpp`, `csrc/ops/common/backend_dispatch.h` |
| Backend entry-point declarations | `csrc/ops/<family>/backends.h` |
| PyTorch schemas and registrations | `csrc/torchops/{ckks,rns,ntt}_ops.cpp` |
| CPU implementations | `csrc/ops/<family>/cpu/` |
| CUDA implementations | `csrc/ops/<family>/cuda/` |
| HIP implementations | `csrc/ops/<family>/hip/` |
| Shared Tensor and RNS helpers | `csrc/ops/common/` |
| GPU topology inspection | `fhelium/native/cuda/`, `csrc/runtime/` |

Run `python scripts/generate_native_wrappers.py` after changing a native schema or the generator, then regenerate the wrapper output.

## Callable preparation, runtime, distribution, and storage

| Goal | Location |
| --- | --- |
| Callable preparation and specialization | `fhelium/compile/_callable.py`, `fhelium/compile/_specialization.py` |
| Graph route and segment statistics | `fhelium/compile/_callable.py` |
| Compile cache and source identity | `fhelium/compile/mlir/_cache.py`, `fhelium/compile/_source.py` |
| Export and load of compiled artifacts | `fhelium/compile/_export.py`, `fhelium/backend/_artifact.py`, `fhelium/native/artifact.py` |
| Schedule planning: storage, arena, Graph segments, transfers | `csrc/compiler/lib/Schedule/SchedulePlanning.cpp` |
| Native Runner and Graph capture | `csrc/runner/runner.cpp`, `csrc/runner/graph_capture.h`, `csrc/include/fhelium/runner.h`, `csrc/torchops/runner_ops.cpp` |
| Native artifact and container loading | `csrc/artifact/artifact.cpp`, `csrc/artifact/container.cpp`, `csrc/artifact/values.cpp`, `csrc/include/fhelium/artifact.h`, `csrc/include/fhelium/container.h` |
| CPU/GPU topology and memory observation | `fhelium/runtime/topology.py`, `fhelium/runtime/memory.py` |
| Reusable buffers, `DoubleBuffer`, and manual CUDA Graphs | `fhelium/runtime/buffer.py`, `fhelium/runtime/cuda_graph.py` |
| Rank and process-group initialization | `fhelium/distributed/_state.py` |
| Typed value transport and collectives | `fhelium/distributed/_transfer.py`, `fhelium/distributed/_value_collectives.py` |
| Limb collectives and ciphertext reduction | `fhelium/distributed/_limb_collectives.py`, `fhelium/distributed/_ciphertext_reduction.py` |
| Value store references and repository | `fhelium/store/reference.py`, `fhelium/store/store.py` |
| Residency ownership and accounting | `fhelium/residency/manager.py`, `fhelium/residency/model.py` |
| Residency requests, policy, plans, and controller | `fhelium/residency/request.py`, `policy.py`, `plan.py`, `controller.py` |
| Leases and tensor-free snapshots | `fhelium/residency/lease.py`, `fhelium/residency/snapshot.py` |
| Versioned value serialization | `fhelium/serialization/value.py` |
| Polynomial evaluation and linear transforms | `fhelium/algorithms/polynomial/`, `fhelium/algorithms/linear/` |
| Bootstrapping plans, keys, and periodic reduction | `fhelium/bootstrap/` |
| Multiparty CKKS | `fhelium/experimental/mpc/` |

## Focused test entry points

Start with the package that owns the changed behavior:

| Validation area | Representative tests |
| --- | --- |
| Public values and CKKS state | `tests/values/test_batch_value_model.py`, `tests/values/test_scale_management.py`, `tests/values/test_value_representation_invariants.py` |
| Value files | `tests/values/test_serialization.py` |
| Eager CKKS arithmetic | `tests/eager/test_ckks_operation_correctness.py`, `tests/eager/test_inplace_api_semantics.py` |
| Compiler, capture, and compiled callables | `tests/compile/test_mlir.py`, `tests/compile/test_compile.py` |
| Schedules | `tests/compile/test_mlir_schedule.py` |
| Generated kernels | `tests/backend/test_triton_kernel_partitions.py`, `tests/backend/test_triton_kernel_sharing.py` |
| Native schemas and mutation | `tests/native/test_native_operator_invariants.py` |
| RNS/NTT execution | `tests/backend/test_ntt_backend.py`, `tests/backend/test_scalar_arithmetic.py` |
| Distributed execution | `tests/distributed/test_distributed_operation_execution.py`, `tests/distributed/test_distributed_transfer.py` |
| Runtime buffers and CUDA Graphs | `tests/runtime/test_execution_buffer.py`, `tests/runtime/test_cuda_graph_execution.py` |
| Residency | `tests/residency/test_resource_residency.py`, `tests/residency/test_residency_controller.py` |
| Value store | `tests/store/test_value_store.py` |

Repository test discovery is the final authority because test files can evolve.

## Recommended reading routes

For immediate execution:

```text
fhelium.values → fhelium.eager.Engine → Eager operation dispatcher
→ Backend implementation → RNS/NTT context → native wrapper → csrc kernel
```

For compiled execution:

```text
compile.compile → capture (fhelium_ckks) → Pipeline → hoist, lower, fuse
→ link (Backend implementations → exec fragments) → schedule → native Runner
```

See [Dialects, capture, and passes](ir-capture-and-passes.md) and [Lowering, linking, and the Runner](linking-and-runner.md).

Read the focused tests beside each owner before changing an execution path. They capture value-state, mutation, resource, singleton-row, last-depth, and Q/QP behavior that may not be visible from a benchmark.

## Native GPU backends

Each native operation family declares its public functions in `csrc/include/fhelium` and routes them to execution backends in its `api.cpp`; `csrc/torchops` defines the Torch schemas independently of execution backends. Its `cpu/`, `cuda/`, and `hip/` directories own platform implementations. CUDA kernels and their launch schedules remain under `cuda/`; HIP kernels and their launch schedules live under `hip/`. The GPU implementations share word-level Montgomery arithmetic in `csrc/ops/common/montgomery.hpp`. Platform launch helpers, NTT stage scheduling, and runtime queries remain separately maintained.

CMake compiles CUDA `.cu` sources with NVCC or HIP `.hip` sources with HIP Clang according to `FHELIUM_NATIVE_BACKENDS` and the selected Torch environment. Both GPU builds register Torch's `CUDA` dispatch key because ROCm PyTorch uses the `cuda` Tensor device type. The native manifest distinguishes the CUDA and HIP binaries, records their Torch/runtime ABI identity, and records the HIP code-object targets. Eager and Compile continue dispatching Tensor operations through the same native schemas.

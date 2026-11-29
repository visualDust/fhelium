# Distributed internals

`fhelium.distributed` extends PyTorch distributed with collectives that preserve FHElium value metadata or apply CKKS-specific arithmetic. Process-group initialization, communication backends, rank identity, point-to-point operations, and ordinary tensor collectives remain PyTorch facilities.

## Runtime stack

```mermaid
graph TB
    APP[SPMD Python application]
    API[fhelium.distributed public API]
    META[Descriptor and group validation]
    DATA[Tensor payload operations]
    PG[torch.distributed ProcessGroup]
    CPU[Gloo or selected CPU backend]
    GPU[NCCL or selected CUDA backend]

    APP --> API --> META --> DATA --> PG
    PG --> CPU
    PG --> GPU
```

`fhelium.distributed.init()` calls `torch.distributed.init_process_group`. Under `torchrun`, the [`RANK`, `WORLD_SIZE`, and `LOCAL_RANK`](../api/environment-variables.md#distributed) environment values supply the default process identity. CUDA initialization selects `cuda:LOCAL_RANK`; CPU execution defaults to Gloo. A direct world-size-one launch uses a local `HashStore` when no rendezvous is supplied, but still creates an ordinary PyTorch `ProcessGroup`.

The package also re-exports selected `torch.distributed` APIs. Raw tensor calls retain their PyTorch signatures, mutation behavior, group semantics, and `Work` handles. FHElium-specific names such as `broadcast_ciphertext` and `all_reduce_ciphertext` identify operations that require value metadata or CKKS arithmetic.

## Rank and device identity

Three integer namespaces appear in distributed code:

- **global rank** identifies a process in the global job;
- **process-group-relative rank** identifies its position in one subgroup;
- **local rank** commonly identifies a process on one host and selects a local CUDA device.

Public collective arguments such as `src` and `dst` use the rank namespace stated by their PyTorch or FHElium interface. CUDA device indices identify process-local placement.

Each rank supplies local values and independently owned execution services. An Eager workload may construct a local `Engine`; a Compile workload binds a rank-local executable. Engines, Backend bindings, and process groups have independent lifetimes:

```mermaid
graph LR
    RANK[One process / rank]
    DEV[One selected local device]
    ENG[Rank-local Eager or Compile execution]
    VALUES[Local values and keys]
    GROUP[PyTorch ProcessGroup]

    RANK --> DEV --> ENG --> VALUES
    RANK --> GROUP
```

## Collectives in compiled functions

A compiled function represents one rank. `fhelium_dist.all_reduce_add_ciphertext` (`csrc/compiler/include/fhelium-compiler/Dialect/Dist/IR/DistOps.td`) sums a ciphertext across a process group: every rank contributes its local ciphertext \(v_k\) of one type, and the residues of each component and prime row are summed modulo that row's prime,

\[
r = \sum_k v_k \bmod q_i,
\]

which is CKKS addition of the partials; depth, actual scale, domain, and residue form are those of the operand. With the attribute `root`, a group rank, only that rank's result holds the sum and other ranks receive zeros. The group is a material of type `!fhelium_dist.group` bound to the `ProcessGroup` that the source passes to the collective, or to the default group. `fhelium_memory.transfer` copies a value's payload to a device and memory space.

Capture records `all_reduce_ciphertext` and `reduce_ciphertext` as this operation; for `reduce_ciphertext`, the destination global rank becomes the group rank `root`. The result replaces the reduced ciphertext, as the Eager collective updates its argument in place. `broadcast_ciphertext` is not captured. Python control flow that reads the rank runs at capture time, so each rank captures its own local arithmetic around the same collectives. FHElium does not verify that ranks issue matching collective sequences; a mismatch deadlocks in the process group as it does in Eager.

`torch-ciphertext-all-reduce` in `backend/distributed/operations.py` lowers the operation into Runner `collective` instructions of the rank's exec schedule. Over more than two ranks, or with `root`, each rank receives the integer sum of its row block of every rank's payload by reduce-scatter, reduces it modulo the rows' primes, and all-gathers the reduced blocks, or gathers them on `root`. Over at most two ranks without `root`, and for an int64 payload whose integer sum over the ranks could exceed the int64 range, the ranks all-gather their payloads and add them modulo the primes in group rank order; over two ranks this moves the same bytes with one collective. The integer sum does not depend on the summation order and the gathered payloads are folded in one order, so every rank holds the same bits. Rank and group size are `group_query` instructions read from the bound process group when the schedule runs. A schedule records each process group by symbol and the group size it was linked for, so collectives are planned into CUDA Graph segments like other device work, with direct execution of a segment whose process group cannot be captured, and exported artifacts bind their groups at load with `fc.load(..., groups=...)` or `fhelium::Artifact::bind_group`. The default group is recorded as `world` and binds to the `torch.distributed` WORLD group automatically. The schedule depends on the rank only when the source reads the rank during capture or its reads cannot be identified; the cache key and the artifact's `rank` field then record the rank, and `fc.load` rejects another rank. A function that closes over a `ProcessGroup` is source-key cacheable: the group enters the source identity by its c10d registry name and global ranks, a stored specialization records the registry name of each captured group, and a cache hit binds the live group registered under that name. Registry names follow group creation order, so a process that reuses the cache creates its groups in the same order. Live CUDA Graphs that hold captured NCCL work would make process-group destruction hang; `fhelium.distributed.shutdown(group)` therefore first releases the compiled schedules and loaded artifacts bound to the destroyed group (all of them for the default group), whose Runners drop their captured Graphs and group references, and an `atexit` handler does the same at interpreter exit. A released compiled callable binds its groups again at its next execution; a loaded artifact is loaded again with `fc.load(..., groups=...)`. A direct `torch.distributed.destroy_process_group()` call does not release them.

## Rank-local transfer IR

`fhelium_memory.transfer` copies the payload of a value to the device named by its `device` attribute, a PyTorch device string, in the memory space of its `memory_space` attribute: `default`, `pageable_host`, or `pinned_host`, where the host spaces require a CPU device. The residues and value state are unchanged, so the result type equals the operand type. Ordinary arithmetic operations carry no device attribute; they run on the device of their operands. Capture records `to(device)`, `cpu()`, and `pin_memory()` on a traced ciphertext as this operation, and `to` the value's current device without `copy=True` records nothing.

A same-device transfer may return the input storage, and cross-device movement delegates to PyTorch through `torch-memory-transfer` (`backend/memory/operations.py`). In a linked schedule, transfer planning can issue host-device transfers on copy streams ([Lowering, linking, and the Runner](linking-and-runner.md#transfer-and-cpu-task-planning)); Residency placement stays outside the operation.

The Backend transfer implementation consumes one Tensor payload; public Ciphertext, Plaintext, and key objects are decomposed into their Tensor leaves and reconstructed around it.

## Descriptor and payload phases

A typed value transfer separates control metadata from tensor payloads. The sender converts a value into a `ValueEnvelope`-derived descriptor containing:

- transfer protocol version;
- concrete FHElium value type and value-schema version;
- non-tensor arithmetic metadata;
- tensor names, shapes, dtypes, and CPU/CUDA device type.

The receiver validates the descriptor, allocates the corresponding tensor leaves on its rank-local device, transfers those leaves, and reconstructs the typed value through the value schema.

```mermaid
sequenceDiagram
    participant S as Source rank
    participant C as Group-consistent control phase
    participant R as Receiver rank
    participant P as Tensor payload collectives

    S->>C: value descriptor
    C->>C: validate protocol, arguments, and rank agreement
    C->>R: accepted descriptor
    R->>R: allocate typed receiver storage
    S->>P: ordered dense tensor leaves
    P->>R: transfer payloads
    R->>R: reconstruct FHElium value
```

The transfer protocol and durable serialization schema have independent versions. Raw `torch.Tensor` has its own transport descriptor kind outside the FHElium value serialization registry.

Control errors must become group-consistent before a rank enters a payload collective. Otherwise, a rank-local exception can leave peers waiting in NCCL or Gloo.

## Whole-value collectives

Whole-value collectives transmit one complete typed object per logical position:

- broadcast supports ciphertexts, plaintexts, compressed plaintexts, and selected key types;
- scatter distributes a source sequence of complete ciphertext values;
- gather and all-gather reconstruct complete values in process-group order.

These are transport operations. They preserve payload bits and value metadata; they do not add ciphertexts, concatenate RNS rows, align depths, or change scale.

Receiver allocation follows descriptor device type. A CUDA-described tensor requires a CUDA rank-local device; CPU-described tensors remain CPU tensors. The transfer layer does not silently change the sender's declared device type.

## Payload storage

Typed value collectives share contiguous payload preparation for P2P, broadcast, and all-gather. A contiguous Tensor already on the transport device is used directly. Other sends pack the logical Tensor contents into contiguous storage. NCCL groups stage CPU payloads on the rank-local CUDA device while preserving the value's declared device placement.

When a receive destination needs staging, the operation waits for communication and copies the result into the original Tensor view. It does not replace the value's `.data`, change its strides, or write outside that view. Writable destinations must not contain overlapping elements. Source-only packing does not mutate the input. Gather and all-gather allocate their returned values as specified by those interfaces.

Ciphertext reduce and all-reduce use the same transfer preparation. Their modular additions still update the original destination view; all-reduce then broadcasts the sum with copy-back where required. Packing and device staging may allocate temporary buffers; they are not performed for every payload. The re-exported raw PyTorch functions retain PyTorch's own storage requirements.

## Limb collectives

`scatter_ciphertext_limbs` takes one source ciphertext and caller-selected `limb_ranges`. The source supplies one nonempty `(start, stop)` interval per process-group rank; other ranks supply `None`. These intervals index stored limb positions and must be consecutive in group-rank order. They may have unequal lengths and may select a consecutive portion of the source.

The interface uses `slice_limbs` to select data and its existing `prime_ids`, then reuses typed-value transport. It does not choose a balancing strategy or establish cryptographic provenance. Source-local results remain storage-sharing views; remote results occupy receive storage. `scatter_ciphertexts` transports an already prepared sequence without performing structural slicing.

`gather_ciphertext_limbs` concatenates intervals in group-rank order. It requires matching depth, scale, domain, basis, residue form, component and batch axes, and adjacent prime intervals. The application supplies rows encoded under compatible parameters and keys, including every row required by the next operation. Gather performs no modular addition; ordinary whole-value gather returns separate values rather than concatenating their limbs.

## Ciphertext reductions

Raw `torch.distributed.ReduceOp.SUM` is incorrect for ciphertext payloads because signed machine-integer addition does not implement per-limb modular addition. `reduce_ciphertext` uses an arbitrary-world-size binomial tree. Each receiver obtains one complete ciphertext into temporary storage and calls its rank-local `engine.add_`:

```mermaid
graph LR
    A[Rank-local ciphertext partials]
    P2P[batch_isend_irecv tree edge]
    TMP[Temporary complete ciphertext]
    ADD[Engine.add_<br/>modular native operation]
    ROOT[Root ciphertext sum]
    BCAST[Payload broadcast]
    ALL[Sum on every rank]

    A --> P2P --> TMP --> ADD --> ROOT
    ROOT --> BCAST --> ALL
```

The tree supports non-power-of-two group sizes, emits `P - 1` ciphertext messages, has `O(log P)` critical-path rounds, and needs at most one incoming ciphertext buffer per active receiver, with additional transport staging when layout or device conversion requires it. `all_reduce_ciphertext` performs that modular reduction, then broadcasts the completed ciphertext payload from the first process-group rank.

These typed reductions are synchronous composite operations. They do not return a `torch.distributed.Work`; introducing useful overlap would require an lifetime model covering both communication and local modular addition.

## Source layout

| Layer | Source |
| --- | --- |
| Process-group initialization and local device | `fhelium/distributed/_state.py` |
| Transfer descriptor and receiver allocation | `fhelium/distributed/_transfer.py` |
| Group/rank validation and tensor staging | `fhelium/distributed/_collective_common.py` |
| Whole-value collectives | `fhelium/distributed/_value_collectives.py` |
| Limb scatter/gather | `fhelium/distributed/_limb_collectives.py` |
| Modular ciphertext reduce/all-reduce | `fhelium/distributed/_ciphertext_reduction.py` |
| Private public-API aggregation | `fhelium/distributed/_typed_collectives.py` |
| Public PyTorch-compatible facade | `fhelium/distributed/__init__.py` |
| Collective and transfer operation definitions | `csrc/compiler/include/fhelium-compiler/Dialect/Dist/IR/DistOps.td`, `csrc/compiler/include/fhelium-compiler/Dialect/Memory/IR/MemoryOps.td` |
| Collective and transfer capture | `fhelium/compile/mlir/_capture.py` |
| Process-group resource binding | `fhelium/backend/distributed/resources.py` |
| Registered collective implementations | `fhelium/backend/distributed/operations.py` |
| Registered Tensor transfer implementation | `fhelium/backend/memory/operations.py` |

## Validation

Distributed implementation changes should cover:

- world size one, two, and a non-power-of-two size where applicable;
- default group and subgroups;
- global versus group-relative rank arguments;
- CPU/Gloo and CUDA/NCCL paths supported by the change;
- descriptor or argument mismatch before payload transfer;
- reconstructed value state and device;
- whole-value, additive, and limb-partition semantics as distinct cases;
- cleanup and timeout diagnostics after a failed collective.

IR-specific behavior coverage additionally checks:

- textual parse/print and dialect catalog registration;
- CKKS lowering and implementation assignment inside known structured regions;
- specialized-to-generic collective lowering;
- CPU/CUDA transfer and pinned-host allocation;
- compiled all-reduce over two ranks and over more than two ranks, with and without `root`;
- Gloo and NCCL operation execution through the selected Backend bindings.

The focused implementation suite starts at `tests/distributed/test_distributed_transfer.py`. Public multi-rank examples and benchmark workers provide workload-level validation after the protocol tests.

## Continue

- [Rank-local SPMD model](../concepts/distributed/spmd-model.md)
- [Communication semantics](../concepts/distributed/communication-semantics.md)
- [Execution buffers and CUDA Graphs](execution-buffers-and-cuda-graphs.md)
- [Eager, Compile, and native execution](engine-native-stack.md)

# Operation registration and implementation selection

An operation is defined in an MLIR dialect, cataloged by its MLIR name, optionally rewritten by a lowering pass, and executed by a Backend implementation registered for that name. These are separate extension points, so a compiled function can keep a whole CKKS operation, lower it to RNS and NTT operations, or run a generated fusion region without changing its mathematical meaning.

## Where is each declaration owned?

| Declaration | Source owner | Identity |
| --- | --- | --- |
| Operation definition, equations, and type inference | `csrc/compiler/include/fhelium-compiler/Dialect/<Name>/IR/`, `csrc/compiler/lib/Dialect/<Name>/IR/` | MLIR operation name |
| Catalog entry: effect and residue structure | `fhelium/ir/_operations.py` (`OPERATIONS`) | MLIR operation name |
| Lowering to RNS and NTT operations | `csrc/compiler/lib/Conversion/CKKSToRNS/CKKSToRNS.cpp` | Source operation |
| `OperationImplementation` | Owning `backend/` family | Operation names and implementation name |
| Built-in assembly | `backend/assembly.py` | Ordered implementation contributions |
| Native schema and registration | `csrc/ops/<family>/` | Torch namespace, schema, and dispatch key |

The [operation index](ir-operation-implementation-index.md) lists each operation with its lowering and implementations.

## Residue structure

An RNS or NTT operation that a code generator may implement inside a fused region registers an `OperationStructure` in its catalog entry. Its operands have roles: `data` residue bundles read at the result's coefficient, prime row, and batch position; `compact` compressed-plaintext rows read through their compression layout; `key` evaluation-key digits; `parameters` and `table` per-row constants and transform tables; and `index` per-coefficient index or sign tables. The result layout states how result extents follow from the data operands: `same`, `select`, `pack`, `key_product`, `component_product`, `transform`, `permute`, or `reduce_rows`. `body` gives every result component as a scalar expression of operand components modulo the row's prime: `add`, `subtract`, `add_lazy`, `negate`, Montgomery `multiply`, `to_montgomery`, and `from_montgomery`; `reduction` declares an ordered accumulation axis.

The structures derive from the access patterns of `csrc/include/fhelium/access.h`, which `fhelium-fuse-rns` and the fusion plan read to decide which operations a region may contain; the Triton generator emits the `same`, `select`, `pack`, `key_product`, `transform` and `permute` layouts, the last through at most the capability's number of index tables. Operations whose layout is `reduce_rows`, such as ModDown and rescale, execute by their own implementations. An operation without a structure is never fused.

## What does a Backend implementation expose?

`backend/implementation.py` defines the execution protocol. An implementation declares `name`, the MLIR operation names it implements (`operations`), and `supports_in_place`. Its `resource_requirements(invocation)` lists genuine non-Tensor handles. `lower(invocation, inputs, resources, builder, /)` returns the Tensor results of one call written as ordinary PyTorch operator calls on the inputs.

Lowering runs once per operand layout. The inputs are placeholder Tensors with the sizes, strides, dtype and device of the runtime operands, and `builder` (`backend/lowering.py`) records every operator call that reads them as an operation of the MLIR `exec` dialect: `exec.call_op` for operators, `exec.alloc`, `exec.view`, `exec.copy` and `exec.zero` for storage, and `exec.launch` for generated kernels. Operator calls whose Tensor inputs are all link-time constants run during lowering, and their results become constants of the schedule. Each value written during execution is an input, a result, or allocated storage; mutable state such as a random stream is supplied by `builder.state(resource, field)`. Host code that cannot be expressed as operator calls runs through `builder.python_call`. Computation that depends only on attributes and layouts, such as kernel plans and index tables, therefore happens once, and the recorded calls form the host schedule that executes on every call.

`OperationInvocation` contains the operation name, operand and result counts, operation attributes, the prime ids, bases, and component counts of the operands, the prime ids of the results, and whether the call may write its first operand (`in_place`). Eager constructs it from a method call; linking constructs it from the operation and its types.

`FusionImplementation` adds `match_fusion(region)`, which reports whether it supports the dtype and device of a `FusedRegion`, `prepare_region(region)`, which returns the implementation that lowers the region's `fhelium_rns.fused` call, and `device_types`, the Torch device types of the region Tensors that its generated code reads. `default_lowering` includes `fhelium-fuse-rns` only when a registered fusion implementation lists the device type of a Ciphertext argument; a region that no implementation accepts, for example in a caller pipeline that contains the pass on another device, links its operations one by one. An implementation that sets `requires_request = True` is selected only when an operation names it or a fusion region requests it.

Numerical algorithms live beside their implementations. `backend/assembly.py` constructs the registry from their contributions. Table construction belongs to the corresponding RNS, NTT, or CKKS numerical owner.

## How does registry resolution work?

`OperationImplementationRegistry` indexes contributed implementations by operation name and implementation name and rejects duplicate identities. `available(name)` lists the implementation names of an operation in declaration order. `resolve(name, requested=None)` returns the requested implementation, which must exist, or, without a request, the only implementation that does not set `requires_request`; an ambiguous default is an error. `with_implementations(implementations, catalog=None)` returns the registry extended by further contributions and, for new operations, catalog entries.

In a compiled function, an operation's `implementation` attribute is the request. A Python pass can set it on lowered operations; capture sets it where the Eager call selected an implementation, for example `sum_plaintext_products(..., implementation=...)`. Fusion regions carry the name of their fusion implementation. A selected implementation's failure is reported rather than retried through another implementation. `fc.compile(..., backend=OperationBackend(registry))` links with a caller-supplied registry.

```python
from fhelium.backend import OperationBackend

registry = OperationBackend().registry
registry.available("fhelium_rns.montgomery_weighted_sum")
# ('native-montgomery-weighted-sum', 'triton-montgomery-weighted-sum')
```

## How is whole execution distinguished from lowering?

A whole key-switch implementation invokes the shared RNS algorithms internally. `fhelium-lower-ckks-to-rns` exposes the same relation as digit ModUp, NTT, key products, accumulation, and ModDown operations, which gives fusion and scheduling access to its parts. The pass option `key-switches` chooses between the two forms; other CKKS arithmetic is always lowered, and operations without a lowering, such as encoding and encryption, run through their whole implementations.

## How are NTT choices expressed?

NTT operations specify direction, normalization, and input and output residue forms. The transform schedule and its tables come from the `NttContext` of the device resources, which `Engine(ntt_backend=...)` selects. Native algorithm families include indexed radix-2, compact radix-2, and fixed radix. Algorithm and table layout, schedule parameters, and Backend implementation identity are related but distinct choices.

[Materials and preparation functions](materials-and-preparation.md) describes material operands. [RNS and NTT](rns-and-ntt.md) describes transform layouts and arithmetic invariants.

## Where does native device dispatch occur?

A registered Backend implementation can compose several generated wrappers under `native/wrapper/`. Each wrapper invokes a `torch.ops.fhelium_*` schema. Backend-neutral C++ defines that schema; CPU and CUDA translation units attach kernels with `TORCH_LIBRARY_IMPL`. Torch selects the device registration from Tensor dispatch keys.

An implementation name therefore identifies a numerical execution mechanism, while Torch's dispatch key selects a native device implementation of a schema. The [architecture overview](engine-native-stack.md) traces this shared native path and ABI loading.

## Adding an extension

For a new operation, define it in its dialect with its equations and type inference, add its catalog entry with its effect and, for residue operations, its structure, and add its capture handler when Eager dispatch alone does not record it. For a lowering, extend `fhelium-lower-ckks-to-rns` and preserve external uses, supplied operands, and value state. For an implementation, contribute the execution object through its owning assembly and state numerical Tensor and non-Tensor requirements separately.

Validate the implemented behavior and selection outcome for the supported layouts and devices. Native schema changes additionally require wrapper regeneration and ABI-aware validation described in [native operator workflow](native-operator-workflow.md). A task-oriented example is provided by [select an operation implementation](../how-to/select-operation-implementation.md).

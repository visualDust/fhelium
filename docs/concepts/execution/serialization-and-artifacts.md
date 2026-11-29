# Persistence and artifacts

Persistence records a value or computation so it can be reconstructed in another execution. FHElium has three stored forms: a *value file* holds one typed value as metadata and Tensor payloads; a *compiled artifact* holds the planned execution of a compiled callable; and a *value store* catalogs value files under logical names with generation identities. All three use one container layout, a safetensors file whose metadata names its format.

| Form | Contents | Reconstructed as | Keys |
| --- | --- | --- | --- |
| Value file | Type, value metadata, Tensor payloads | A live value on a chosen device | A key file holds one key |
| Compiled artifact | Runner schedules, kernel images, constants, table recipes, embedded materials, call signatures | A callable that runs without capture or linking | Recorded by role and layout, bound by the loading process |
| Value store entry | One value file under a logical name | The stored value, checked against its generation | As in the stored value |

## Direct value files

Top-level public functions are:

```python
import fhelium as fh

fh.save_value(value, path)
metadata = fh.inspect_value(path)
restored = fh.load_value(
    path,
    expected_type=type(value),
    device="cuda:0",
)
```

One versioned safetensors value file contains:

- concrete value type and schema version;
- non-tensor value metadata;
- named tensor payloads;
- enough information to reconstruct the typed value.

Key files retain the actual ordered `prime_ids`, `digit_prime_ids` and operation specialization together with the key Tensor. Loading reconstructs the stored digit planes and physical rows. Applications preserve the `CkksConfig` association and secret relations beside the file, then assemble loaded evaluation keys into their shared inventory. Inventory selection uses those restored facts for the consuming operation.

```mermaid
graph LR
    V[Plaintext / Ciphertext / key]
    E[value envelope<br/>type + metadata + tensors]
    F[one versioned safetensors file]
    I[inspect metadata]
    R[reconstructed value]
    V --> E --> F
    F --> I
    F --> R
```

`ValueEnvelope` is the internal structural representation shared by signatures and serialization. Most users should prefer the public file functions.

## Inspection without full materialization

`inspect_value(...)` allows a caller to examine type, stored metadata, and payload description before allocating all tensors on a target device. This is useful for:

- admission and compatibility checks;
- debugging stale files or unexpected stored state;
- inventory tools;
- deciding whether a value may be installed into an engine.

Loading allocates the reconstructed value on the selected device. The stored arithmetic state determines how subsequent operations interpret its Tensor data.

## Compiled artifacts

A compiled artifact stores, for each exported call signature, the specialization's exec schedule planned without and with CUDA Graph segments, the kernel images it launches for one or more GPU architectures, its link-time constants, the argument structure and conditions that select it, and the value type and metadata of its results. It records the identity of the producing native library and Triton version, and a loader with a different identity rejects it. Each material of the schedules has a binding:

| Binding | Supplied by |
| --- | --- |
| `caller` | The loading process: evaluation keys, matched by role and prime and digit layout, and one random rounding stream per device for plaintext encoding and real-scalar arithmetic in the schedules, derived from a load seed as an Engine derives it from `rng_seed`, or from the operating system. |
| `built` | Builder calls stored in the artifact, run once at load on fresh Backend resources: NTT, RNS, and key-switching tables. |
| `embedded` | Tensors stored in the file: the prepared materials computed by a preparation function that reads only materials of the function, the other non-key materials the entry reads, and tables that builder calls do not reproduce. |
| `prepare` | The outputs of the signature's per-call preparation entry, computed from Tensors of the call arguments. |

When the preparation function reads a material located in the call arguments, such as a weight or mask Tensor that the function encodes, the artifact stores that function as the per-call preparation entry of the signature. The entry reads the caller's Tensors and the embedded materials and writes the `prepare` materials; the loaded callable runs it before a call when one of the Tensors it reads was replaced or modified since its last run. Its encoding advances the artifact's rounding stream, so with a load seed it draws the stream that an Engine with that `rng_seed` draws on the device. A material located in the call arguments that the schedule itself reads is embedded, and the loaded callable binds the corresponding argument of each call in its place; `LoadedFunction.bind` replaces other embedded materials.

An artifact therefore depends neither on the source of the compiled function nor on the compiler; it contains no key data and may contain application weights and encoded plaintexts. Export compiles the example calls without running them, so the example calls may read keys declared by role and layout without key data; compact keys are rejected.

The persistent compile cache stores each specialization in the same container format, with the MLIR bytecode of its pipelined module beside it. A cache entry records the locations of its materials instead of their contents, so a hit binds the current materials of the source and reruns the preparation function on them.

## Deployment-managed persistence policy

Direct serialization defines one value file. Deployment infrastructure supplies tenant or model namespaces, directory policy, remote object storage, encryption and KMS integration, cache admission/prefetch/eviction, and engine or process-group placement. These policies remain independent of the value format.

## `ValueStore` as a local repository

`ValueStore` is a local repository for named typed values. A SQLite catalog owns each logical name's current generation and transactional metadata, while store-controlled immutable safetensors files hold the tensor payloads produced by the serialization layer.

A put operation publishes one value under a logical name and returns a `StoredValueRef`. A get operation resolves that name or reference and reconstructs the value. The returned object owns live data; the reference is a Tensor-free identity for the published generation.

```mermaid
graph LR
    VALUE[typed value]
    PUT[ValueStore.put logical name]
    OBJECT[immutable UUID object<br/>payload.safetensors]
    CATALOG[SQLite catalog<br/>name → current generation]
    REF[tensor-free StoredValueRef<br/>store + name + generation]
    VALUE --> PUT
    PUT --> OBJECT
    PUT --> CATALOG
    CATALOG --> OBJECT
    CATALOG --> REF
```

The value store adds local policy features such as:

- normalized logical names and collections;
- one current generation per logical name;
- immutable generation IDs and store identity;
- stale-reference rejection;
- catalog and payload-header cross-validation;
- payload checksums;
- transactional current-generation replacement;
- put, get, list, inspect, and delete operations;
- sensitivity metadata.

A `StoredValueRef` identifies the checked current generation without materializing large tensors. Overwriting the same name publishes a new generation and makes every older reference for that name stale. The store does not retain those references as loadable version history.

Publication writes the complete payload before committing the catalog entry. An interrupted write can leave an unreferenced object for recovery to remove; a published generation refers to a completed payload. Replacing a name commits its new generation before reclaiming the old object.

## Value identity versus logical identity

The model distinguishes value identity from the logical identity of a stored generation:

```mermaid
flowchart LR
    VALUE_ID["value identity"]
    VALUE_FIELDS["type, stored state, tensor payload"]
    LOGICAL["logical identity"]
    LOGICAL_FIELDS["store ID, name, current generation, checksum, policy metadata"]
    VALUE_ID --> VALUE_FIELDS
    LOGICAL --> LOGICAL_FIELDS
```

The same typed value format can therefore be used directly by a research script or through a namespaced store without changing `Ciphertext` or key types.

## Sensitive stored data

Value files and compiled artifacts store unencrypted data. Typed secret-key serialization requires `allow_secret=True`. An artifact embeds the Tensors and plaintexts its function reads, so the exported function determines which application data the file contains. Storage encryption remains a deployment responsibility.

A stored value's `sensitivity="secret"` label provides descriptive classification metadata. The payload SHA-256 detects accidental corruption. Production deployments supply authenticated integrity and:

- encrypted storage and transport;
- KMS/credential lifecycle;
- filesystem and service access-control lists (ACLs);
- audit logging;
- backup and deletion policy.

## Memory and lifetime after saving

Serialization leaves the original value and its placement unchanged. If a CUDA value remains referenced, its allocation remains live after a file is written. PyTorch's allocator may also keep freed memory reserved after live references disappear.

The relevant memory quantities are:

```text
live tensor bytes
PyTorch allocated bytes
PyTorch reserved bytes
physical free device memory
```

File operations return application-owned values. Managed residency transitions operate on manager handles and materializations.

## Persistence and lifetime mechanisms

| Property | Mechanism |
| --- | --- |
| Save/load one known path | `save_value` / `load_value` |
| Inspect value metadata before loading | `inspect_value` |
| Run a compiled callable in another process | `fhelium.compile.export` / `fhelium.compile.load` |
| Local logical names, checked generations, collections, checksums | `ValueStore` |
| Local pageable/pinned/CUDA materializations, lifetimes, and optional admission budgets | `ResidencyManager` |

## Related concepts

- [Residency lifetimes](residency-lifetimes.md)
- [Ownership and runtime responsibilities](../architecture/ownership-and-responsibilities.md)

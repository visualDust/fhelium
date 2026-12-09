# Value signatures and reusable buffers

Repeated execution copies new values into retained storage. A device-independent value signature defines the structure and arithmetic metadata that must match for that copy to preserve the meaning of the destination value.

## Copy compatibility

`ValueTreeSignature` supports tensors, FHElium values, and nested `list`/`tuple`/`dict` structures. It records:

- Python container structure and dictionary keys;
- tensor shape, stride, dtype, layout, and `requires_grad`;
- concrete FHElium value type and schema version;
- scale, prime IDs, polynomial domain, modulus basis, and residue representation;
- key specialization such as a rotation step.

Signatures compare device-independent value metadata and Tensor topology, so compatible CPU and CUDA sources can feed the same buffer. The buffer records target placement. Applications separately validate CKKS parameter provenance and ciphertext/key relations that are absent from the value fields.

```mermaid
flowchart LR
    SRC[source value tree]
    SIG[ValueTreeSignature]
    V{whole tree matches?}
    COPY[copy tensor leaves]
    ERR[fail before first copy]
    SRC --> SIG --> V
    V -->|yes| COPY
    V -->|no| ERR
```

Validation completes for the entire tree before any leaf is copied. A mismatch therefore cannot leave half of a reusable input tree updated and half stale.

## Buffer compatibility and callable specialization

A buffer signature describes the value tree that fits one fixed allocation. A callable specialization of `fc.compile` describes the call conditions under which a compiled schedule is reused; a call selects the specialization whose conditions it meets and compiles a new one otherwise. These conditions can include device placement and static scalar arguments as well as Tensor metadata. A CPU source may be copied into an existing CUDA buffer when its buffer signature matches; a compiled callable receiving that CPU value directly may require a different specialization. A function loaded with `fc.load` is one fixed program: it was compiled for the input states of its example call, which `LoadedFunction.states` reports, and a call passes the argument payloads to that program without reading or matching their CKKS state.

Both mechanisms keep numerical contents separate from structural compatibility. Replacing input data can reuse a buffer or a specialization when the corresponding conditions remain satisfied. A compiled call reads its arguments where they lie, so a value in a reusable buffer is read in place. [Compile pipeline](../compile-pipeline.md) describes how specializations are prepared and retained.

## `ReusableValueBuffer`

A reusable buffer owns:

```text
one tree structure
+ one target device
+ stable tensor storage addresses
+ copy ordering
```

It can be created from a representative value tree and reused for eager streaming, as the argument storage of compiled calls, or for manual CUDA Graph input staging. A `DoubleBuffer` keeps two or more such buffers and fills them in turn on a transfer stream, so that the copy of the next value overlaps the computation that reads the current one; each fill waits for the work already issued on the current stream, which includes the readers of the buffer's previous value.

```mermaid
classDiagram
    class ReusableValueBuffer {
      signature
      device
      nbytes
      value
      copy_from(source, stream, events)
      wait_for(...)
      close()
    }
    class CopyHandle {
      event
      bytes_copied
      done()
      wait_on(stream)
      synchronize()
    }
    ReusableValueBuffer --> CopyHandle : copy_from
```

The buffer's `.value` object owns the stable target tensors. The source object may be on CPU, pinned host memory, or another compatible device, subject to PyTorch copy semantics.

## Copy ordering and source lifetime

```mermaid
sequenceDiagram
    participant App
    participant Transfer as transfer stream
    participant Buffer
    participant Compute as compute stream

    App->>Buffer: copy_from(source, stream=Transfer)
    Buffer->>Buffer: validate the complete signature
    Buffer->>Transfer: enqueue leaf copies
    Buffer-->>App: CopyHandle(event, retained source)
    App->>Compute: handle.wait_on(Compute)
    Compute->>Buffer: read buffer.value
    App->>App: record reader-complete event
    App->>Buffer: next write waits for reader event
```

`CopyHandle` retains source storage until the enqueued copy has completed. It also provides two different kinds of waiting:

- `wait_on(stream)` inserts a device-side dependency without blocking the CPU;
- `synchronize()` blocks the host and should be reserved for code that truly requires host-visible completion.

## The writer cannot infer arbitrary readers

A buffer can serialize its own writes, but it cannot know when an arbitrary consumer kernel has finished reading the previous contents. The application must record reader completion and pass the relevant event before overwriting the buffer.

This is the central lifetime rule:

> Stable address does not imply exclusive or completed use.

## Double-buffered streaming

Two fixed CUDA buffers can stream a large set of operation-ready weights:

```mermaid
flowchart LR
    C0[compute tile 0 on A]
    H1[copy tile 1 to B]
    C1[compute tile 1 on B]
    H2[copy tile 2 to A]
    C2[compute tile 2 on A]
    C0 --> C1 --> C2
    H1 --> C1
    C0 --> H2 --> C2
```

The CUDA footprint becomes proportional to the active window rather than all weights:

$$
O(\text{all tiles}) \rightarrow O(2\times\text{tile size}).
$$

The trade-off is host-to-device (H2D) bandwidth, event coordination, and possible loss of compute/transfer overlap when sources are not pinned or the workload is too small.

## Buffer requirements and synchronization

A `ReusableValueBuffer` owns fixed destination storage for one value signature. The application supplies the tile sequence and copy/consumer streams. `CopyHandle` and consumer-complete events order writes against readers, while signature validation protects CKKS state compatibility. Size the active window from measured tile storage, allocator usage, and operation peaks.

## Compatibility and lifetime invariants

Copy compatibility includes prime IDs, scale, and key specialization as well as Tensor structure. Asynchronous transfer requires suitable source storage and retained source lifetime. Buffer reuse requires preceding consumers to finish before overwrite, and closing the owner requires all uses of its storage to have completed. These conditions jointly define safe reuse of one fixed allocation.

## Related concepts

- [Compiled execution](compiled-execution.md)
- [Residency lifetimes](residency-lifetimes.md)

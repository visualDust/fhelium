# Built-in passes

The built-in passes transform a captured function from the `fhelium_logical` and `fhelium_ckks` operations that capture records into the `fhelium_rns` and `fhelium_ntt` operations that linking binds to Backend implementations. `fc.compile` runs them in three stages. The CKKS pipeline, `default_pipeline()` in `fhelium/compile/mlir/_pipeline.py` or the caller's `pipeline=`, assigns unassigned prime bases and scales, places relinearization, rescaling and alignment for logical operations, and lowers those operations to CKKS operations. `fhelium-outline-preparation` then moves the ciphertext-independent work into a preparation function, which the reference interpreter executes at the CKKS level. The lowering stage, `default_lowering(call, registry)` in `fhelium/compile/mlir/_compile.py` or the caller's `lowering=`, restructures sums and rotations on the entry and its callees, lowers CKKS operations to RNS and NTT operations, and groups residue arithmetic into generated-kernel regions.

```mermaid
flowchart TB
    CAP[capture] --> CKKS
    subgraph CKKS[CKKS pipeline]
        direction LR
        ASSIGN[assign bases and scales<br/>canonicalize] --> MANAGE[factor rotations<br/>place management<br/>lower logical to CKKS] --> CLEAN[sink mod_switch<br/>canonicalize, fhelium-cse] --> KEYS[select key layouts]
    end
    CKKS --> OUT[outline preparation]
    OUT --> PREP[execute preparation]
    OUT --> LOW
    subgraph LOW[lowering stage]
        direction LR
        RESTRUCT[recover sums<br/>group plaintexts<br/>hoist rotations] --> RNS[lower CKKS to RNS<br/>fhelium-cse] --> FUSE[fuse RNS]
    end
    LOW --> LINK[link]
```

## Pass table

The column *Changes residues* gives the entry of `CHANGES_NUMERICS` in `_pipeline.py`, which `changes_numerics(entry)` and `Pipeline.numerics()` report: whether the pass can change ciphertext residues relative to its input program executed as written, with operators on managed values following the lazy rule. A pass marked *yes* keeps the decoded result within the error bound of the operations it replaces. `canonicalize` is an MLIR built-in pass and `fhelium-cse` runs MLIR's `cse`; the other passes are defined by FHElium and have their own pages.

| Pass | Stage | Effect | Default | Changes residues |
| --- | --- | --- | --- | --- |
| [`fhelium-assign-ckks-bases`](assign-ckks-bases.md) | CKKS pipeline: state assignment | Gives arguments of unassigned basis `entry-basis`, aligns additive and multiplicative joins of different chain bases with `mod_switch`, and places unplaced encodings on their consumer's basis | Yes; `entry-basis` only with `default_pipeline(entry_basis=...)` | No |
| [`fhelium-assign-ckks-scales`](assign-ckks-scales.md) | CKKS pipeline: state assignment | Assigns actual scales to values whose scale is unassigned and rejects joins of different assigned scales | Yes | No |
| `canonicalize` (MLIR built-in) | CKKS pipeline: state assignment and cleanup | Applies the dialect folders: $-(-x)$, integer products by 1 and integer chains, rolls by multiples of the slot count, identity `mod_switch` and `reinterpret_scale`; erases unused operations without random-stream effects | Yes, twice | No |
| [`fhelium-factor-rotations`](factor-rotations.md) | CKKS pipeline: logical management | Rewrites $\mathrm{roll}(x,k) \pm \mathrm{roll}(y,k)$ as $\mathrm{roll}(x \pm y,k)$ | Yes; written `rotate` only with `placement="all"` | Yes |
| [`fhelium-place-ckks-management`](place-ckks-management.md) | CKKS pipeline: logical management | Inserts relinearization, rescale and join alignment for logical operations by the lazy rule | Yes; written operations only with `placement="all"` | No; yes with `explicit=true` |
| [`fhelium-lower-logical-to-ckks`](lower-logical-to-ckks.md) | CKKS pipeline: logical management | Lowers each placed `fhelium_logical` operation to `fhelium_ckks` operations | Yes | No |
| [`fhelium-sink-mod-switch`](sink-mod-switch.md) | CKKS pipeline: cleanup | Moves row-selecting `mod_switch` operations above single-use additions, subtractions, negations and integer products | Yes | No |
| `fhelium-cse` (MLIR `cse`) | CKKS pipeline: cleanup; lowering stage: RNS lowering | Merges operations with equal operands, attributes and result types; after RNS lowering it also merges equal RNS operations and table values. The kept operation's location fuses the locations of the operations it replaces | Yes, twice | No |
| [`fhelium-select-key-layouts`](select-key-layouts.md) | CKKS pipeline: key selection | Chooses admitted layouts and conversions by estimated time and memory | Yes | Yes |
| [`fhelium-outline-preparation`](outline-preparation.md) | Preparation outlining | Moves the slice that depends only on materials and constants into `@<function>_prepare` and reads its results as `prepared_<i>` materials | Always, after the CKKS pipeline | No |
| [`fhelium-recover-structured-sums`](recover-structured-sums.md) | Lowering stage: CKKS restructuring | Turns addition trees of plaintext products into `sum_plaintext_products` and of rotations into `rotation_sum` | Yes; omitted when capture recorded no term-wise sums | Yes |
| [`fhelium-group-plaintext-operands`](group-plaintext-operands.md) | Lowering stage: CKKS restructuring | Gives the plaintexts of each weighted sum as one stacked value or one address-table material | Yes; omitted when capture recorded neither term-wise sums nor a weighted sum of several plaintexts | No |
| [`fhelium-hoist-rotations`](hoist-rotations.md) | Lowering stage: CKKS restructuring | Groups rotations of one ciphertext into `rotate_many` operations that share one key-switch decomposition | Yes; `residue-bytes` and `memory-limit` from the Ciphertext arguments | Yes |
| [`fhelium-lower-ckks-to-rns`](lower-ckks-to-rns.md) | Lowering stage: RNS lowering | Lowers CKKS arithmetic, representation transitions and key switches to `fhelium_rns` and `fhelium_ntt` operations over table values | Yes, with `key-switches=true` | No |
| [`fhelium-fuse-rns`](fuse-rns.md) | Lowering stage: fusion | Groups RNS and NTT operations along dataflow into `fhelium_rns.fused` regions for generated kernels within a Montgomery-site limit | When the registry has a fusion implementation for the arguments' device type; the built-in registry fuses on CUDA | No |

## Steps between passes

`fc.compile` runs three Python steps between the stages. At key selection and after preparation outlining, `_bind_keys` binds the key materials that placement introduced (`relinearization_key`, `conjugation_key`, `rotation_key_<step>`) to keys of `engine.keys` selected for the argument device. `_prepared_materials` then runs the preparation function through the reference interpreter and binds its results to the `prepared_<i>` symbols. The lowering stage runs on the module with the preparation function detached; `_lower` removes `fhelium-recover-structured-sums` and `fhelium-group-plaintext-operands` from it as stated in the table. After lowering, `check_key_coverage` verifies that each key layout covers the Q rows of every basis on which the lowered program uses it. [Compose a pass pipeline](../../how-to/compose-pass-pipeline.md) shows how to replace either stage, [Dialects, capture, and passes](../ir-capture-and-passes.md) describes the pass protocol, and [Extending the compiler](../ir-capture-and-passes.md#extending-the-compiler) describes writing a pass in Python or C++ and comparing residues with and without it.

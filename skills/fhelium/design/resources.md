# Preparation and resource placement

## Estimate what occupies memory

Separate encrypted activations, encoded plaintext weights, evaluation keys, execution workspace, Graph storage, and transfer buffers. For `q` active prime rows, ring dimension `N`, and residue width `w` bytes, a two-component ciphertext occupies approximately `2*q*N*w` payload bytes. A dense plaintext uses `q*N*w`; a period-`p` compressed plaintext uses `q*2*p*w`. Metadata and allocator reservation add to these payload estimates.

With `N=65536`, `q=20`, and int32 residues, a ciphertext payload is 10 MiB, a dense plaintext 5 MiB, and a period-256 plaintext 40 KiB. A thousand such compressed diagonals still consume about 39 MiB. Multiply by layer count, maps, and distinct consuming bases before deciding that all weights should remain on the GPU.

An expanded key-switch key has approximately `2*digits*(Q_rows+P_rows)*N*w` payload bytes; actual layouts come from the parameters and source basis. Count distinct rotation steps and the levels where they are needed. `engine.keys` can hold multiple layouts for one role; select the set needed by the prepared program.

## Choose when to encode

Prepare reused constants once with `linear.prepare`, `polynomial.prepare`, `bootstrap.prepare`, or direct encoding on the consuming basis. This moves repeated encoding out of the inference path and fixes the prepared material's scale. Prepared algorithms are specialized to an input state; changing that state may require another prepared set.

Pre-encoding is attractive when host memory can hold the RNS plaintexts and inference repeatedly uses the same model. Llama 3.2 stores prepared prefill/decode weights in pinned host memory and alternates two GPU buffers. Llama 3 8B prefill instead streams int8 weight frames and reconstructs/encodes diagonals online; its decode path pre-encodes. The two phases of one model therefore settle the memory–encoding tradeoff differently.

If encoding stays online, include it in inference timing and keep fixed gather plans and masks shared across layers. Quantization changes the model's numerical reference as well as its weight storage; compare the original model and quantized model separately.

## Choose where materials live

Resident GPU weights avoid transfers when their footprint fits alongside keys and workspace. Pinned-host streaming supports larger models. `fhelium.runtime.DoubleBuffer` and `ReusableValueBuffer` provide reusable storage; `pin_value_tree` prepares a persistent host tree; `ResidencyManager` manages placement under budgets between compiled calls.

With two buffers, prefetch layer `i+1` while layer `i` runs. Record a compute-completion event before reusing a buffer and make the copy stream wait for it. Ideal per-layer time approaches `max(transfer, compute)` after startup; measure the actual overlap, since encoding, bandwidth contention, and layer imbalance can leave either side idle. A larger window is useful only when its added memory hides a real scheduling gap.

Stable buffer views also bound Graph variants. Copy changed weights and masks into their existing payloads with `copy_`; constructing a new allocation for every layer or request changes the addresses used by capture. Direct compiled execution is a practical choice for streamed stages whose material lifetime makes Graph reuse expensive, while small activation/bootstrap programs can still replay Graphs.

## Provision keys for the computation

`linear.plan(transform).required_rotation_offsets(transform)` lists linear-map steps, `compiled.required_keys(*args)` describes a compiled call's requirements, and a bootstrap plan carries its own requirements. Create them from the client's secret key during preparation, transfer the evaluation keys, and supply them to the server. Deployment must keep automatic key generation disabled.

Keys must reside on the device that consumes them; use `.to(device)` or choose `allow_automatic_key_replication=True` when replication is appropriate. Compact keys reduce stored payload by generating one component from its seed, while expanded keys avoid that generation during consumption. Include expansion and transfer cost when comparing the forms. See [performance](../references/performance.md) for measurement and [compile/deploy](../references/compile-deploy.md) for artifact key binding.

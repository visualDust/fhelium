# Packing tensors into slots

## Choose an index equation

Packing assigns each logical element to a ciphertext and a slot. Write both functions before implementing rotations, and write the inverse used after decryption. A rotation by `k` follows `torch.roll`: output slot `s` reads input slot `(s-k) mod S`, where `S` is the slot count. Use a plaintext simulation of the same masks and rolls to verify the mapping.

Choose the contiguous axis from the operations that dominate the application. For attention prefill, slot `W*t + lane` holds token `t` and one feature lane; token shifts use multiples of `W`, while feature mixing uses within-token offsets. With `S=32768`, `T=128`, and `W=256`, `T*W=S`. A width-768 residual uses `ceil(768/256)=3` ciphertexts, while a width-3072 FFN uses 12. Count scores and expanded activations too: the narrow input can conceal a much wider intermediate.

Power-of-two padded extents often make cyclic rotations and reductions convenient. For a token-major layout, choose padded `T` and `W` with `T*W=S`; mask invalid lanes and prevent a feature rotation from leaking into an adjacent token. Zero padding changes the physical shape but need not change the logical model. CNN and graph-temporal layouts may instead retain a physical plane and use gaps or permutations to compact stride-two outputs.

## Use spare slots purposefully

A single-token vector can replicate or interleave its features across spare slots to process several diagonal terms in parallel. In Llama 3.2 decode, hidden feature `k` starts at slot `16*k` for a 2048-wide vector; its linear maps fill the intervening 16 lanes with rotated copies and reduce them after accumulation. Llama 3 8B uses stride 8 for width 4096. Replication adds expansion/reduction rotations but can reduce the number of diagonal products. It is especially useful when there is little token parallelism.

Distinguish repeated data from zero padding. Repetition creates periodic plaintext diagonals and can enable sparse-slot bootstrap. A sparse bootstrap requires the message period its plan assumes; a partially filled vector of unrelated values does not acquire that period from its unused slots.

## Fold layout changes into existing maps

A linear map can choose its output lane order through its diagonal coefficients. BERT's QKV maps directly produce head-wise lanes, and Llama's QKV maps repeat KV heads for grouped-query attention. When the new order uses the same scheduled offsets, this adds no separate permutation rotations. Inspect the resulting diagonal set: a permutation that changes the required offsets can change the map's cost.

The same principle applies to CNN stride and graph-temporal downsampling. The ST-GCN frame permutation places stride-two outputs in half of each source plane, and temporal-convolution masks combine compaction and channel reassignment. Compare the whole producer–consumer pair rather than optimizing a layout conversion in isolation.

## Pair real values in complex slots

Two real outputs can share `a + i*b`. For a real input, complex diagonals `d_a + i*d_b` produce both linear outputs with one set of plaintext products. Llama pairs Q/K coordinates for RoPE, where multiplication by `exp(i*theta)` implements the coordinate rotation. Two real messages can also share one complex bootstrap and be separated afterward.

Account for conjugation and splitting: `a=(z+conj(z))/2`, `b=(z-conj(z))/(2i)`. Elementwise nonlinearities on the separate real signals require a suitable split or a construction that preserves their meaning; arbitrary complex multiplication mixes them. Include these costs when deciding whether pairing wins.

## Estimate the consequences

For each layout, record useful slots, ciphertext count, distinct rotation steps, total rotations, and the count entering each bootstrap. With one dense cyclic width-256 map, direct evaluation uses up to 255 nonzero rotations; BSGS with baby step 16 uses up to 15 baby and 15 giant rotations, retaining 256 diagonal products. Shared baby rotations reduce the cost further across multiple outputs. Real token-block maps also need wrap masks and may have signed offset groups, so obtain the implemented step set from the plan.

FHElium tools: `linear.LinearTransform`, `linear.plan(...).required_rotation_offsets(...)`, `engine.rotate_many_by_steps`, `engine.sum_rotations`, `engine.prepare_compressed_plaintext`, and `bootstrap.plan(..., slots=period)`. See [linear layers](linear.md), [levels](levels.md), and the [application studies](applications.md).

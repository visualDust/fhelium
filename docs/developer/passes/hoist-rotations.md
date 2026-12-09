# `fhelium-hoist-rotations`

`fhelium-hoist-rotations` groups nonzero rotations of one ciphertext into `rotate_many` operations with `use_hoisting`, whose rotations share one key-switch decomposition of the source. Result $i$ of a `rotate_many` equals the `rotate` by `steps[i]` with `keys[i]`. The pass chooses the group size from the estimated time and workspace of each size, subject to the live ciphertext memory budget.

## Why it is needed

A rotation of $(c_0, c_1)$ by step $s$ applies the automorphism $\tau_s$ and key-switches $\tau_s(c_1)$: it decomposes $c_1$ into $D$ digits, extends each digit from Q to QP (ModUp), transforms it to the NTT domain, multiplies it with the key digits, and divides by $P$ (ModDown). Rotations of one source by $n$ different steps repeat the decomposition, ModUp and transforms $n$ times. Hoisting performs them once on $c_1$ and applies each automorphism to the lifted digits, so only the key products, ModDown and output work remain per rotation. Baby-step rotations of matrix–vector products and rotation trees of slot sums produce such sets of rotations of one source. Without the pass, each rotation repeats the shared work.

## Transformation rules

- Eligible rotation: a `rotate` with nonzero step whose source is a coefficient-domain Q ciphertext with standard residues and whose key type declares its prime rows.
- Candidates: eligible rotations with the same source value, key type (prime and digit layout) and attributes other than `step` form a candidate set. A rotation joins the first group of its set for which a placement exists, otherwise it starts a new group.
- Placement: a group is placed before the earliest use of any of its results. Every operand defined by an operation with operands must precede that position; key definitions without operands, such as `material`, move ahead of it.
- Size: groups with at least two rotations are split into chunks of the selected size, and each chunk of at least two rotations becomes one `rotate_many` with the steps and keys of the chunk, the attributes of its first rotation and `use_hoisting=true`. A chunk of one rotation stays a `rotate`.

Rotations with different sources, key layouts or options, rotations by 0, NTT-domain sources, QP sources, and keys without declared rows are unchanged.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/CKKS/Transforms/HoistRotations.cpp`. With `max-group-size=0`, the candidate sizes are 1, the powers of two below the longest group and the longest group. For size $g$, a group of $n$ rotations costs $\lfloor n/g \rfloor$ chunks of $g$ rotations and one chunk of the remainder. The cost of a chunk of one rotation is the estimated time of the `rotate` and that of a larger chunk the estimated time of its `rotate_many`, each in the operations that it executes: the `rotate` as expanded by [`fhelium-lower-ckks-to-rns`](lower-ckks-to-rns.md) and the `rotate_many` as the hoisted Backend implementation. The pass minimizes the summed time of all groups plus their maximum workspace bytes multiplied by the module's `fhelium.strategy.memory_price`; one size applies to all groups of a block. The estimates come from the cost provider that callable compilation registers ([Operation work](select-key-layouts.md#operation-work)). Without a provider, the pass uses the largest size that fits. A positive `max-group-size` sets the size.

With `memory-limit`, the pass computes the live bytes of the block's ciphertexts at each operation with a difference array (arguments and operand-free definitions are counted as resident), and binary-searches the largest size at most the traffic size for which the live bytes stay within the limit with every chunk placed. A placed chunk adds its workspace at the placement, the ModUp of every key digit and, with more than one digit, one key-basis accumulator pair per rotation, $(D_k + 2p) K$ rows with $D_k$ the key's digit count and $p$ the chunk size (1 for one digit), and keeps each result live from the placement to its original position. A ciphertext occupies components × active rows × batch × $N$ × `residue-bytes` bytes. Each check is linear in the number of operations, so the search costs $O(n \log g)$. Groups are not formed when two rotations do not fit.

## Example

Three rotations of `x` by 1, 2 and 4 with keys of one layout.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        X1["x (coefficient, Q)"] --> R1["rotate 1"] --> U1[use]
        X1 --> R2["rotate 2"] --> U2[use]
        X1 --> R4["rotate 4"] --> U4[use]
    end
    subgraph after[After]
        direction TB
        X2["x (coefficient, Q)"] --> RM["rotate_many<br/>steps 1, 2, 4<br/>use_hoisting"]
        RM --> V1[use]
        RM --> V2[use]
        RM --> V4[use]
    end
    before ~~~ after
```

The `rotate_many` is placed before the first of the three uses and decomposes $c_1$ once.

## Options, numerics, and ordering

| Option | Default | Meaning |
| --- | --- | --- |
| `max-group-size` | `0` | Rotations per group; `0` selects the size of minimum estimated cost |
| `memory-limit` | `0` | Device bytes available to the block; `0` reads `device_memory` or 90% of Target capacity |
| `residue-bytes` | `4` | Bytes of one residue |

`default_lowering` sets `residue-bytes` to the residue size of the Ciphertext arguments and, when they lie on one CUDA device, `memory-limit` to 90% of that device's total memory, so the limit depends on the device rather than on its allocations at compile time. The pass is listed as changing residues: shared decomposition applies each automorphism to the lifted digits, which can change key-switch rounding relative to independent rotations; the decoded rotations and value states are preserved within the key-switch error bound. It follows [`fhelium-recover-structured-sums`](recover-structured-sums.md), which leaves rotations of one source to this pass, and precedes [`fhelium-lower-ckks-to-rns`](lower-ckks-to-rns.md), which keeps `rotate_many` as a whole operation linked to the hoisted Backend implementation.

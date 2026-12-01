# `fhelium-recover-structured-sums`

`fhelium-recover-structured-sums` replaces sums that a program writes term by term with one structured CKKS operation. An addition tree is a tree of `add` operations whose inner sums have no other use; its leaves are the operands that are not inner sums. A tree of plaintext products becomes `sum_plaintext_products`, which computes $y = \sum_t c_t p_t$, and trees over the same ciphertexts become one such operation with several groups. A tree of rotations of distinct sources becomes `rotation_sum`, which computes $\sum_t \mathrm{roll}(z_t, s_t)$ with one ModDown.

## Why it is needed

Python code such as `sum(x[t] * w[t] for t in range(T))` records $T$ `multiply_plaintext` operations and $T-1$ `add` operations. Executed as written, each product writes a ciphertext and each addition reads two and writes one, so the intermediate traffic grows with $T$ and every term launches separate kernels. `sum_plaintext_products` executes as one Montgomery weighted sum that reads each ciphertext and plaintext once and writes one result. When $G$ sums share the same ciphertexts, as in a matrix–vector product with $G$ output rows, the grouped form reads the ciphertexts once for all $G$ outputs.

A sum of rotations of different ciphertexts, as in the giant-step accumulation of a baby-step giant-step product, executed as written performs one key switch per rotation, each ending with an inverse NTT and a ModDown over QP. `rotation_sum` adds the key products of all terms over QP in the NTT domain and performs one inverse NTT and one division by $P$ for the sum.

## Transformation rules

Plaintext-product trees:

- Match: every leaf is a `multiply_plaintext` result with one use; all ciphertexts have one state in the NTT domain with Montgomery residues; all plaintexts have one actual scale, unit batch extents, and no `strided_sparse` compression layout.
- Rewrite: the tree becomes `sum_plaintext_products(c_0, …, c_{T-1}; p_0, …, p_{T-1})` placed at the root, with result type equal to the root's type.
- Grouping: trees with one result type over the same multiset of ciphertexts form one operation with `group_count` $G$. Its ciphertexts are those of the first tree in its order, its plaintexts form a row-major $G \times T$ matrix with $p_{g,t}$ paired to ciphertext $t$, and tree $g$ is replaced by `select_batch` of item $g$. The operation is placed before the first use of any of the sums; a tree with an operand defined after that position is recovered alone. Plaintext `material` or `select_batch` definitions that follow the position move ahead of it.

Rotation trees:

- Match: at least two leaves are single-use `rotate` results with a nonzero step, one key layout, coefficient output domain, `basis_conversion="exact"`, equal `moddown_rounding`, and pairwise distinct sources; the other leaves have the type of those sources and of the sum.
- Rewrite: the tree becomes `rotation_sum` with the rotated sources and their steps, the unrotated leaves as terms with step 0, and the keys of the rotations in order.

A tree that meets neither condition is unchanged. Rotations of one source are left for [`fhelium-hoist-rotations`](hoist-rotations.md), which shares their decomposition.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/CKKS/Transforms/RecoverStructuredSums.cpp`. For each block it finds the roots (`add` results that are not inner sums) and collects each tree by a depth-first walk, left operand first, so that leaves keep program order. Plaintext-product trees are clustered by the sorted ciphertext pointers and result type in a map; rotation trees are collected in a second walk. Each `add` belongs to one tree, so the pass is linear in the number of operations apart from the logarithmic map lookups.

## Example

Two sums of plaintext products over the same ciphertexts $c_0, c_1$, with plaintexts $p_{g,t}$, are recovered as one grouped operation.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        C0a[c0] --> M00["multiply_plaintext p00"]
        C1a[c1] --> M01["multiply_plaintext p01"]
        C0a --> M10["multiply_plaintext p10"]
        C1a --> M11["multiply_plaintext p11"]
        M00 --> A0[add] --> Y0[y0]
        M01 --> A0
        M10 --> A1[add] --> Y1[y1]
        M11 --> A1
    end
    subgraph after[After]
        direction TB
        C0b[c0] --> S["sum_plaintext_products<br/>group_count=2"]
        C1b[c1] --> S
        P["p00, p01, p10, p11"] --> S
        S -->|"[2, …]"| G0["select_batch 0"] --> Y0b[y0]
        S --> G1["select_batch 1"] --> Y1b[y1]
    end
    before ~~~ after
```

A sum of rotations of three distinct ciphertexts and one unrotated term becomes one `rotation_sum`.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        A1[a] --> RA["rotate 1"] --> S1[add]
        B1[b] --> RB["rotate 2"] --> S1
        C1[c] --> RC["rotate 3"] --> S2[add]
        S1 --> S2
        D1[d] --> S3[add]
        S2 --> S3
    end
    subgraph after[After]
        direction TB
        A2[a] --> RS["rotation_sum<br/>steps 1, 2, 3, 0"]
        B2[b] --> RS
        C2[c] --> RS
        D2[d] --> RS
    end
    before ~~~ after
```

## Options, numerics, and ordering

The pass has no options. A recovered `sum_plaintext_products` keeps every residue of the written sum. A recovered `rotation_sum` with key products $v$ over QP and unrotated components $a$ computes $\lfloor (v + P a + h)/P \rfloor$ over Q, with $h$ the offset of its `moddown_rounding`, so the sum is rounded once, where the written sum rounds once per rotation; the result differs from the written sum within the same error bound. The pass is therefore listed as changing residues.

The pass is the first entry of `default_lowering`. `_lower` omits it when capture recorded no term-wise sums, that is, no addition together with two plaintext products or two rotations. It runs after [`fhelium-outline-preparation`](outline-preparation.md), on the entry whose plaintexts are prepared materials, and before [`fhelium-group-plaintext-operands`](group-plaintext-operands.md), which combines the plaintext operands of the recovered sums, and [`fhelium-hoist-rotations`](hoist-rotations.md), which groups the rotations that remain.

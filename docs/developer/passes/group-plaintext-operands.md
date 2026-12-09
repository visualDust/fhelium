# `fhelium-group-plaintext-operands`

`fhelium-group-plaintext-operands` replaces the separate plaintext operands of a `sum_plaintext_products` by one plaintext operand whose leading batch axes enumerate the plaintexts in row-major order. When the plaintexts are the batch items of one value in order, the sum reads that value. When they are materials, or batch items of materials, of one type, the sum reads a new material that lists them and that execution binds as a table of their addresses.

## Why it is needed

A weighted sum over $T$ terms, or $G \times T$ terms in its grouped form, has as many plaintext operands. Each operand is a separate Tensor binding for linking and a separate pointer argument for the kernel, so the operand count of the lowered operation grows with the number of terms. A sum whose plaintexts are slices of one stacked Tensor can read that Tensor with one binding. Plaintexts stored separately, such as prepared materials of different weights, cannot be viewed as one Tensor without copying them into a new stacked Tensor; an address table gives the kernel one operand without that copy and without the additional memory it would hold. Without the pass, the weighted sum keeps $T$ operands.

## Transformation rules

For every `sum_plaintext_products` with more than one plaintext and group count $G$ (1 when absent):

- Stacked items: when plaintext $i$ is `select_batch` item $i$ along axis 0 of one value whose leading batch extent equals the number of plaintexts, or item $(g, t)$ of one value with leading batch axes $[G, T]$ selected through two `select_batch` operations, the sum reads that value.
- Address table: otherwise, when every plaintext has one type and is a `material` or `select_batch` item along axis 0 of a material, and the sum names no `triton-` implementation, the sum reads a new `material` of the stacked type $[n, \ldots]$ named `<function>/plaintexts<k>`. Its attribute `members` lists the source material symbols and `items` the selected item of each, with $-1$ for a whole material.
- After all sums are rewritten, `select_batch` operations and materials that no operation reads any longer are erased, including selections that become unused when their users are erased.

A sum with one plaintext, plaintexts of different types, plaintexts computed in the function, or an address-table candidate that names a `triton-` implementation keeps its operands; the Triton weighted sum reads plaintext Tensors.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/CKKS/Transforms/GroupPlaintextOperands.cpp`. Each sum is examined once, with work linear in its number of plaintexts. Unused definitions are erased by iterating over the replaced set until no operation becomes unused, which visits each erased operation once. [`fhelium-lower-ckks-to-rns`](lower-ckks-to-rns.md) lowers a sum that reads a material with `members` to a weighted sum with `plaintext_form="table"`, and linking binds the material to a Tensor of the item addresses.

## Example

Three prepared plaintexts are listed in one address-table material, and a stacked weight is read directly.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        PA["material prepared_0"] --> S1[sum_plaintext_products]
        PB["material prepared_1"] --> S1
        PC["material prepared_2"] --> S1
        W1["material w, batch [3]"] --> I0["select_batch 0"] --> S2[sum_plaintext_products]
        W1 --> I1["select_batch 1"] --> S2
        W1 --> I2["select_batch 2"] --> S2
    end
    subgraph after[After]
        direction TB
        T2["material f/plaintexts0<br/>members prepared_0..2"] -->|"batch [3]"| S3[sum_plaintext_products]
        W2["material w, batch [3]"] -->|"batch [3]"| S4[sum_plaintext_products]
    end
    before ~~~ after
```

The ciphertext operands of both sums are unchanged and omitted from the diagram.

## Options, numerics, and ordering

The pass has no options. Every residue of every result is unchanged, and the pass is listed as residue-preserving. In `default_lowering` it follows [`fhelium-recover-structured-sums`](recover-structured-sums.md), whose recovered sums it rewrites, and precedes [`fhelium-lower-ckks-to-rns`](lower-ckks-to-rns.md). `_lower` omits it when capture recorded neither term-wise sums nor a weighted sum of several plaintexts.

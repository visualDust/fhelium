# `fhelium-factor-rotations`

`fhelium-factor-rotations` replaces a sum or difference of two equal rotations by one rotation of the sum or difference. On `fhelium_logical` operations it rewrites

$$
\mathrm{roll}(x, k) \pm \mathrm{roll}(y, k) \;\to\; \mathrm{roll}(x \pm y, k),
$$

and with `explicit=true` it applies the same rewrite to written `fhelium_ckks.rotate` operations and removes rotations by a multiple of the slot count.

## Why it is needed

Every nonzero rotation of a ciphertext is a key switch: a Galois automorphism followed by a digit decomposition, key products over QP and a ModDown. A rotation costs far more than an addition. Code that rotates several terms by the same shift and then adds them, such as the accumulation of shifted partial results, pays one key switch per term although the rotation is linear. Factoring halves the key switches of each matched pair, and repeated factoring reduces a sum of $n$ equally rotated terms to one rotation.

## Transformation rules

- A `fhelium_logical.add` or `subtract` matches when both operands are results of distinct `roll` operations, each `roll` has the join as its only use, both sources are ciphertexts, and the shifts agree after normalization. The normalized step of a shift $k$ is the representative of $k$ modulo the slot count $S = N/2$ in $[-S/2, S/2)$. The join and the two rolls are replaced by the same join of the sources followed by one `roll` by the normalized step.
- With `explicit=true`, a `fhelium_ckks.add` or `subtract` matches when both operands are single-use, distinct `rotate` results with the same key value, step, attributes and source type. The join is cloned onto the sources and the rotation is cloned onto the join; result types are inferred again.
- With `explicit=true`, a `fhelium_ckks.rotate` whose normalized step is 0 and whose result type equals its source type is replaced by its source.

A roll with other uses, rotations with different steps or keys, and joins of a rotation with an unrotated value are unchanged.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/Logical/Transforms/FactorRotations.cpp`. It sweeps the function body in program order and repeats the sweep until no rewrite applies, so a factored rotation can match again with a later join. Each successful rewrite removes one rotation; the number of sweeps is therefore bounded by the number of rotations plus one, and each sweep is linear in the number of operations.

## Example

Two ciphertexts are rolled by 3 and added.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        X1[x] --> R1["roll 3"] --> A1[add]
        Y1[y] --> R2["roll 3"] --> A1
    end
    subgraph after[After]
        direction TB
        X2[x] --> A2[add] --> R3["roll 3"]
        Y2[y] --> A2
    end
    before ~~~ after
```

The rewrite needs one rotation key, `rotation_key_3`, and performs one key switch instead of two.

## Options, numerics, and ordering

| Option | Default | Meaning |
| --- | --- | --- |
| `explicit` | `false` | Also factor written `fhelium_ckks` rotations and remove rotations by a multiple of the slot count |

`default_pipeline()` runs the pass without options; `default_pipeline(placement="all")` passes `explicit=true`. The pass is listed as changing residues: one key switch of $x \pm y$ adds different ModDown rounding and key-switch noise than two key switches of $x$ and $y$, and the decoded result agrees within the key-switch error bound. It runs after state assignment and before [`fhelium-place-ckks-management`](place-ckks-management.md), so placement aligns $x$ and $y$ for the new join and relinearizes the sum once before the rotation.

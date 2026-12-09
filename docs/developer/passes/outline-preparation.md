# `fhelium-outline-preparation`

`fhelium-outline-preparation` moves the ciphertext-independent work of each public function `@f` into a preparation function `@f_prepare`. An operation is public when none of its operands depends on a function argument, so its results depend only on materials and constants. The public operations whose results a non-public operation reads, together with their public operands, move to `@f_prepare`; `@f_prepare` returns those values, and `@f` reads each of them through a new `fhelium_ckks.material` with symbol `prepared_<i>` and the same type. The function attribute `fhelium_ckks.preparation` of `@f` names `@f_prepare`.

## Why it is needed

Captured functions encode weights, transform plaintexts to the NTT domain, and combine bound Tensors before they meet a ciphertext. That work depends on the bound materials and not on the call's ciphertexts, so repeating it on every call wastes time. After outlining, compilation runs `@f_prepare` once through the reference interpreter and binds its results to the `prepared_<i>` materials; a specialization reruns it only when a material it reads is replaced or modified. The entry that the lowering stage lowers and the Runner executes then contains the ciphertext-dependent work only. Without outlining, every call would repeat the encodings and transforms of the weights.

## Transformation rules

- A forward walk over the body marks the results of every operation that has an operand derived from an argument, and of the terminator, as dependent. Every operand of such an operation that is not dependent and is not a material, or a `select_batch` chain over a material, belongs to the boundary.
- The backward slice of the boundary values moves to `@f_prepare` in program order; the boundary values are its results.
- In `@f`, each boundary value is replaced by `fhelium_ckks.material` `prepared_<i>` at the function start, and moved operations without remaining uses are erased.
- Materials and batch selections of materials stay in `@f`, because the entry reads them without preparation work.

A function without boundary values is unchanged. Private functions, such as bootstrap callees, functions that already name a preparation function, and functions named `*_prepare` are not outlined. The function attribute `fhelium_ckks.chain` is copied to `@f_prepare`.

## Implementation

The pass is a module pass in `csrc/compiler/lib/Dialect/CKKS/Transforms/OutlinePreparation.cpp`. The dependence walk, the backward slice and the cloning each visit every operation at most once, so the pass is linear in the size of the function. Operations stay in program order in both functions.

## Example

A weight Tensor is encoded and transformed, then multiplied with the argument `x`.

```mermaid
flowchart LR
    subgraph before["Before: @f"]
        direction TB
        W1["material w"] --> E1[encode] --> C1["to_rns, to_montgomery, to_ntt"] --> M1[multiply_plaintext]
        X1["argument x"] --> N1[to_ntt] --> M1
    end
    subgraph after[After]
        direction TB
        subgraph prep["@f_prepare"]
            W2["material w"] --> E2[encode] --> C2["to_rns, to_montgomery, to_ntt"] --> RET2[return]
        end
        subgraph entry["@f"]
            P2["material prepared_0"] --> M2[multiply_plaintext]
            X2["argument x"] --> N2[to_ntt] --> M2
        end
    end
    before ~~~ after
```

The encoded NTT plaintext becomes the prepared material `prepared_0`; `@f` keeps the ciphertext transform and the product.

## Options, numerics, and ordering

The pass has no options and does not change residues: the moved operations compute the same values in the preparation function. `fc.compile` appends it after the CKKS pipeline in `_run_pipeline`, so a caller's `pipeline=` does not include it; the pass is available by name for inspecting a captured module. It must follow the passes that create plaintext work, including [`fhelium-lower-logical-to-ckks`](lower-logical-to-ckks.md), and it precedes the lowering stage, which runs on `@f` and its callees with the preparation function detached. Prepared plaintexts reach the entry as materials, which [`fhelium-group-plaintext-operands`](group-plaintext-operands.md) can list in one address-table material.

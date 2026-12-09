# `fhelium-assign-ckks-scales`

`fhelium-assign-ckks-scales` assigns an actual scale to every value whose scale is unassigned and checks that additive joins combine equal scales. A scale of `0` in a CKKS type marks an unassigned scale; every nonzero scale is an actual scale fixed by the program and is kept. Ciphertext arguments receive `entry-scale` or the chain default of their basis, an `encode` added to a ciphertext receives that ciphertext's actual scale, and any other unscaled `encode` receives the default scale of its basis.

## Why it is needed

CKKS addition requires $\Delta_a = \Delta_b$, and the result of every product, rescale and alignment is defined by the actual scales of its operands: a product has $\Delta_a \Delta_b$, and a rescale from chain basis $B_i$ divides by the rescale ratio $\rho_i$. Values whose scale is unassigned leave these equations undetermined, so encoding cannot choose the integer scaling of a plaintext and RNS lowering cannot build scale-dependent tables. Without the pass, a plaintext added to a ciphertext at a non-default scale would be encoded at the wrong scale, and the decoded sum would combine terms scaled by different factors.

## Transformation rules

- A Ciphertext argument on a chain basis $B_i$ with scale `0` receives `entry-scale` when it is positive and otherwise the chain default $\Delta_i$ of $B_i$.
- For `add_plaintext`, when the ciphertext scale is assigned, the `encode` or `prepare_compressed` producing the plaintext (through single-operand conversions) receives that scale if it has none.
- An `encode` or `prepare_compressed` on a chain basis $B_i$ with no scale, whose result is not consumed by an `add_plaintext` through single-use conversions, receives $\Delta_i$ when visited. After the walk, any encoding still without scale, such as one added to a ciphertext whose scale never became assigned, receives $\Delta_i$.
- Each result type is inferred again in program order, so the assigned scales propagate through products and rescales.
- An `add` or `subtract` of two different assigned scales, or an `add_plaintext` whose plaintext scale differs from the ciphertext scale, fails the pass with an error naming both scales.

Values with a nonzero scale, and values whose basis is unassigned or off the chain, are unchanged.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/CKKS/Transforms/AssignCkksScales.cpp`. One program-order walk assigns argument and encoding scales, infers result types and checks joins; a second walk over the encodings assigns the remaining defaults. Each walk is linear in the number of operations, apart from the bounded conversion chains it follows between an encoding and its consumer.

## Example

An argument `x` lies on $B_0$ and has no scale; an encoding is added to it and another encoding is multiplied with it.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        X1["x"] -->|"B0, Δ=0"| AP1[add_plaintext]
        E1["encode t"] -->|"Δ=0"| AP1
        AP1 --> MP1[multiply_plaintext]
        F1["encode w"] -->|"Δ=0"| MP1
        MP1 -->|"Δ=0"| R1[return]
    end
    subgraph after[After]
        direction TB
        X2["x"] -->|"B0, Δ₀"| AP2[add_plaintext]
        E2["encode t"] -->|"Δ₀"| AP2
        AP2 --> MP2[multiply_plaintext]
        F2["encode w"] -->|"Δ₀"| MP2
        MP2 -->|"Δ₀²"| R2[return]
    end
    before ~~~ after
```

The addend `t` takes the ciphertext's scale $\Delta_0$; the factor `w` takes the default scale of $B_0$, here also $\Delta_0$, and the product carries $\Delta_0^2$. With `entry-scale=s`, `x` and `t` would carry $s$ while `w` keeps $\Delta_0$, and the product would carry $s\Delta_0$.

## Options, numerics, and ordering

| Option | Default | Meaning |
| --- | --- | --- |
| `entry-scale` | `0.0` | Scale of Ciphertext arguments without an assigned scale; `0` selects the chain default of the argument's basis |

`default_pipeline` runs the pass without options. It assigns only open state and is listed as residue-preserving in `CHANGES_NUMERICS`. It follows [`fhelium-assign-ckks-bases`](assign-ckks-bases.md), whose bases select the default scales, and precedes `canonicalize` and the logical-management passes, which read actual scales to place rescales and alignments.

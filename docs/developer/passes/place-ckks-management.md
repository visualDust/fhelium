# `fhelium-place-ckks-management`

`fhelium-place-ckks-management` inserts the relinearizations, rescales and join alignments that `fhelium_logical` operations need, following the lazy rule. Each result of a logical operation becomes a managed value whose state records its component count and whether a rescale is pending; the pass applies a pending relinearization or rescale only when an operation requires it, and each applied step updates the managed value so that later uses share it.

## Why it is needed

Ciphertext operators in Python (`+`, `-`, `*`, `roll`, `sum`) and capture of operator code record `fhelium_logical` operations, which state the slot arithmetic without CKKS management. A ciphertext product leaves three components at scale $\Delta_a\Delta_b$; it must be relinearized before a rotation and rescaled before the scale grows past the modulus, and operands of an addition must share basis and actual scale. Placing these steps eagerly after each product spends one key switch and one rescale per product. The lazy rule defers them: products summed before their next use are relinearized and rescaled once on the sum, and a rotation of a product sum relinearizes without rescaling. Without the pass, `fhelium-lower-logical-to-ckks` cannot lower logical operations, because their operands are not in the state the CKKS operations require.

## Transformation rules

The pass visits operations in program order. A value that no logical operation produced is a written value; before managed arithmetic it is brought to a two-component coefficient-domain ciphertext (*ready*: everything pending applied, then `from_ntt` if it is in the NTT domain).

| Operation | Operands are given | Result state |
| --- | --- | --- |
| Ciphertext × ciphertext `multiply` | Both ready, then aligned in basis only | 3 components, NTT/Montgomery, scale $\Delta_a\Delta_b$, rescale pending |
| `add`, `subtract` of two ciphertexts with equal managed state | As they are | State of the operands |
| `add`, `subtract` of two ciphertexts with different state | Both ready, then aligned in basis and actual scale | Ready |
| `roll` by a nonzero step, `sum` | Relinearized; a pending rescale stays (a written source is made ready) | Pending rescale of the source |
| `roll` by a multiple of the slot count, `negate`, integer `multiply_scalar` | As it is | State of the source |
| Tensor `add`/`subtract`, real `add_scalar` | Ready | Ready |
| Tensor `multiply`, real `multiply_scalar` | Ready | Scale multiplied by $\Delta_d$, rescale pending |

A non-logical operation or the function return that uses a managed value receives it materialized: a three-component value whose logical type had two components is relinearized with the pending rescale fused into the relinearization; otherwise a pending rescale is applied. The materialized value replaces the managed value for later uses.

Alignment of two ready operands on chain bases $B_{d_a}$ and $B_{d_b}$ with $d_a \le d_b$ (the left operand moves when the bases agree) uses `planAlignment`. When $d_a < d_b$ and `mod_switch` to $B_{d_b}$ yields $\Delta_b$, or only bases are aligned, the moving operand is mod-switched. Otherwise the target position is $t = d_b$ if $d_a < d_b$ and $t = d_b + 1$ if they agree; on equal bases the other operand is also mod-switched to $B_t$. The moving operand is mod-switched to $B_{t-1}$ if needed, multiplied by the integer

$$
m = \operatorname{round}\!\left(\frac{\Delta_b \, \rho_{t-1}}{\Delta_a}\right),
$$

rescaled to $B_t$, and recorded at $\Delta_b$ with `reinterpret_scale` when its computed scale $\Delta_a m / \rho_{t-1}$ differs. Alignment fails when the chain has no basis $B_t$ or when $m$ rounds to zero.

With `explicit=true`, written `relinearize` and `rescale` operations with default key-switch options and nearest rounding become pending state of their source instead of operations, and written `add`, `subtract`, `negate`, `multiply_integer_scalar` and `rotate` follow the same rule; erased written steps are reinserted where the rule applies them.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/Logical/Transforms/PlaceCkksManagement.cpp`. It keeps a map from each managed SSA value to its current value, pending flag and materialized type, and updates the entry in place when a relinearization or rescale is applied, so one inserted step serves every later user. Each logical result is retyped to its pending state (`pendingType`); the lowering pass later checks that the lowered CKKS type equals this state. The walk is linear in the number of operations, and each alignment inserts a constant number of operations.

## Example

Two products are added and the sum is rotated, then returned.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        A1[a] --> M1["multiply"]
        B1[b] --> M1
        C1[c] --> M2["multiply"]
        D1[d] --> M2
        M1 --> S1[add] --> R1["roll 1"] --> RET1[return]
        M2 --> S1
    end
    subgraph after[After]
        direction TB
        A2[a] --> M3["multiply"]
        B2[b] --> M3
        C2[c] --> M4["multiply"]
        D2[d] --> M4
        M3 -->|"3 comp, Δ², pending"| S2[add]
        M4 -->|"3 comp, Δ², pending"| S2
        S2 --> L2["relinearize"] -->|"2 comp, pending"| R2["roll 1"] --> RS2["rescale"] -->|"d+1, Δ²/ρ_d"| RET2[return]
    end
    before ~~~ after
```

The two products are added in their three-component form, one relinearization precedes the rotation, and the rescale is applied once at the return. The diagram omits the `to_ntt`/`from_ntt` transitions that lowering places around the products.

## Options, numerics, and ordering

| Option | Default | Meaning |
| --- | --- | --- |
| `explicit` | `false` | Also defer written relinearizations and rescales and place written additions, negations, integer products and rotations by the lazy rule |

`default_pipeline()` runs the pass without options, and `default_pipeline(placement="all")` passes `explicit=true`. Eager operators follow the same lazy rule, so placement of logical operations reproduces the state transitions of Eager execution and is listed as residue-preserving. With `explicit=true` the pass moves written steps and `changes_numerics` reports it as changing residues. It follows [`fhelium-factor-rotations`](factor-rotations.md), which reduces the rotations to place, and precedes [`fhelium-lower-logical-to-ckks`](lower-logical-to-ckks.md), which lowers each placed logical operation and requires its placed state. Inserted relinearizations read the material `relinearization_key`, which compilation binds to a key of `engine.keys` after outlining.

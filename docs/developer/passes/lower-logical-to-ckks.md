# `fhelium-lower-logical-to-ckks`

`fhelium-lower-logical-to-ckks` replaces each placed `fhelium_logical` operation by the `fhelium_ckks` operations that compute it. Every lowered operation keeps its operands' state: no relinearization, rescale or alignment is inserted, and the type of the lowered result must equal the state that [`fhelium-place-ckks-management`](place-ckks-management.md) recorded on the logical result.

## Why it is needed

Logical operations state slot arithmetic on ciphertexts, public Tensors and scalars without encodings, domains, residue representations or keys. Backend lowering and linking operate on `fhelium_ckks` operations, whose operands carry those facts. The lowering also introduces the key materials for rotations and the encodings of public operands on the basis and at the scale that placement fixed. Without it, logical operations would reach `fhelium-lower-ckks-to-rns`, which has no lowering for them.

## Transformation rules

| Logical operation | CKKS operations |
| --- | --- |
| `add`/`subtract` of two ciphertexts | `add`/`subtract` |
| `add` of a ciphertext and a Tensor $t$ | `encode` on the ciphertext's basis at its actual scale, `to_rns`, `to_montgomery`, `add_plaintext` |
| `subtract` $x - t$ / $t - x$ | $-(-x + t)$ / $-x + t$ with `negate` and `add_plaintext` |
| `multiply` of two ciphertexts | `to_ntt` of each operand (one for $x \cdot x$), `multiply` |
| `multiply` of a ciphertext and a Tensor | `encode` at the default scale $\Delta_d$, `to_rns`, `to_montgomery`, `to_ntt`; `to_ntt` of the ciphertext; `multiply_plaintext`; `from_ntt` |
| `multiply_scalar` by an f64 / integer | `multiply_scalar` at the default scale $\Delta_d$ / `multiply_integer_scalar` |
| `add_scalar` | `add_scalar` at the ciphertext's actual scale |
| `negate` | `negate` |
| `roll` by shift $k$ | `rotate` by the normalized step $s$ with the material `rotation_key_<s>` and coefficient output; nothing for $s = 0$ |
| `sum` | $\log_2 S$ steps $z \leftarrow z + \mathrm{rotate}(z, 2^i)$ for $2^i = 1, 2, \ldots, S/2$ |

The normalized step is the representative of $k$ modulo the slot count $S = N/2$ in $[-S/2, S/2)$. Operations of other dialects are unchanged. A lowered result whose type differs from the placed state fails the pass with an error naming both types.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Conversion/LogicalToCKKS/LogicalToCKKS.cpp`. It visits logical operations in program order and replaces each one by a constant number of CKKS operations, except `sum`, which emits $2\log_2 S$ operations. Key materials are created through the shared `Materials` helper of the function, which returns one `fhelium_ckks.material` per symbol, so all rotations by one step read one key value.

## Example

A logical product of a ciphertext and a public Tensor, rolled by 1.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        X1[x] --> M1["logical.multiply"]
        T1[Tensor w] --> M1
        M1 --> R1["logical.roll 1"]
    end
    subgraph after[After]
        direction TB
        T2[Tensor w] --> E2["encode"] -->|"d, Δ_d"| C2["to_rns, to_montgomery, to_ntt"] --> MP2[multiply_plaintext]
        X2[x] --> N2[to_ntt] -->|"NTT"| MP2
        MP2 --> F2[from_ntt] -->|"coefficient"| R2["rotate 1"]
        K2["material rotation_key_1"] --> R2
    end
    before ~~~ after
```

The plaintext is encoded at the default scale of the ciphertext's basis, the product stays in the NTT domain only for the multiplication, and the rotation reads the key material of its normalized step.

## Options, numerics, and ordering

The pass has no options. It reproduces the operations that Eager operators execute for the same placed state and is listed as residue-preserving. It must follow [`fhelium-place-ckks-management`](place-ckks-management.md), and it precedes [`fhelium-sink-mod-switch`](sink-mod-switch.md), `canonicalize` and `fhelium-cse`, which clean up the lowered operations, for example by merging the `to_ntt` operations of one value.

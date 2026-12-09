# `fhelium-lower-ckks-to-rns`

`fhelium-lower-ckks-to-rns` rewrites CKKS arithmetic, representation transitions and key switches as `fhelium_rns` and `fhelium_ntt` operations on residue Tensors. Each lowered operation reads `fhelium_rns.table` values that its operands' chain and prime ids describe: RNS parameters of the result rows, NTT operand tables, rescale tables from a basis $B$ to its target basis $B'$, Galois permutations, and key-switch table groups of a key layout for a source basis. Equal table descriptions share one table value at the function entry.

## Why it is needed

A whole CKKS operation such as a rotation is one opaque Backend call. Lowered to residue operations, its stages become visible to the compiler: the automorphism, digit ModUp, NTT, key products, accumulation, inverse NTT, ModDown and final additions. Neighboring pointwise residue arithmetic and transforms can then be fused into generated kernels by [`fhelium-fuse-rns`](fuse-rns.md), and `fhelium-cse` can merge stages that two operations share, such as equal NTT transitions and table values. Linking binds each lowered operation and table to Backend resources. Without lowering, every CKKS operation links to its whole Backend implementation and no fusion across operation boundaries is possible.

## Transformation rules

| CKKS operation | Lowered form |
| --- | --- |
| `add`, `subtract`, `negate` | `add_standard`, `subtract_standard` (componentwise for unequal component counts), `negate_standard` |
| `multiply` | `tensor_product` |
| `multiply_plaintext`, `add_plaintext` | Dense or compressed RNS plaintext product or addition; additions record the polynomial domain |
| `to_ntt`, `from_ntt` | Forward or inverse NTT reading the operand tables of the operand's prime ids |
| `to_montgomery`, `to_standard` | `standard_to_montgomery`, `montgomery_to_standard` |
| `multiply_integer_scalar` | RNS integer product with an `integer_scalar` table |
| `rescale` | RNS rescale from $B_d$ to $B_{d+1}$, $\Delta' = \Delta/\rho_d$ |
| `mod_switch` from $B$ to $B'$ with $B' \subseteq B$ | `restrict_basis` (row selection) |
| `mod_switch` to $t > d$ with $B_t \not\subseteq B_d$ | Product by $k = \operatorname{round}(\Delta_t \rho/\Delta)$ with $\rho = \prod B_d / \prod B_t$, then one rescale from $B_d$ to $B_t$ |
| `sum_batch` | `sum_standard_batch` over data axis $1 + \mathrm{dim}$ |
| `sum_plaintext_products` | Montgomery weighted sum (grouped form with `group_count`; `plaintext_form` `stacked` or `table` for one plaintext operand) |
| `sum_integer_scalar_products` | RNS integer weighted sum |
| `multiply_monomial` | Signed coefficient gather $X^e c(X)$ |
| `reinterpret_scale` / `copy` | `alias` / the source |
| `bootstrap` | `func.call` of its callee |

With `key-switches=true`, key switches are lowered to hybrid key switches when the key's rows for the active Q basis are consecutive and, for a CRT `basis_conversion`, each digit's active primes are consecutive:

- `rotate` of a coefficient-domain ciphertext: coefficient automorphism, then for each active digit a ModUp to QP, forward NTT and digit-key product, accumulated lazily; inverse NTT, ModDown by $P$, addition of the rotated $c_0$, and a forward NTT for an NTT output.
- `relinearize` of an NTT three-component ciphertext: key switch of $d_2$; without rescale the quotient by $P$ is added to $(d_0, d_1)$, and with rescale one joint quotient divides by $P$ and the dropped Q group, $d \to d+1$, $\Delta' = \Delta/\rho_d$.
- `conjugate` of a coefficient-domain ciphertext: automorphism $X \to X^{2N-1}$ and the same key switch.
- `rotation_sum`: the key products of all rotated terms and $P$ times the unrotated components are summed over QP, then one inverse NTT and one quotient by $P$, or a joint quotient with `rescale`.

`rotate_many`, NTT-domain rotations, key layouts without declared rows and other key switches stay whole operations, which linking binds to their Backend implementations. With `key-switches=false`, all key switches stay whole.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Conversion/CKKSToRNS/CKKSToRNS.cpp`. It collects the CKKS operations of the function and lowers each one in order; the number of created operations is constant per operation, except key switches, which create $O(D)$ operations for $D$ active digits. Table values are memoized by their description dictionary and created at the function entry. The statistics `lowered` and `tables` count lowered operations and distinct table values.

## Example

A rotation of a coefficient-domain ciphertext with a two-digit key.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        X1["x (coefficient, Q)"] --> R1["fhelium_ckks.rotate 1"]
        K1["rotation_key_1"] --> R1
    end
    subgraph after[After]
        direction TB
        X2["x (coefficient, Q)"] --> AUT["coefficient_automorphism"]
        AUT --> E0["extract c0"]
        AUT --> E1["extract c1"]
        E1 --> U0["ModUp digit 0"] -->|"QP coeff"| N0[forward NTT] -->|"QP NTT"| P0["digit product"]
        E1 --> U1["ModUp digit 1"] -->|"QP coeff"| N1[forward NTT] -->|"QP NTT"| P1["digit product"]
        P0 --> ACC["add_montgomery_lazy"]
        P1 --> ACC
        ACC -->|"QP NTT"| INV[inverse NTT] -->|"QP coeff"| MD["moddown_qp_to_q"]
        MD -->|"Q coeff"| ADD["add_standard c0"]
        E0 --> ADD
        ADD --> PACK["pack_two_components"]
    end
    before ~~~ after
```

Each stage also reads its table values (Q and QP parameters, digit lift, NTT operands, Galois permutation, ModDown), which the diagram omits.

## Options, numerics, and ordering

| Option | Default | Meaning |
| --- | --- | --- |
| `key-switches` | `true` | Lower key switches to RNS and NTT operations |

`default_lowering` passes `key-switches=true`. The lowered operations implement the same residue arithmetic and rounding as the whole operations, and the pass is listed as residue-preserving. It runs after the CKKS restructuring passes of the lowering stage, because it lowers `sum_plaintext_products`, `rotation_sum` and the operand form chosen by [`fhelium-group-plaintext-operands`](group-plaintext-operands.md), and keeps the `rotate_many` groups of [`fhelium-hoist-rotations`](hoist-rotations.md) whole. `fhelium-cse` follows it to merge equal RNS operations and tables, and [`fhelium-fuse-rns`](fuse-rns.md) then forms generated-kernel regions. After lowering, `required_keys` and `check_key_coverage` read the key uses of the key switches that run.

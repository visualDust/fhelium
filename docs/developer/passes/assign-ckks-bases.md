# `fhelium-assign-ckks-bases`

`fhelium-assign-ckks-bases` assigns prime bases that a function leaves unassigned and makes the operands of every binary ciphertext operation lie on one basis. It gives Ciphertext arguments of unassigned basis the option `entry-basis`, inserts `mod_switch` before the operand of an `add`, `subtract` or `multiply` that lies earlier on the modulus chain, places an unplaced `encode` on the basis of the ciphertext it is multiplied with or added to, and infers every result type again from its operands.

## Why it is needed

Empty `prime_ids` in a `!fhelium_ckks.ciphertext` or plaintext type mean that the program has not fixed the value's Q basis. Functions written directly in the dialect, Python passes that build new operations, and captures whose arguments carry no basis produce such values. Type inference of later operations, row selection in `fhelium-sink-mod-switch`, and RNS lowering need a basis for every value; a binary operation also requires both operands on one basis. Without this pass, a join of operands on chain bases $B_i \ne B_j$ has no valid RNS lowering, and an `encode` without a basis has no prime rows to encode into.

## Transformation rules

The module attribute `#fhelium_ckks.chain` defines the chain bases $B_0, \dots, B_L$ and their default scales.

- A function argument of Ciphertext type with empty `prime_ids` receives the prime ids of `entry-basis` when the option is given; its recorded scale is kept, and an unassigned scale is left for `fhelium-assign-ckks-scales`.
- An `add`, `subtract` or `multiply` whose operands lie on chain bases $B_i$ and $B_j$ with $i < j$ receives `mod_switch` of the operand on $B_i$ to $B_j$. When $B_j \subseteq B_i$ the switch selects rows and keeps the scale; otherwise its scale is the chain default $\Delta_j$.
- A `multiply_plaintext` or `add_plaintext` whose ciphertext basis is assigned and whose plaintext basis is empty sets the `prime_ids` attribute of the `encode` that produces the plaintext, following the chain of single-operand conversions (`to_rns`, `to_montgomery`, `to_ntt`) back to it, and infers the conversions again.
- Every other operation keeps its operands; its result type is inferred again so that a changed operand state propagates, and a rescale of an assigned chain basis $B_i$ moves to $B_{i+1}$. A rescale on $B_L$ is reported as an error. The function signature follows the returned values.

Operations whose operands already agree, and values with assigned bases, keep their state. Without `entry-basis`, arguments keep their recorded basis.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/CKKS/Transforms/AssignCkksBases.cpp`. It reads the chain from the module attribute of the enclosing module and visits the operations of the function body once in program order; each visit performs constant work except for the walk from a plaintext to its `encode`, whose length is the number of conversions between them. The total cost is linear in the number of operations. Result types come from the native type inference of `CKKS_InferOp` (`reinferResultTypes`), which applies the same state equations as Eager.

## Example

A ciphertext `a` on $B_1$ is added to `b` on $B_2$, and `b` is multiplied by an encoding without a basis.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        A1["a"] -->|"B1"| ADD1[add]
        B1["b"] -->|"B2"| ADD1
        E1["encode"] -->|"unassigned"| C1[to_rns, to_montgomery, to_ntt] --> M1[multiply_plaintext]
        B1 -->|"B2"| M1
    end
    subgraph after[After]
        direction TB
        A2["a"] -->|"B1"| SW2["mod_switch"] -->|"B2"| ADD2[add]
        B2["b"] -->|"B2"| ADD2
        E2["encode"] -->|"B2"| C2[to_rns, to_montgomery, to_ntt] --> M2[multiply_plaintext]
        B2 -->|"B2"| M2
    end
    before ~~~ after
```

The `mod_switch` moves `a` onto $B_2$; the `encode` is placed on the same basis as `b`, and the conversions after it are retyped.

## Options, numerics, and ordering

| Option | Default | Meaning |
| --- | --- | --- |
| `entry-basis` | empty | Prime ids assigned to Ciphertext arguments whose basis is unassigned; an empty list assigns none |

`default_pipeline(entry_basis=B)` adds `entry-basis=B`; without `entry_basis` the option is omitted. The pass is listed as residue-preserving in `CHANGES_NUMERICS`: it fixes state that the program left open and inserts the `mod_switch` the join requires, and a row-selecting switch keeps every residue of the selected rows. It runs first in `default_pipeline`, before [`fhelium-assign-ckks-scales`](assign-ckks-scales.md), which reads the assigned bases to choose default scales. Captured Eager functions already carry assigned bases, so on them the pass changes only operations that a caller's pass inserted without a basis.

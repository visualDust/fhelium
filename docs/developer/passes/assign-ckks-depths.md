# `fhelium-assign-ckks-depths`

`fhelium-assign-ckks-depths` assigns depths that a function leaves unassigned and makes the operands of every binary ciphertext operation agree in depth. It gives Ciphertext arguments of unassigned depth the option `entry-depth`, inserts `mod_switch` before the lower-depth operand of an `add`, `subtract` or `multiply` whose operand depths differ, places an unplaced `encode` at the depth of the ciphertext it is multiplied with or added to, and infers every result type again from its operands.

## Why it is needed

A depth of `-1` in a `!fhelium_ckks.ciphertext` or plaintext type means that the program has not fixed the value's Q basis. Functions written directly in the dialect, Python passes that build new operations, and captures whose arguments carry no depth produce such values. Type inference of later operations, row selection in `fhelium-sink-mod-switch`, and RNS lowering need a basis $B_d$ for every value; a binary operation also requires both operands on one basis. Without this pass, a join of operands at depths $d_a \ne d_b$ has no valid RNS lowering, and an `encode` without depth has no prime rows to encode into.

## Transformation rules

- A function argument of Ciphertext type with depth `-1` receives depth `entry-depth` when the option is nonnegative; its recorded scale is kept, and an unassigned scale is left for `fhelium-assign-ckks-scales`.
- An `add`, `subtract` or `multiply` whose two operand depths are assigned and differ receives `mod_switch` of the operand at the lower depth to $\max(d_a, d_b)$. When $B_{\max} \subseteq B_{\min}$ the switch selects rows and keeps the scale; otherwise its inferred scale is the chain default $\Delta_{\max}$.
- A `multiply_plaintext` or `add_plaintext` whose ciphertext depth is assigned and whose plaintext depth is `-1` sets the `depth` attribute of the `encode` that produces the plaintext, following the chain of single-operand conversions (`to_rns`, `to_montgomery`, `to_ntt`) back to it, and infers the conversions again.
- Every other operation keeps its operands; its result type is inferred again so that a changed operand state propagates. The function signature follows the returned values.

Operations whose operands already agree, and values with assigned depths, keep their state. With `entry-depth=-1`, the default, arguments keep their recorded depth.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/CKKS/Transforms/AssignCkksDepths.cpp`. It visits the operations of the function body once in program order; each visit performs constant work except for the walk from a plaintext to its `encode`, whose length is the number of conversions between them. The total cost is linear in the number of operations. Result types come from the native type inference of `CKKS_InferOp` (`reinferResultTypes`), which applies the same state equations as Eager.

## Example

A ciphertext `a` at depth 1 is added to `b` at depth 2, and `b` is multiplied by an encoding without depth.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        A1["a"] -->|"d=1"| ADD1[add]
        B1["b"] -->|"d=2"| ADD1
        E1["encode"] -->|"d=-1"| C1[to_rns, to_montgomery, to_ntt] --> M1[multiply_plaintext]
        B1 -->|"d=2"| M1
    end
    subgraph after[After]
        direction TB
        A2["a"] -->|"d=1"| SW2["mod_switch"] -->|"d=2"| ADD2[add]
        B2["b"] -->|"d=2"| ADD2
        E2["encode"] -->|"d=2"| C2[to_rns, to_montgomery, to_ntt] --> M2[multiply_plaintext]
        B2 -->|"d=2"| M2
    end
    before ~~~ after
```

The `mod_switch` moves `a` onto $B_2$; the `encode` is placed on the same basis as `b`, and the conversions after it are retyped.

## Options, numerics, and ordering

| Option | Default | Meaning |
| --- | --- | --- |
| `entry-depth` | `-1` | Depth assigned to Ciphertext arguments whose depth is unassigned; a negative value assigns none |

`default_pipeline(entry_depth=k)` adds `entry-depth=k`; without `entry_depth` the option is omitted. The pass is listed as residue-preserving in `CHANGES_NUMERICS`: it fixes state that the program left open and inserts the `mod_switch` the join requires, and a row-selecting switch keeps every residue of the selected rows. It runs first in `default_pipeline`, before [`fhelium-assign-ckks-scales`](assign-ckks-scales.md), which reads the assigned depths to choose default scales. Captured Eager functions already carry assigned depths, so on them the pass changes only operations that a caller's pass inserted without depth.

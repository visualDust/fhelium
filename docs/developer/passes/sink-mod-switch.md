# `fhelium-sink-mod-switch`

`fhelium-sink-mod-switch` moves a row-selecting `mod_switch` from the result of a residue-preserving operation onto that operation's ciphertext operands. A `mod_switch` from basis $B$ to basis $B'$ selects rows when $B' \subseteq B$; it keeps the selected residues and the actual scale. When its source is a single-use `add`, `subtract`, `negate` or `multiply_integer_scalar`, the selection is applied to each operand and the operation is recreated on the selected rows.

## Why it is needed

Additions, negations and integer products act on each residue row independently: row $q_i$ of $a + b$ is $(a_i + b_i) \bmod q_i$. An operation followed by a selection of $|B'|$ of its $|B|$ rows therefore computes $|B| - |B'|$ rows that are discarded. Basis alignment (`fhelium-assign-ckks-bases`, placement) inserts such selections after joins that were computed on the source basis. Sinking the selection makes the operation process only $|B'|$ rows, and repeated sinking moves it to the producers of the operands. Without the pass, the program is correct but reads, computes and writes the discarded rows.

## Transformation rules

- Match: a `mod_switch` to basis $B'$ whose source has an assigned basis $B$ with $B' \subseteq B$, and whose source is produced by an `add`, `subtract`, `negate` or `multiply_integer_scalar` with no other use.
- Rewrite: a `mod_switch` to $t$ is created on every ciphertext operand of the producer, the producer is cloned onto the selected operands with its result type inferred again, and the clone replaces the original `mod_switch`. Both the original producer and the `mod_switch` are erased.
- The new `mod_switch` operations are matched again, so a selection moves through a chain of single-use residue-preserving operations.

A `mod_switch` whose target basis is not contained in the source basis (it multiplies by an integer and rescales), whose source has other uses, or whose source is another kind of operation is unchanged.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/CKKS/Transforms/SinkModSwitch.cpp`. It collects every `mod_switch` into a worklist and processes it until empty; each rewrite erases one producer and pushes one `mod_switch` per operand. Since each producer is erased once, the total work is linear in the number of operations of the single-use trees above the selections.

## Example

A sum computed on chain basis $B_1$ is selected to $B_2$, where $B_2 \subseteq B_1$.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        A1[a] -->|"B1"| ADD1[add]
        B1[b] -->|"B1"| ADD1
        ADD1 -->|"B1"| SW1["mod_switch B2"] -->|"B2"| U1[use]
    end
    subgraph after[After]
        direction TB
        A2[a] -->|"B1"| SWA["mod_switch B2"] -->|"B2"| ADD2[add]
        B2[b] -->|"B1"| SWB["mod_switch B2"] -->|"B2"| ADD2
        ADD2 -->|"B2"| U2[use]
    end
    before ~~~ after
```

The addition reads and writes the rows of $B_2$ only; the selections on `a` and `b` lower to `restrict_basis`, which selects rows without arithmetic.

## Options, numerics, and ordering

The pass has no options. Every residue of the result is unchanged, and the pass is listed as residue-preserving. It runs after [`fhelium-lower-logical-to-ckks`](lower-logical-to-ckks.md), so it sees the `mod_switch` operations that alignment inserted, and before `canonicalize` and `fhelium-cse`; `fhelium-cse` merges the selections that sinking creates on a shared operand.

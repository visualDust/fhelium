# `fhelium-fuse-rns`

`fhelium-fuse-rns` groups lowered RNS and NTT operations into `fhelium_rns.fused` regions, each executed by one generated kernel. Within each window between key-switch stages, it schedules operations in dependency order, extends the current region with the earliest ready operation that the region accepts, and wraps each region with arithmetic and at least `min-operations` operations into a `fhelium_rns.fused` operation. A region with NTT transforms selects the implementation `triton-ntt-fused`, and a region without them `triton-rns-fused`.

## Why it is needed

After [`fhelium-lower-ckks-to-rns`](lower-ckks-to-rns.md), a CKKS operation becomes several residue operations, each of which reads and writes full $[\text{components}, \ldots, \text{rows}, N]$ Tensors in device memory and launches its own kernel. Chains of pointwise residue arithmetic, such as Montgomery conversions, additions, plaintext products and lazy accumulations, are bound by memory traffic and launch count rather than arithmetic. A generated kernel for a region keeps intermediate values in registers or shared memory, reads the region inputs and writes only the values used outside the region. Without fusion, every lowered operation links to its own Backend implementation and makes its own pass over device memory.

## Transformation rules

- Windows: operations of other dialects, existing `fused` regions, coefficient automorphisms and the ModDown stages (`moddown_qp_to_q`, `moddown_ntt_qp_to_q`, `moddown_add_rescale`) close the current window. Materials and tables do not.
- Admissible operations: standard additions, subtractions and negations, plaintext and compressed-plaintext products and additions (dense `add_plaintext` only in the NTT domain), Montgomery conversions, lazy Montgomery additions, key-switch digit products whose key rows for the active Q basis are consecutive, tensor products (weight 2), component extraction and packing, NTT-domain automorphisms whose operand is defined outside the region (the generated kernel gathers that stored operand through the automorphism index table on its first read), and, with `include-ntt`, the four NTT transforms as anchors. Weighted sums are not admitted and run as their own kernels.
- Region constraints: all operands and results of a region use one prime basis (depth and Q/QP); a region holds at most `max-anchors` transforms, and a region with transforms keeps one batch shape across its escaping results and transform inputs.
- Scheduling: within a window, the ready operations are kept ordered by program position. The earliest ready operation that the current region accepts is appended; when none is accepted the region closes and the earliest ready operation starts the next one. Scheduled operations are moved in this order before the window's end.
- Rewrite: a region with at least one arithmetic operation and weight at least `min-operations` becomes a `fhelium_rns.fused` operation whose block clones the region's operations, whose operands are the values defined outside it, and whose results are the values used outside it. Regions of only extraction and packing, and lighter regions, are left as individual operations.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/RNS/Transforms/FuseRns.cpp`. Scheduling is a list scheduler over the dependency graph of each window: each step scans the ordered ready set for the first accepted operation, and the acceptance test with transforms checks the batch shapes of the region's escaping values. The cost is $O(w^2)$ in the worst case for a window of $w$ operations and close to linear when regions accept their next operation early in the ready set. The statistics `regions` and `fused` count regions and operations inside them.

## Example

The final stage of a lowered key switch with an NTT output, followed by a plaintext product.

```mermaid
flowchart LR
    subgraph before[Before]
        direction TB
        MD1["moddown_qp_to_q"] --> A1["add_standard c0"] --> PK1["pack_two_components"] --> NT1["forward NTT"] --> MP1["multiply_plaintext"] --> AL1["add_montgomery_lazy"]
    end
    subgraph after[After]
        direction TB
        MD2["moddown_qp_to_q"] --> F2["fhelium_rns.fused<br/>triton-ntt-fused<br/>add, pack, NTT, product, add"]
    end
    before ~~~ after
```

The ModDown closes the preceding window and stays a separate operation; the operations after it share one basis and one transform anchor and become one region. The component extractions between the ModDown and the addition join the region as well and are omitted from the diagram.

## Options, numerics, and ordering

| Option | Default | Meaning |
| --- | --- | --- |
| `max-anchors` | `8` | NTT transforms per region |
| `min-operations` | `2` | Weight of the smallest region, with a tensor product counting two |
| `include-ntt` | `true` | Admit NTT transforms into regions |

`default_lowering` includes the pass, without options, only when the operation registry holds a `fhelium_rns.fused` implementation whose device types include the device type of a Ciphertext argument; the built-in registry fuses with Triton on CUDA. Without such an implementation, linking would lower every region again operation by operation. Fused regions compute the same residues as their operations and the pass is listed as residue-preserving. It is the last pass of the lowering stage and follows `cse`, so that merged operations are fused once. Linking lowers each region through its fusion implementation and runs the operations of a region that the implementation does not accept one by one.

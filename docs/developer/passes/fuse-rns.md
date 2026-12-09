# `fhelium-fuse-rns`

`fhelium-fuse-rns` groups lowered RNS and NTT operations into `fhelium_rns.fused` regions whose kernels the implementation `triton-fused` generates. A region grows along dataflow: it takes the operations that read its results while the code generator plans it within a per-kernel limit of Montgomery sites. An operation that no region takes then joins a region or group that reads a common operand, where its dataflow allows. Regions and groups of at least two arithmetic operations become `fhelium_rns.fused` operations.

## Why it is needed

After [`fhelium-lower-ckks-to-rns`](lower-ckks-to-rns.md), a CKKS operation becomes several residue operations, each of which reads and writes full $[\text{components}, \ldots, \text{rows}, N]$ Tensors in device memory and launches its own kernel. Chains of pointwise residue arithmetic, such as Montgomery conversions, additions, plaintext products and lazy accumulations, are bound by memory traffic and launch count rather than arithmetic. A generated kernel for a region keeps intermediate values in registers or shared memory, reads the region inputs and writes only the values used outside the region. Without fusion, every lowered operation links to its own Backend implementation and makes its own pass over device memory.

## Transformation rules

- Candidates: an operation is a candidate when its access pattern (`fhelium/access.h`) is one that the generated-kernel capability evaluates (`fhelium/fusion.h`): pointwise arithmetic, component selections and packs, key-switch digit products whose key rows are consecutive, tensor products, permutations through at most the capability's number of index tables, and NTT transforms. Operations that mix residue rows, such as basis conversions, are not candidates.
- Order: the pass chooses the operations of the function body one at a time among those whose operands exist, which gives a topological order that follows program order. When no region is open, the earliest such operation comes next and opens a region when it is a candidate.
- Regions: an open region takes the earliest ready candidate that reads one of its results, directly or through component selections and packs, when the region with it is legal; otherwise the region closes.
- Legality: the fusion plan of the region (`fhelium/fusion_plan.h`) has no error and every planned kernel has at most the Montgomery sites of the selected tier. The plan requires RNS parameters of one prime basis, operands of one row count and ring dimension, and transforms and stored results of one batch shape with a power-of-two ring dimension of at least 256.
- Groups: an arithmetic operation that ends in a region without another arithmetic operation joins, together with the component selections and packs outside regions that produce its operands, the earliest region or group that reads one of their operands, when they can execute at the end of that region or group: their operands are defined before its last member, their other readers follow it, and the region or group with them is legal. They then move behind that member. Otherwise the operation starts a group of its own. Transforms of the outputs of one operation that read one twiddle table, and the automorphisms of both components of a ciphertext in a hoisted key switch, join this way.
- Result: regions and groups of at least two arithmetic operations become `fhelium_rns.fused` operations, and the operations of the body take the chosen order. Regions and groups are consecutive in that order, so they are convex.

The pass reads the residue width and the NTT algorithm of the generated kernels from the cost provider, which the compile pipeline registers for a Target with a CUDA device; without a provider it forms no regions.

## Implementation

The pass is a function pass in `csrc/compiler/lib/Dialect/RNS/Transforms/FuseRns.cpp`. Legality comes from `cost::regionError` in `csrc/compiler/lib/Cost/Fusion.cpp`, which maps the members to a fusion region and plans it; `cost::regionWork` converts the same plan to work-graph nodes for the cost model. The `sites` pass option bounds each generated kernel in a candidate region; the Triton capability independently bounds the plans that its code generator supports. The statistics `regions` and `fused` count regions and operations inside them.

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
        MD2["moddown_qp_to_q"] --> F2["fhelium_rns.fused<br/>triton-fused<br/>add, pack, NTT, product, add"]
    end
    before ~~~ after
```

The ModDown mixes residue rows and stays a separate operation; the operations after it read each other's results and form one region. The component extractions between the ModDown and the addition join the region as well and are omitted from the diagram.

## Options, numerics, and ordering

| Option | Default | Meaning |
| --- | --- | --- |
| `sites` | `72` | Maximum Montgomery sites per generated kernel in a formed region; `sites=100` permits larger regions with fewer launches and longer kernel compilation |

Set the option in a custom lowering pipeline:

```python
from fhelium import compile as fc


def lowering(call):
    default = fc.default_lowering(call)
    return fc.Pipeline(tuple(
        "func.func(fhelium-fuse-rns{sites=100})"
        if entry == "func.func(fhelium-fuse-rns)" else entry
        for entry in default.passes
    ))


compiled = fc.compile(source, lowering=lowering)
```

`default_lowering` includes the pass only when the operation registry holds a `fhelium_rns.fused` implementation whose device types include the device type of a Ciphertext argument; the built-in registry fuses with Triton on CUDA. Fused regions compute the same residues as their operations and the pass is listed as residue-preserving. It is the last pass of the lowering stage and follows `fhelium-cse`, so that merged operations are fused once. Linking prepares each region through its fusion implementation, which generates kernels at the planned grid and warps.

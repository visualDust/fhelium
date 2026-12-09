# Generated kernels, fusion, and NTT execution

`fhelium-fuse-rns` groups the RNS and NTT operations of a lowered function into `fhelium_rns.fused` regions, and the fusion implementation that each region names generates its device kernels. This page describes the fusion regions, modular code generation, and generated NTT execution; [Dialects, capture, and passes](ir-capture-and-passes.md) describes the pipeline before lowering and [Lowering, linking, and the Runner](linking-and-runner.md) the linking and execution of the result.

## From represented operations to kernels

`fhelium-fuse-rns` (`csrc/compiler/lib/Dialect/RNS/Transforms/FuseRns.cpp`) forms the regions, and `fhelium.backend.fusion.FusedRegion` describes one region to its implementation: its distinct input Tensors, its RNS and NTT operations in program order with their attributes and the residue structure registered in `fhelium.ir._operations`, and its outputs. The fusion plan (`csrc/include/fhelium/fusion_plan.h`, bound as `_fhelium_cost.fusion_plan`) divides a region into kernels and fixes each kernel's elements, grid, warps, scratch reads and writes and stored components; the pass checks regions against the same plan, and the cost model prices fused regions from it. `_resources.py` obtains the plan of a region, `_expressions.py` represents component arithmetic, `_pointwise.py` generates modular kernels, `_ntt.py`, `_ntt_codegen.py`, and `_ntt_compiler.py` prepare transform regions, and `_launch.py` owns launch records.

Whole native CKKS implementations remain selectable alongside lowered and generated regions: the `key-switches` option of `fhelium-lower-ckks-to-rns` keeps key switches whole. A generated region can execute several kernels, and native NTT middle stages can participate in that sequence. Fusion changes the execution grouping while retaining equations, effects, external outputs, and the selected numerical representations.

## NTT semantics and selection

The logical NTT operations specify forward or normalized inverse negacyclic transforms and their source/destination residue representations. Their RNS parameter operand and optional table operands are numerical Tensors. Algorithm selection preserves the transform semantics and the ordering consumed by other polynomial operations.

The NTT schedule of a compiled function is the schedule of the device resources' `NttContext`, which `Engine(ntt_backend=...)` selects: linking resolves each `ntt_operands` table description against that context, and the generated and native transforms read its tables. The native algorithm families are compact radix-2 (`radix2_compact`), indexed radix-2 (`radix2_indexed`), and fixed radix (`fixed_radix`). The two compact radix-2 policies differ in twiddle encoding and therefore in table layout; linking never substitutes one layout for another.

## Fusion representation

A region is a convex group of operations that the generated-kernel capability evaluates and whose fusion plan has no error: RNS parameters of one prime basis, operands of one row count and ring dimension, transforms and stored results of one batch shape, and at most 100 Montgomery multiplication sites per kernel. [`fhelium-fuse-rns`](passes/fuse-rns.md) forms regions by greedy merging on estimated device time and makes each a `fhelium_rns.fused` operation whose `implementation` is `triton-fused`. Externally used intermediate results remain results of the region, so fusion does not discard fan-out.

A fused region does not assume that distinct input values have distinct storage; for pure out-of-place arithmetic, aliasing inputs is valid. An implementation that does not accept a region's dtype or device runs its operations one by one through their registered implementations.

## Triton implementations

`fhelium.backend.triton` supplies individual-operation and region implementations:

- `TritonFusionImplementation`, named `triton-fused`, generates the kernels of a region's plan: component-indexed arithmetic kernels, and NTT endpoint kernels with the arithmetic before and after them.

The Backend registry stores these implementations under their names, and linking resolves the name in each region's `implementation` attribute.

### Component expressions and modular arithmetic

Each represented polynomial bundle maps to component expressions evaluated at a batch, prime-row, and polynomial index. Component extraction selects expressions; packing specifies output indexing. These operations need not allocate intermediate tensors. Operand batch broadcasting and input strides are part of the index mapping. Common arithmetic expressions can reuse register values while independently returned arrays retain separate storage.

The generator supports modular addition, subtraction, negation, Montgomery multiplication, plaintext arithmetic, and standard/Montgomery conversion. Ciphertext multiplication lowers to the component expressions

$$
(a_0b_0,\;a_0b_1+a_1b_0,\;a_1b_1),
$$

where products use Montgomery reduction in each prime row. Later compatible CKKS operations continue the same expression graph rather than forcing these three components through a separate intermediate tensor.

For radix $R$ and $k=-q^{-1}\bmod R$, reduction forms

$$
m=(abk)\bmod R,\qquad u=(ab+mq)/R.
$$

The int32 implementation uses $R=2^{32}$ and $q<2^{30}$; int64 uses $R=2^{62}$ and $q<2^{60}$. Integer high/low products and carries implement the wide arithmetic. The result preserves the native operation's canonical or lazy representative, rather than merely agreeing modulo $q$. Lazy additions and subsequent canonicalization retain their defined order.

Key-switch digit products use the same multiplication expressions with a live evaluation-key pair. Key data arrives as Tensor operands; generated-code caches contain layout and expression information, not key contents.

### NTT endpoint execution

A transform is an anchor in the expression graph. Its selected algorithm provides the numerical table layout and synchronized stage intervals. Generated endpoints support compact radix-2 with Montgomery or Shoup root tables, and fixed radix-4/8/16 schedules. Shoup pairs supply a standard root and its unsigned quotient word; their multiplication preserves the Montgomery polynomial payload. Both encodings use live numerical operands and their actual axis strides. Fixed-radix endpoints read the supplied outer-twiddle and root-power tables and retain the selected digit permutation and cyclic butterfly equations. Tiled intervals contain complete digits; a radix-8 tiled interval contains six binary stages, while radix-4 and radix-16 use eight.

The Backend schedules stage dependencies, advancing independent branches before materializing their ready terminal endpoints. A dependent input endpoint can consume several ready producer endpoints in one kernel when their coefficient partitions match. The same scheduling rule handles linear chains and multi-branch joins. The completed coefficients feed the intervening expressions directly. Other consumers and exported intermediate results retain their required storage; incompatible partitions retain a kernel transition and materialized data. Native middle stages provide synchronization across thread blocks.

An indexed schedule retains its supplied butterfly pairings through the existing complete native transform. Its execution plan can combine pointwise expressions before and after that call; the native call owns all transform stages and residue transitions. Automatic fusion requires a generated combination in those surrounding expressions. A manually supplied region can retain a complete native transform without claiming fusion inside it.

Forward standard-input conversion remains part of input loading. Inverse normalization and standard-residue conversion precede consumers of that output. Each exported result is written when its transform dependencies are ready, and temporary storage is released after its last scheduled use. Execution consumes the current input and table Tensors through the lowered schedule.

Lowering records each generated kernel launch with its compiled signature. The Runner loads the kernel's device image and launches it with the current Tensor pointers on the current stream, without Triton's Python launcher or argument specialization. Pointer-alignment specialization is disabled for these generated signatures, allowing valid offset views to retain the same prepared layout. Triton launch hooks and the Triton interpreter do not apply to Runner launches.

Basis extension and rounded rescale/ModDown execute through their selected implementations. Their changed basis and numerical states constrain dependent endpoint grouping. Communication and other effects preserve execution order. Native whole-operation key-switch and rescale paths remain selectable.

## Reuse and intermediate lifetimes

The default pipeline runs `fhelium-cse`, MLIR's `cse` with location fusion, on the CKKS function, which combines operations with the same operands, attributes, and result types; it does not merge independently returned values or cancel transform/inverse pairs. After lowering, linking shares one Tensor between table descriptions that read the same parameters. `fhelium-hoist-rotations` groups rotations of one ciphertext into `rotate_many` operations that share one key-switch decomposition, as described in [Rotation hoisting](../tutorial/rotation-hoisting.md).

## Preparation and measurement

Linking lowers each region once per operand layout and compiles its kernels before the first execution. Prepare the intended workload before timing or CUDA Graph capture.

For integer fusion, compare the specified residue representatives as well as agreement modulo each prime. Whole and lowered algorithms can legitimately choose different lazy representatives when their contracts permit it. Check component indexing, broadcast and offset views, externally used intermediates, and rounding transitions using the owning numerical contract. Measure cold preparation, warmed execution, and launch counts separately to evaluate the effect of a lowering.

[Execution buffers and CUDA Graphs](execution-buffers-and-cuda-graphs.md) describes stable-address capture of native and generated kernels together. The [Compile tutorial](../tutorial/compile-layer.md) provides a runnable callable example, and [Captured IR and pass pipelines](../tutorial/compose-and-execute-compile-pipeline.md) shows the regions of a lowered function.

## Generated NTT kernel size

`TritonFusionImplementation.max_ntt_endpoints` limits how many transform endpoints share one generated kernel. The scheduler retains the selected NTT algorithm, stage order, and numerical tables; cross-kernel dependencies use intermediate Tensor storage. The default (`None`) selects a limit of eight on HIP to bound compiler IR growth and leaves CUDA endpoint merging unbounded. A positive integer overrides this choice. This is a compilation-size policy, not a hardware capacity bound or an assertion of optimal performance.

## Key-switch ModDown rounding

Key switching removes the auxiliary-prime product $P$ from a QP accumulator. For each coefficient, `nearest` computes $\lfloor(x+(P-1)/2)/P\rfloor\bmod Q$ and `floor` computes $\lfloor x/P\rfloor\bmod Q$. Nearest is the default. Both preserve the ciphertext's active Q rows, level, and actual scale.

Eager key switching, rotation, conjugation, relinearization, and grouped rotations accept `moddown_rounding="nearest"` or `"floor"`. The corresponding CKKS operations carry `moddown_rounding`; lowering transfers it to the `rounding` attribute of `fhelium_rns.moddown_qp_to_q` or `fhelium_rns.moddown_ntt_qp_to_q`. An omitted attribute selects nearest. Rotation hoisting groups only rotations with the same rule. Rescale has its own independent `rounding` argument.

```python
rotated = engine.rotate_with_key(ciphertext, rotation_key)
floor_rotated = engine.rotate_with_key(
    ciphertext, rotation_key, moddown_rounding="floor"
)
```

Linking supplies `moddown_half` from the key-switch tables of the device resources, a standard-residue Tensor containing $H\bmod q_i$ and $H\bmod p_j$ for $H=(P-1)/2$, the residues of half the full P product. Floor requires no half-product Tensor.

CPU, CUDA, and HIP dispatch to separate compile-time floor and nearest specializations of the shared ModDown implementation. Nearest adds the supplied offset while loading Q and P residues, eliminating separate shifted-input arrays. In the NTT route, the coefficient correction applies the same offset to its zero-Q input before the forward transform; this preserves equivalence with coefficient-domain ModDown followed by NTT.

Select `floor` when reproducing earlier floor-based results.

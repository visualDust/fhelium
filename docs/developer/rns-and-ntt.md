# RNS and NTT architecture

FHElium represents large CKKS moduli as dense residue rows and uses NTT-domain pointwise arithmetic for polynomial multiplication. Correctness depends on mapping every compact active row to the correct configured modulus and transform parameters.

## Prime pool and chain bases

The prime ID of a prime is its position in the prime pool `parameters.primes`. The built-in presets list the chain primes first and the spare primes, which supply key-switch auxiliary rows, after them:

```text
chain prime IDs: parameters.chain.prime_ids
spare prime IDs: parameters.spare_prime_ids
```

A chain basis $B_d$ is the increasing prime-ID tuple `parameters.chain[d]`, and a QP basis appends the auxiliary prime IDs of the key layout:

```text
Q_d  = [parameters.primes[i] for i in parameters.chain[d]]
QP_d = Q_d + [parameters.primes[i] for i in parameters.key_layout(parameters.chain[d]).auxiliary_ids]
```

A rescale drops $D_d=B_d\setminus B_{d+1}$ and restores $R_d=B_{d+1}\setminus B_d$; a suffix chain restores no prime. RNS parameter tables for a contiguous run of prime IDs are views of the dense parameter tensor; QP bases and other prime sets are gathered.

```mermaid
graph TB
    L0[B0 = chain primes]
    L1[B1 = chain[-2]]
    L2[B2 = chain[-3]]
    QP[B1 plus auxiliary P rows]
    L0 -->|rescale| L1 -->|rescale| L2
    L1 -->|ModUp| QP
    QP -->|ModDown| L1
```

The dense tensor is compact at the current level, while `prime_ids` and runtime layout map each row to its parameter rows.

## Placement-independent layout

`RnsLayout` describes:

- active Q or QP prime IDs;
- level-specific row counts and parameter slices;
- hybrid decomposition digit rows;
- stable level-zero key-digit indices;
- component-relative digit row IDs.

An SPMD workload selects subsets of the layout's prime IDs for each rank.

## RNS and NTT contexts

`RnsContext` binds the residue number system (RNS) layout to device-resident arithmetic parameters. It provides:

- standard/lazy modular add/subtract;
- Montgomery multiply and conversions;
- row selection and extension/reduction helpers;

`NttContext` composes one `RnsContext` and owns the selected number theoretic transform (NTT) policy, device tables, prepared numerical calls, and forward/inverse transform methods. The two contexts share the native parameter tensor because the native NTT application binary interface reads both RNS parameters and inverse-transform normalization from that tensor. Linking reads the context-owned numerical tables that lowered operations describe as `fhelium_rns.table` values. The selected implementation consumes those tensors directly.

A caller or lowering supplies the physical basis role and any internal digit-row mapping. A native operator must not infer a global prime solely from an ambiguous local row count.

## Hybrid-digit extension

`fhelium::rns::hybrid_modup_digit` extends one coefficient-domain digit into QP Montgomery residues using the Garner and basis-extension tensors of that digit in its table. For source primes $q_0,\ldots,q_{w-1}$, Garner decomposition produces mixed-radix digits $d_j$, and each destination row evaluates $R_p\sum_j d_j\prod_{i<j}q_i\pmod p$. The operation preserves the ordered modular arithmetic and lazy-residue representation of the separate native decomposition and extension operations.

CUDA multi-prime digits use a coefficient tile that retains the Garner digits in shared memory while destination rows consume them. The shared-memory extent must fit 48 KiB. Single-prime digits, CPU/HIP execution and larger extents use the separate decomposition and extension operations. The same native function serves whole CKKS implementations and lowered `HybridModUpDigitOp` operations.

## Linear CRT lifts

`CrtBasisExtendOp` evaluates a supplied source-normalization vector and coefficient matrix into target Montgomery residues. For a digit product $D=\prod_i q_i$, define $D_i=D/q_i$ and $u_i=D_i^{-1}\bmod q_i$. Let $a_i=\mathrm{source}_i\bmod q_i$ after canonicalizing each lazy source word. The raw lift is $L=\sum_i a_iD_i u_i$; the normalized lift is $L=\sum_i(a_i u_i\bmod q_i)D_i$. Both agree with the source residues, but differ from the canonical Garner lift by integer multiples of $D$. The normalized lift satisfies $0\le L<wD$ for $w$ source rows; the raw lift does not have that bound.

The six parameter Tensor operands, in addition to the source Tensor, contain source and target RNS parameters, the matrix, target reciprocals, source normalizers and source reciprocals. Matrix entries include one target Montgomery factor. Source words lie in $[0,2q_i)$, matrix entries and normalizers are canonical, and reciprocals equal $\lfloor2^{64}/q\rfloor$. The CUDA int32 implementation supports primes below $2^{30}$, canonicalizes source words, optionally normalizes them and reduces dot products in blocks of at most sixteen terms. Allocating and output-buffer forms share the same kernel. Other supported layouts and word formats use ordinary RNS primitives; the portable output-buffer path requires storage separate from all read operands. Tables remain read-only and live.

## NTT-domain rotation sums

A rotation sum with NTT/Montgomery inputs applies each supplied Galois permutation in that domain. The ordinary $c_0$ contributions and identity terms remain in NTT form; only each nonzero rotation's $c_1$ is inverse-transformed for key switching. The unrounded QP key products and ordinary contributions then enter the existing shared quotient. Whole-operation execution and logical lowering consume the same permutation tensors and retain the same rescale group, scale transition, and rounding choice.

## Implementation path

`fhelium.eager.Engine` creates its Q/P chain and immutable `RnsLayout` once. When a call first selects a local device, the Engine creates one `RnsContext` that binds this shared layout to device-resident Montgomery parameters and one composing `NttContext`. NTT construction selects the transform policy and builds its device tables. Context methods prepare the corresponding numerical calls through the shared NTT operation layer. Arithmetic calls then pass tensor views through generated wrappers to the shared PyTorch operator schemas.

```mermaid
graph TB
    ENG[eager Engine]
    RNSCTX[RnsContext]
    NTTCTX[NttContext]
    LAYOUT[RnsLayout]
    PARAM[RnsParameterStore<br/>aligned parameter views]
    PLAN[NTT policy + host plan]
    TABLE[Typed device tables]
    BACKEND[Prepared algorithm-specific NTT calls]
    WRAP[Generated rns_ops / ntt_ops wrapper]
    DISP[torch.ops + PyTorch dispatcher]
    CPU[C++ CPU implementation]
    CUDA[CUDA implementation]

    ENG --> RNSCTX
    ENG --> NTTCTX
    NTTCTX --> RNSCTX
    RNSCTX --> LAYOUT
    RNSCTX --> PARAM
    NTTCTX --> PLAN --> TABLE --> BACKEND
    PARAM --> WRAP
    BACKEND --> WRAP --> DISP
    DISP -->|CPU| CPU
    DISP -->|CUDA| CUDA
```

For an operand with `k` compact active limbs, `RnsContext` selects a zero-copy parameter view with exactly `k` columns for the supplied physical basis. `NttContext` uses that row mapping while slicing its transform tables before invoking an operator. The registered C++ implementation validates the supplied Tensor axes and device.

## Transform semantics and execution policies

```mermaid
graph TD
    P[NTT schedule selection]
    P --> I[Indexed radix-2]
    P --> C[Compact radix-2]
    P --> R[Compact power-of-two radix]
    I --> I1[CPU production and cross-device baseline]
    I --> I2[stored indices and twiddles]
    C --> C1[two passes per transform]
    C --> C2[Montgomery or Shoup32 twiddles]
    R --> F[strict fixed radix]
    F --> F1[radix-4 / radix-8 / radix-16]
```

For a primitive $2N$-th root $\psi$ modulo prime $q$, the negacyclic transform represents polynomial evaluations

$$
\widehat a_k=\sum_{j=0}^{N-1}a_j\psi^{(2k+1)j}\pmod q.
$$

Forward and inverse schedules preserve the evaluation ordering expected by pointwise multiplication and automorphism operations; inverse execution includes $N^{-1}$ normalization. Input/output Montgomery conversions are separately specified by the selected transition. `backend/ntt/operations.py` prepares these transitions through algorithm-specific executors, while `backend/ntt/_selection.py` selects compatible policies from represented facts. The policy names are defined in `fhelium/config/ntt.py`.

Every name describes a complete policy, and one immutable policy variant supplies only the factors meaningful to its algorithm family. The policy registry distinguishes indexed radix-2 execution, compact radix-2 execution with a selected twiddle encoding, and strict fixed-radix variants.

### Indexed plans

The sole indexed policy, `radix2_indexed`, stores twiddle/index tables. It is the CPU production backend and the cross-device validation baseline for compact CUDA policies. CPU processes each stage with parallel work across batch rows, limbs, and butterflies; CUDA launches one radix-2 stage at a time. Expanded twiddles store only the nontrivial odd lane.

Indexed schedules are structural execution data. Table preparation validates that every stage partitions the $N$ coefficients into disjoint butterfly pairs. Their index values and layout remain fixed for the lifetime of prepared execution; violating this precondition is undefined behavior. Changing a schedule requires preparing it again. Twiddles and RNS parameters remain live numerical Tensor inputs.

`prepare_ntt_tables` validates forward and inverse schedules before copying them to the execution device. Periodic plaintext preparation validates its shorter $U$-point schedule in the same way. Native indexed transforms retain their Tensor shape, dtype, device, and alias checks, but do not rescan schedule contents on each call. Callers constructing custom schedules for direct native or Backend execution validate them during preparation:

```python
from fhelium.native.wrapper import ntt_ops

ntt_ops.validate_indexed_schedule(even_indices, odd_indices, ring_dimension)
```

### Compact plans

Compact policies retain one $N$-entry twiddle row per prime and derive butterfly indices in the kernel. They are GPU backends. The two compact radix-2 policies are `radix2_compact`, the CUDA default, and `radix2_compact_shoup32`; they execute the same schedule and differ only in twiddle encoding. CPU contexts and native CPU selection use `radix2_indexed`.

Plan objects are temporary construction values. `NttContext` retains the resulting `IndexedRadix2Tables`, `CompactRadix2Tables`, or `CompactPowerOfTwoRadixTables` package on its selected device. Indexed tables can reside on CPU or CUDA; compact table packages currently reside on CUDA.

`radix2_compact_shoup32` sets `twiddle_encoding="shoup32"` and requires CUDA int32 residues. The table layout is `[prime, N, 2]`: each pair stores the standard root and the uint32 bit pattern of its Shoup quotient, `floor(root * 2**32 / q)`. Ciphertext payloads remain Montgomery residues. The default Montgomery table layout remains `[prime, N]`; preparation returns the selected ready-to-consume encoding, without a second unconditional Montgomery conversion. Shoup tables require twice the root-table storage. Native transforms and generated NTT endpoints consume these pairs with their supplied strides; generated endpoints combine surrounding arithmetic with the same stage partitions used for Montgomery tables. Policy comparisons include complete-workload execution and table residency.

Complete compact inverse transforms apply inverse normalization and the requested residue conversion in the final butterfly store. The fixed-radix stage-range operation remains unnormalized, so composing partial ranges does not normalize twice.

## Two-pass compact radix-2 execution

For $N=2^L$ with $L \ge 8$, a compact radix-2 transform reads and writes each prime row twice. Let $A=\lfloor L/2 \rfloor$. The forward decimation-in-frequency transform runs stages $[0, A)$ in a column pass and stages $[A, L)$ in a contiguous pass; the inverse decimation-in-time transform runs stages $[0, L-A)$ contiguously and $[L-A, L)$ by columns.

```mermaid
flowchart LR
    G1[global row] --> CP[column pass: A stages on 2^A coefficients spaced 2^L-A apart] --> G2[global row] --> TP[contiguous pass: L-A stages on 2^L-A adjacent coefficients] --> G3[global row]
```

A column tile holds the $2^A$ coefficients of one butterfly column for several adjacent columns, so global loads and stores remain coalesced. A contiguous tile holds $2^{L-A}$ adjacent coefficients. Within a pass, each thread executes three radix-2 stages on eight coefficients in registers, and the tile is exchanged through shared memory between these rounds. The launch grid places the batch dimension inside the prime-row dimension, so the batches of one row execute adjacently and share that row's twiddles in L2.

Butterflies, twiddle indices and lazy intervals follow the per-stage compact schedule. Both twiddle encodings therefore produce identical residues, and the pass partition does not change results. Fused forward variants deliver the final pass through an output functor: `forward_ntt_to_montgomery_compact_add_scaled_` adds a scaled NTT-domain operand, and `forward_ntt_montgomery_compact_keyswitch_accumulate_` multiplies by key digits and accumulates both key-switch components.

Generated Triton NTT endpoints use the same two stage intervals. Each interval becomes one kernel whose prologue or epilogue carries the surrounding pointwise arithmetic. The number of coefficients per program decreases with the number of coefficient operands loaded by that program, which bounds register use for endpoints that combine many inputs.

## Genuine power-of-two radix transforms

This algorithm family has one shared mathematical plan, typed table package, backend, and native ABI for strict fixed-radix policies. Its dedicated radix-4, radix-8, and radix-16 CUDA butterflies have a distinct implementation identity from the two-pass compact radix-2 kernels.

The strict policies are `radix4_compact`, `radix8_compact`, and `radix16_compact`. Every transform digit has exactly that radix. Consequently, they require `logN` to be divisible by 2, 3, and 4, respectively; configuration rejects an incompatible ring before any plan or GPU table is built. In particular, `radix16_compact` rejects `logN = 14`. The function `fhelium.compatible_ntt_backends(logN)` returns only names valid for a given ring dimension.

Forward digits use decimation in frequency (DIF); inverse digits use the dual decimation-in-time (DIT) order.

For one radix-$R$ digit, the plan chooses an outer root $\beta$ for each group and a fixed primitive $R$-th root $\zeta_R$. The forward butterfly evaluates

$$
Y_l = \sum_{k=0}^{R-1} X_k
      \left(\beta\,\zeta_R^{\operatorname{bitrev}(l)}\right)^k.
$$

The table stores $\beta^1,\ldots,\beta^{R-1}$ for every digit group. Across a complete transform these outer twists total exactly $N-1$ values per prime. The fixed cyclic-root table contains only 4, 8, or 16 values per prime. The resulting table extent is $O(N)$.

Radix-4 uses a dedicated four-point cyclic NTT butterfly. Radix-8 uses a dedicated 2x4 Cooley--Tukey butterfly: two radix-4 transforms, fixed $\zeta_8^u$ coupling, and one combine step. Radix-16 uses a dedicated 4x4 Cooley--Tukey butterfly: four radix-4 column transforms, the fixed radix-16 coupling matrix, and four radix-4 row transforms. These dedicated butterflies operate independently of radix-2 stage schedules and twiddles. Inverse DIT executes the dual fixed-width digit order, applies inverse cyclic roots, and then the inverse outer twist; the usual single $N^{-1}$ epilogue remains unchanged.

Shared-memory capacity and the production fusion level are recorded by the native CUDA implementation. The compiled maximum and current production default are both eight transform bits, corresponding to a maximum 256-coefficient physical tile. Production Torch operators use this compiled choice directly.

For an eligible strict schedule, the forward launcher chooses the largest suffix of complete radix digits whose widths fit the native default; the inverse launcher chooses the corresponding dual prefix. A realized selection may cover fewer than eight bits because a digit is never split merely to fill the budget. The selected digits execute consecutively after one coalesced tile load and before one coalesced store, while preserving the digit-bit-reversed intermediate layout after every individual DIF digit.

The eight-bit tile fits two complete radix-16 digits or four radix-4 digits and uses two 256-element shared buffers (4 KiB for int64 residues). A smaller budget cannot contain two complete radix-16 digits; larger tiles change shared-memory requirements, synchronization, and available CUDA thread-block parallelism. Evaluate those trade-offs on the complete workload before changing the production choice.

The genuine-radix public names identify one strict-radix policy whose native implementation includes shared fusion. Result provenance should still record the FHElium version in case internal tuning changes.

This genuine-radix locality optimization assigns one worker to each radix-4 four-point tuple. Radix-8 and radix-16 use four-worker groups to evaluate their 2x4 and 4x4 factorizations through shared scratch space, reducing each worker's live register vector. A separate `fhelium_ntt_diagnostic_ops` namespace accepts a specified `shared_memory_log_n` override for correctness tests and cross-GPU profiling; the production backend never calls that namespace.

The supported schedules are:

| `logN` | compatible strict genuine-radix schedules |
|---|---|
| 14 | $4^7$ |
| 15 | $8^5$ |
| 16 | $4^8$, $16^4$ |
| 17 | none |

The power-of-two radix kernels may choose a different representative in the lazy $[0,2q)$ interval than sequential radix-2 because modular additions are associated differently. Forward results are therefore congruent modulo $q$, rather than necessarily bit-for-bit equal as signed integers. Standard-range inverse outputs are equal and all domain and representation states are unchanged.

The CUDA default is `radix2_compact`. Radix-4/8/16 trade transform digits and launches against register pressure and fixed-root arithmetic; compare full CKKS workloads when evaluating another default.

## Representation invariants

Backend methods must preserve the declared transitions:

```mermaid
flowchart LR
    CS[Coefficient / standard]
    FWD[Forward NTT]
    NM[NTT / Montgomery]
    POINT[Pointwise Montgomery arithmetic]
    INV[Inverse NTT]
    OUT[Coefficient / standard<br/>or another named output form]

    CS --> FWD --> NM --> POINT --> INV --> OUT
```

NTT domain and Montgomery form are separate metadata dimensions even when a valid public NTT ciphertext uses both.

## Batch axes and the native RNS ABI

Public RNS operands use `[..., limb, coefficient]`. A full ciphertext uses `[component, *batch, limb, coefficient]`. Numerical implementations may select components or supply a component bundle to an operator whose ABI supports that prefix; the called schema determines which axes may be collapsed.

Native transform and basis-conversion helpers collapse only that homogeneous batch prefix into a zero-copy flattened view:

```text
[*batch, limb, N] -> [B_flat, limb, N]
```

For an unbatched component, `B_flat=1`. RNS parameters retain their independent `[parameter, limb]` layout and are never interpreted as message batches. The owning operation determines whether components or hybrid digits are separate arguments or part of an accepted homogeneous prefix; their mathematical roles remain distinct after flattening.

The collapse uses a zero-copy `view`. A caller that creates a non-collapsible layout must expose its repacking step. Two-operand elementwise operators instead broadcast the operand batch shapes as in `torch.broadcast_shapes` and expand both operands to the result batch shape as metadata-only views. Their kernels map a flattened result batch index $b$ to each operand's storage offset $\sum_k \lfloor b/\mathrm{inner}_k\rfloor \bmod \mathrm{size}_k\cdot\mathrm{stride}_k$ over the operand's stored batch axes (`csrc/ops/common/rns_broadcast.h`); repeated axes have stride zero and adjacent contiguous axes merge, so `[16, 8]` against `[16, 1]` uses one stored axis and no operand is copied.

## High-risk layout and state cases

Whenever row mapping, tables, or kernels change, test:

- the first and a middle chain basis;
- the final legal active row configuration;
- one-row/singleton digit paths;
- Q and QP bases;
- compact current rows versus global parameter offsets;
- multiple `logN` values;
- indexed and compact families;
- both compact twiddle encodings and indexed execution;
- every compatible strict radix-4, radix-8, and radix-16 schedule;
- batched/component tensor axes;
- partial-limb inputs only where the operation supports them.

## Performance methodology

Benchmark NTT policy at three layers:

1. forward/inverse microbench for configured shapes and active rows;
2. CKKS operators that use the transforms;
3. complete workloads with keys, memory, and launch policy.

Do not promote the fastest transform on the first chain basis automatically to every basis or workload.

## Continue

- [Multiplication, key switching, and rescale](multiplication-keyswitch-rescale.md)
- [Tensor materials and operation preparation](materials-and-preparation.md)
- [Generated kernels and fusion](compiled-execution-and-kernels.md)
- [Native operator workflow](native-operator-workflow.md)
- [Configuration and modulus chain](../concepts/ckks/context-and-modulus-chain.md)
- [CKKS cost model](../concepts/performance/cost-model.md)

## Source map

| Responsibility | Source |
| --- | --- |
| RNS chain, layout, and hybrid digit identity | `fhelium/backend/rns/{chain,layout,decomposition}.py` |
| Parameter materialization and aligned views | `fhelium/backend/rns/{montgomery,parameters,runtime}.py` |
| NTT policy definitions | `fhelium/config/ntt.py` |
| Host table construction and typed device tables | `csrc/tables/`, `fhelium/backend/ntt/tables.py` |
| Python NTT executors | `fhelium/backend/ntt/executors/` |
| RNS schemas and CPU/CUDA implementations | `csrc/ops/rns/` |
| NTT schemas and CPU/CUDA implementations | `csrc/ops/ntt/` |
| Shared modular helpers | `csrc/ops/common/` |
| Focused correctness and policy tests | `tests/backend/test_ntt_backend.py`, `tests/native/test_native_operator_invariants.py` |

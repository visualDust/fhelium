# CKKS workload cost model

Performance work begins with a real evaluator and a decomposition of its measured cost.

## Cost structure of packed linear workloads

A common diagonal formulation is:

$$
y=\sum_i p_i\odot\operatorname{Rot}(x,s_i).
$$

Its dominant costs can include:

```mermaid
mindmap
  root((CKKS workload cost))
    rotations
      automorphism
      key switch
      ModUp and ModDown
    transforms
      forward and inverse NTT
      table traffic
      kernel launches
    key material
      QP tensors
      device residency
      movement
    memory
      prepared plaintexts
      rotated outputs
      temporaries
    orchestration
      Python and dispatcher launches
      synchronization
      collectives
```

A small plaintext pointwise multiply can be surrounded by a much more expensive rotation/key-switch path.

## Optimize from the highest useful layer

```mermaid
graph TB
    A[Algorithm and packing]
    B[CKKS schedule]
    C[Execution and residency]
    D[Distributed partition]
    E[RNS and NTT backend]
    F[CUDA kernel]
    A --> B --> C --> D --> E --> F
```

Higher layers often change total work more dramatically:

- Packing determines the number of rotations and diagonals.
- Scheduling determines rescale/relinearization placement and reuse.
- Execution determines launch and transfer overhead.
- Distribution determines communication and key replication.
- Backend policy determines transform tables and stage grouping.
- Kernel work determines occupancy, memory traffic, and local arithmetic.

Move to a lower layer when measurements show that it controls the target workload.

## Main optimization mechanisms

| Mechanism | Removes or changes | Adds or risks |
| --- | --- | --- |
| Late relinearization | Repeated key switches across compatible triplets | Larger three-component live state |
| Operation-ready plaintexts | Repeated encode/lift/NTT preparation | Larger persistent weight footprint |
| Reused NTT operands | Repeated transforms of fixed operands | Level/state coupling |
| NTT-domain product accumulation | Per-term inverse transforms in additive PT×CT regions | Quotient-rounding and output-representation constraints |
| NTT grouping/compact tables | Launches and table/global-memory traffic | Registers, occupancy, index arithmetic |
| Rotation hoisting | Repeated decomposition/ModUp/NTT prefix | Hoist temporaries and output memory |
| CUDA Graph segments | Repeated host/dispatcher submission | Fixed signatures, Graph pool memory, per-segment capture time |
| Shared arena | Sum of per-function temporaries | Executions on one device ordered on the arena |
| Budget-constrained residency | All-resident CUDA footprint | Host-to-device (H2D) traffic and event coordination |
| Multi-GPU partition | Rank-local dominant work | Communication, imbalance, key placement |
| Minimal keyset | Key memory and movement | Possible extra operations with decomposition |

Each mechanism has a shape-, level-, platform-, and workload-dependent crossover.

## Hoisting has a memory curve

Multiple rotations can share preparation that depends only on the input component, but each step still needs its own automorphism, direct key products, ModDown, and output storage.

```mermaid
graph LR
    SMALL[small hoist chunk]
    LARGE[large hoist chunk]
    SMALL --> S1[lower live memory]
    SMALL --> S2[repeat shared prefix more often]
    LARGE --> L1[better preparation amortization]
    LARGE --> L2[higher temporary and output peaks]
```

Chunk size is a workload policy. Measure latency and peak memory together.

## Homogeneous batching has a working-set crossover

A homogeneous batch adds independent-message dimensions while keeping one level, scale, polynomial domain, modulus basis, device, dtype, and component count. The public ciphertext layout keeps its structural component axis first, followed by `*batch`, limb, and polynomial-index axes. Message batch axes are distinct from RNS limbs, ciphertext components, hybrid-decomposition digits, and distributed ranks.

Batching can reduce launches and expose parallel work, but it also multiplies the tensors active inside NTT, automorphism, ModUp, key accumulation, ModDown, and result assembly. For one extended key-switch digit with flattened batch size $B$, $L_{QP}$ active prime rows, ring dimension $N$, and $w$ bytes per residue, its payload size is:

$$
W_{digit}=B\,L_{QP}\,N\,w.
\qquad w=4\text{ for int32},\quad w=8\text{ for int64}.
$$

The full active set is larger because transforms read and write data while keys, accumulators, temporaries, and outputs are live. Once that set exceeds effective cache capacity, a larger batch can replace cache reuse with DRAM traffic and become slower than a per-message loop. Later CKKS levels use fewer Q rows, so the crossover may reverse without changing `N` or `B`.

Two cache regimes are useful when interpreting the crossover:

```text
B1 fits, B2/B4 spills:
    batching introduces a fit-to-spill transition and can regress abruptly

B1 already streams beyond cache:
    increasing B does not create the same new transition; backend structure,
    occupancy, bandwidth, and launch count determine the relative result
```

For example, 19 prime rows at $N=32768$ and eight bytes per residue occupy 4.75 MiB per digit and batch member. Against a 6 MiB cache, that payload approaches capacity at $B=1$ and exceeds it at $B=2$. A 39-row digit at $N=65536$ occupies 19.5 MiB even at $B=1$. These cases begin in different cache regimes; the complete active set also includes keys, tables, accumulators, and outputs.

```mermaid
graph LR
    B[larger B]
    A[amortized launches]
    P[more parallel work]
    W[larger active QP working set]
    C{cache-capacity and bandwidth threshold}
    G[batch wins]
    L[loop wins]
    B --> A --> G
    B --> P --> G
    B --> W --> C
    C -->|fits sufficiently well| G
    C -->|crosses effective capacity| L
```

This is why B1 compatibility, operator speedup, workload speedup, and peak memory are separate measurements. The application selects batching or looping from those measurements while FHElium preserves either value layout.

CUDA Graph and homogeneous batching also overlap as launch-amortization mechanisms. Batching reduces the number of launches by operating on a larger message tensor; graph replay reduces host submission gaps while preserving a loop's smaller per-message working set. A batching win under eager execution can therefore become a loop win when both paths are captured. The valid comparison is batch graph versus loop graph, with graph capture and retained memory reported separately from replay latency.

## Compilation and compact materials change different costs

Compile can share rotation preparation, lower whole CKKS operations into RNS and NTT operations, and fuse compatible residue arithmetic into generated regions. These changes affect operation count, temporary storage, and device work. A native Runner executes the linked schedule without Python dispatch per operation, and CUDA Graph replay of its segments further reduces host submission overhead for a fixed sequence. The wall-clock benefit depends on whether device execution, submission, data transfer, or synchronization limits the workload.

A compiled callable has three time components: the first call, which runs capture, the pass pipeline, lowering, linking, and kernel compilation or a cache load; the second call, which captures the Graph segments; and the steady call, which replays them. Its device memory consists of its materials, its output region, and its share of the device's compiled execution memory, the shared arena and Graph pool, which grows to the largest single requirement among compiled functions on the device rather than their sum. A result that the caller keeps across the next call costs one device copy.

A generated region can launch several kernels. In particular, a fused NTT region can use generated endpoint stages and native middle stages. Region count, kernel count, and elapsed device time therefore describe different parts of the cost model. Retaining a whole operation can also keep a streaming implementation that limits the lifetime of intermediate digits.

Compressed plaintext reduces the stored payload for a represented polynomial from $L\,N\,w$ to $L\,U\,w$ bytes, plus implicit row values for sparse layouts, where $U<N$. Arithmetic still computes a full ciphertext result. A smaller plaintext working set can reduce memory traffic and improve cache use, while rotation keys and ciphertext intermediates may remain dominant. [Value representations](../ckks/value-model-and-identity.md) defines compact storage, and [Compile pipeline](../compile-pipeline.md) describes lowering and implementation selection.

## NTT grouping has workload-dependent optima

Executing several radix-2 stages per launch reduces launches and global-memory round trips; the number of stages held per tile determines register pressure, shared-memory use, and occupancy, which interact with the active row count.

The best backend depends on:

- ring dimension;
- active level/row count;
- transform batch shape;
- GPU architecture;
- table footprint and traffic;
- surrounding workload and graph capture.

A policy name such as `radix2_compact_shoup32` identifies one execution strategy. Controlled measurements determine its ranking, and direct-radix algorithms retain separate implementation identities.

## Gather requests and sector traffic

A gather reads source elements through an index table. Its description counts each distinct 128-byte source line and each distinct 32-byte source sector once per thread block. For gather stream $g$, let $q_g$ be the line-request count and $c_g$ the sector bytes. The platform capabilities `compute.capabilities.l2_request_rate` and `compute.capabilities.l2_sector_rate` give the request throughput $R_q$ in requests/s and the sector throughput $R_s$ in bytes/s. Target exposes them as `devices.gpu.l2_request_rate` and `devices.gpu.l2_sector_rate`.

The gather's L2 service time combines request processing and sector movement:

$$
t_{g}=\frac{q_g}{R_q}+\frac{c_g}{R_s}.
$$

Ordinary read streams, including the index table itself, use the sequential L2 read bandwidth $B_{2,r}$. The kernel's bandwidth term combines their sector traffic with the gather service times:

$$
t_m=\max\left(t_{\mathrm{DRAM}}+t_{\mathrm{L2}},\;\sum_{s\in\mathrm{ordinary}}\frac{c_s}{B_{2,r}}+\sum_{g\in\mathrm{gather}}t_g\right).
$$

Here $t_{\mathrm{DRAM}}$ and $t_{\mathrm{L2}}$ account for read and written bytes at the respective bandwidths, using the cache-reuse estimate. Kernel time takes the maximum of the scaled compute term, the scaled bandwidth term, block dispatch plus load latency, and the kernel-family latency floor, then adds launch or Graph-node overhead. Thus a gather rate changes the prediction when its service time controls the bandwidth term and that term controls kernel time.

Both rate fields are optional. An unknown request rate contributes zero request time; an unknown sector rate uses the sequential L2 read bandwidth. Calibration fits the two rates against the complete hardware prediction across multiple ring dimensions and Galois permutations, with another ring dimension and an additional permutation held out to measure prediction error.

## Multi-GPU time model

For additive-term parallelism, a useful first approximation is:

$$
T_p \approx T_{local}/p
      + T_{input}
      + T_{key\ provisioning}
      + T_{reduction}
      + T_{imbalance}
      + T_{startup}.
$$

Data parallelism tends to scale most simply because requests are independent. Additive-term parallelism can move communication to the beginning and end phases. Limb parallelism pays repeated complete-row reconstruction whenever the next operation cannot be row-local.

Topology, per-rank key footprint, and the synchronization rule determine the scope of a distributed timing result.

## Platform routes and transfer cost

A platform is a graph of compute instances, memories, fabric nodes and physical link segments. A component describes one device model and power limit; instance overrides represent differences among otherwise equal devices. A Target is the single-device compilation view of that graph. The view supplies the compute and memory properties read by device-local planning passes, while transfer costing reads the routes between memory nodes.

A route specifies its ordered physical segments, a fixed time $t_0$ and an endpoint rate limit for each transfer mode. Each physical segment constrains forward traffic, reverse traffic and their combined total while both directions carry active transfers; an unknown capacity imposes no constraint. An isolated route's effective rate $B$ is the minimum of its endpoint rate and every traversed directional capacity, and its transfer cost for $n$ bytes is $t_0+n/B$. Host routes distinguish pinned and pageable modes; GPU-pair routes distinguish direct peer transfer and host staging. CPU-to-memory routes distinguish read, write and copy access. Changing a segment capacity changes every affected route's effective rate.

Concurrent payload transfers share these capacities according to max-min fairness: rates increase equally until an endpoint or segment constraint binds, then unconstrained flows continue increasing. Rates and the active total constraints are recomputed when a transfer starts or ends. A total constraint below a directional capacity represents bidirectional interference while preserving the isolated single-direction rate. A route's fixed interval precedes its payload phase. Calibration assigns a concurrent observation only to an isolated physical resource or an observationally equivalent class of serial segments. Field provenance distinguishes discovered, nominal, calibrated, class-inherited and supplied values.

Descriptions record copy direction, source and destination device identities, host NUMA location and host allocation kind. CPU timing combines measured arithmetic throughput with access costs through the selected NUMA memory route. Kernel memory traffic and copy-engine traffic currently have separate DRAM cost models.

## Numerical limits are performance constraints

Scale, active modulus, input amplitude, and summation width interact:

```mermaid
graph LR
    S[higher scale]
    P[more fractional precision]
    H[less integer headroom]
    W[modular wrap risk]
    Q[more Q bits]
    CAP[more modular headroom]
    M[larger values and keys]
    S --> P
    S --> H --> W
    Q --> CAP
    CAP -->|permits larger scale| S
    Q --> M
```

A valid performance comparison preserves the required value state, stays within the intended numerical range, and meets the justified output-error criterion.

## Measurement layers answer different questions

```mermaid
graph TB
    K[Kernel microbenchmark]
    O[CKKS operator benchmark]
    W[Complete workload]
    D[Distributed end to end]
    K --> O --> W --> D
```

| Layer | Good question | Invalid overclaim |
| --- | --- | --- |
| Kernel | Which NTT/RNS implementation is faster for this shape? | The application has the same speedup |
| Operator | What dominates rotate, rescale, or relinearize? | Distributed scaling is solved |
| Workload | How do packing, hoisting, graph, and memory combine? | One kernel caused all gains |
| Distributed | What are compute, communication, imbalance, and memory? | Every topology behaves identically |

## Measurement identity

A reproducible report records:

- GPU model/count/topology, driver, PyTorch, and CUDA;
- FHElium version/commit and source or installed wheel;
- preset, `logN`, level, scale, Q/P row counts;
- NTT backend and grouping policy;
- warmup, measured runs, and statistic;
- synchronization and event-completion rule;
- whether setup, keygen, encryption, and decryption are timed;
- hoist chunk, graph mode, rank count, and partition;
- peak allocated and reserved memory;
- decrypt error and expected tolerance.

## Bottlenecks and corresponding mechanisms

```mermaid
flowchart TD
    P[Profile complete correct workload]
    Q1{rotation or key switch dominates?}
    Q2{NTT traffic or launches dominate?}
    Q3{host submission dominates?}
    Q4{CUDA memory dominates?}
    Q5{independent or additive work exists?}
    P --> Q1
    Q1 -->|yes| H[hoisting, direct keyset, schedule]
    Q1 -->|no| Q2
    Q2 -->|yes| N[backend and grouping ablation]
    Q2 -->|no| Q3
    Q3 -->|yes| G[compiled CUDA Graph segments]
    Q3 -->|no| Q4
    Q4 -->|yes| R[prepared-state audit and budget-constrained residency]
    Q4 -->|no| Q5
    Q5 -->|yes| M[choose a multi-GPU partition strategy]
    Q5 -->|no| A[revisit packing or kernel design]
```

A controlled comparison holds the cleartext calculation and required value state fixed while varying the mechanism under study. The resulting latency, throughput, and memory changes describe that mechanism within the stated measurement conditions.

## Related concepts

- [Residency lifetimes](../execution/residency-lifetimes.md)

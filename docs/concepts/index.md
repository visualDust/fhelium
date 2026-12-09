# Concepts

Concepts explain the mental models that remain useful across APIs and implementations. FHElium's foundation consists of two usage models, shared CKKS value and operation semantics, and registered implementations. Eager evaluates one requested operation at a time. Compile captures the Engine operations of a Python function as an MLIR module, transforms it with a pass pipeline, and links it into an exec schedule that a native Runner executes.

## Core model

```mermaid
graph TB
    APP[Application or research tool]
    VALUES[Public values and CKKS state]

    subgraph Eager
        ENGINE[Engine call]
        TRANSITION[Immediate operation transition]
        ENGINE --> TRANSITION
    end

    subgraph Compile
        CALLABLE[Compiled callable<br/>and call signature]
        CACHE[(Specializations<br/>resident or on disk)]
        MODULE[Captured MLIR module]
        PASSES[Caller pipeline<br/>and preparation outlining]
        LOWER[RNS/NTT lowering<br/>and fusion]
        LINK[Linking]
        SCHED[Exec schedule]
        CALLABLE --> CACHE
        CACHE -->|miss| MODULE
        MODULE --> PASSES --> LOWER --> LINK --> SCHED
        SCHED -. store .-> CACHE
    end

    subgraph EXEC[Execution]
        BACKEND[Registered Backend implementation]
        RUNNER[libfhelium Runner<br/>arena, Graph segments, transfer overlap]
    end

    subgraph KERNELS[Kernels]
        NATIVE[Whole or lower-level native execution]
        GENERATED[Selected generated kernels]
    end

    subgraph COMPOSE[Application composition]
        RUNTIME[Runtime buffers<br/>and DoubleBuffer]
        DIST[Application-controlled SPMD<br/>and compiled collectives]
        STORAGE[Artifacts and<br/>live Residency]
    end

    APP --> Eager
    APP --> Compile
    VALUES --> Eager
    VALUES --> Compile
    TRANSITION --> BACKEND
    CACHE -->|hit| RUNNER
    SCHED --> RUNNER
    BACKEND --> KERNELS
    RUNNER --> KERNELS
    APP --> COMPOSE
    COMPOSE -. supplies inputs, groups, and schedules .-> EXEC
```

Eager and Compile differ in when CKKS state and scheduling decisions are made. Eager calls a registered implementation per operation; Compile lowers the same implementations into an exec schedule, and the Runner issues their operator calls and launches generated kernels. A compiled callable stores the schedule of each call signature in its specialization cache, so later calls with that signature skip capture and compilation. The same schedule can be exported to an artifact for another Python or C++ process, serve requests whose keys arrive as call arguments, or run on each rank with compiled collectives. Runtime buffers, persistence, and Residency compose with these paths between calls.

## Choose a starting point

<DocGrid>
  <DocCard
    title="Understand the architecture"
    description="See how values, Eager, Compile, Backend implementations, runtime mechanisms, and native execution form one stack."
    href="/concepts/architecture/system-overview"
  />
  <DocCard
    title="Reason about CKKS values"
    description="Start from value identity, value-state axes, and the scale and level effects of each operation."
    href="/concepts/ckks/value-model-and-identity"
  />
  <DocCard
    title="Read the compiler IR"
    description="Learn the FHElium MLIR dialects, typed CKKS value state, materials, preparation functions, and bootstrap callees."
    href="/concepts/compiler-ir"
  />
  <DocCard
    title="Follow the Compile pipeline"
    description="Trace capture, caller pipelines, preparation outlining, lowering, linking, specialization reuse, and the persistent cache."
    href="/concepts/compile-pipeline"
  />
  <DocCard
    title="Trace system ownership"
    description="Understand process-local ownership, placement, policy, and lifetime responsibilities."
    href="/concepts/architecture/ownership-and-responsibilities"
  />
  <DocCard
    title="Use multiple GPUs"
    description="Understand rank-local values, application-owned partitioning, and collective ordering before choosing a communication schedule."
    href="/concepts/distributed/spmd-model"
  />
  <DocCard
    title="Repeat execution within bounded memory"
    description="Connect value signatures, reusable buffers, CUDA Graph execution, and Residency lifetimes."
    href="/concepts/execution/signatures-and-buffers"
  />
  <DocCard
    title="Optimize a workload"
    description="Establish the CKKS cost model before selecting lowering, implementation, batching, communication, or scheduling choices."
    href="/concepts/performance/cost-model"
  />
  <DocCard
    title="Use terminology and notation"
    description="Look up FHElium terms, value-state coordinates, tensor layouts, arithmetic laws, and distinctions among execution layers."
    href="/concepts/terminology-and-mathematical-model"
  />
</DocGrid>

## Concept families

| Family | Questions answered |
| --- | --- |
| [Architecture](architecture/system-overview.md) | How do Eager, Compile, shared operation semantics, Backend implementations, runtime mechanisms, and native execution fit together? |
| [CKKS semantics](ckks/value-model-and-identity.md) | What mathematical and representational state does a value carry, and how does each operation change it? |
| [Compiler IR](compiler-ir.md) | Which dialects, value types, and materials represent a compiled function? |
| [Compile pipeline](compile-pipeline.md) | How do capture, caller-composed passes, Backend lowering and linking, and specialization reuse produce an executable schedule? |
| [Distributed execution](distributed/spmd-model.md) | How do rank-local values and collective order define a multi-process computation? |
| [Execution and lifecycle](execution/signatures-and-buffers.md) | How are repeated execution, buffers, CUDA Graphs, persistence, and live-value retention modeled? |
| [Performance](performance/cost-model.md) | Which arithmetic, memory, launch, and communication costs determine a useful optimization? |
| [Advanced CKKS mechanisms](ckks/composable-bootstrapping.md) | How are bootstrapping components and other research mechanisms composed without redefining the core execution model? |
| [Terminology and mathematical model](terminology-and-mathematical-model.md) | What do specialized terms, symbols, layouts, and cross-layer identities mean? |

## Suggested reading sequences

For immediate evaluator work:

```text
Architecture
→ Value model and identity
→ Value-state transitions
→ Evaluator operation transitions
→ Key lifecycle
```

For compiled execution:

```text
Architecture
→ Compiler IR
→ Compile pipeline
→ Compiled execution
→ Value-state transitions
```

For runtime and multi-device work:

```text
Architecture
→ Rank-local SPMD
→ Communication semantics
→ Signatures and buffers
→ Residency lifetimes
```

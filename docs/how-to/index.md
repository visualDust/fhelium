# How-to guides

How-to guides solve calculation, deployment, execution, and diagnosis tasks using FHElium’s current interfaces. Choose the usage model that fits the application: [Eager operations](../tutorial/basic-ckks-workflow.md) execute CKKS steps immediately; [a compiled callable](compile-callable.md) captures the same Engine operations as an MLIR module, runs a [composable pass pipeline](compose-pass-pipeline.md) on it, and adds specialization, CUDA Graph execution, and export. Both models dispatch to the same Backend implementations.

Each guide states the required setup, the procedure, and the evidence that establishes its outcome. For responsibilities and implementation mechanisms, use the [Developer architecture overview](../developer/engine-native-stack.md).

## Describe and execute calculations

<DocGrid>
  <DocCard
    title="Encode, encrypt, and evaluate CKKS data"
    description="Follow the basic Eager workflow: operators, Engine operations, value state, and decoded error."
    href="/tutorial/basic-ckks-workflow"
  />
  <DocCard
    title="Write computations with Ciphertext operators"
    description="Write one function for Tensors and Ciphertexts, compare its encrypted error, provision its keys, and compile it."
    href="/how-to/use-ciphertext-operators"
  />
  <DocCard
    title="Compile a callable"
    description="Set the options of fc.compile, prepare specializations, and read compile statistics."
    href="/how-to/compile-callable"
  />
  <DocCard
    title="Choose compile boundaries"
    description="Decide what a compiled function contains: inlining, loops, scalar specialization, methods, Graph segments, and cache-friendly source."
    href="/how-to/choose-compile-boundaries"
  />
  <DocCard
    title="Compose a pass pipeline and write passes"
    description="Capture a call, compose native MLIR passes, and write Python rewrite passes on the captured module."
    href="/how-to/compose-pass-pipeline"
  />
  <DocCard
    title="Inspect compiled IR"
    description="Print the captured, pipelined, and lowered modules, read value state from types, and check a module against Eager."
    href="/how-to/inspect-compiled-ir"
  />
</DocGrid>

## Parameters and implementations

<DocGrid>
  <DocCard
    title="Choose a preset and modulus chain"
    description="Select a built-in or bootstrap preset, plan rescale transitions, actual scales, magnitude range, and precision."
    href="/how-to/choose-preset-and-level"
  />
  <DocCard
    title="Choose an NTT implementation"
    description="Measure compatible NTT backends on the target GPU and explain the ranking through launch, traffic, and resource costs."
    href="/how-to/choose-ntt-implementation"
  />
  <DocCard
    title="Choose operation implementations"
    description="Inventory the Backend registry, request named implementations, and supply another implementation set."
    href="/how-to/select-operation-implementation"
  />
</DocGrid>

## Bootstrapping

<DocGrid>
  <DocCard
    title="Compose a bootstrap plan"
    description="Assemble full-slot transforms and periodic reduction with defined coordinates."
    href="/how-to/compose-bootstrap-circuit"
  />
  <DocCard
    title="Implement a bootstrap component"
    description="Supply approximation, polynomial, transform, or periodic-reduction strategies."
    href="/how-to/implement-bootstrap-component"
  />
</DocGrid>

## Materials and deployment

<DocGrid>
  <DocCard
    title="Manage evaluation keys"
    description="Generate keys on demand or ahead of time, share them between Engines, deploy without a secret key, and bind keys to compiled and loaded functions."
    href="/how-to/provision-keyset"
  />
  <DocCard
    title="Deploy a compiled callable"
    description="Export linked schedules, kernel images, and tables to one artifact and load it in Python or C++ with caller keys."
    href="/how-to/deploy-compiled-callable"
  />
  <DocCard
    title="Store named values"
    description="Store values under logical names with checked immutable generations and defined local durability."
    href="/how-to/manage-value-store"
  />
  <DocCard
    title="Choose and switch a local execution device"
    description="Place factories, values, and keys on CPU or CUDA; compiled execution follows the placement of its operands."
    href="/how-to/switch-cpu-cuda"
  />
  <DocCard
    title="Call the native library from C++"
    description="Link libfhelium through its CMake package and call CKKS, RNS, and NTT Tensor functions."
    href="/how-to/call-native-library-from-cpp"
  />
</DocGrid>

## Repeated execution and memory

<DocGrid>
  <DocCard
    title="Use CUDA Graphs"
    description="Read Graph segment choices of compiled callables and capture Eager code manually with CudaGraphProgram."
    href="/how-to/use-cuda-graphs"
  />
  <DocCard
    title="Choose a homogeneous batch size"
    description="Compare batch throughput, latency, and working sets across active levels."
    href="/how-to/choose-homogeneous-batch-size"
  />
  <DocCard
    title="Serve compiled requests"
    description="Prepare admitted signatures at startup, feed requests through buffers, and keep results and Residency decisions outside compiled calls."
    href="/how-to/serve-compiled-requests"
  />
  <DocCard
    title="Manage CUDA memory with buffers and Residency"
    description="Stream tiles through reusable buffers and place managed values between compiled calls within a device budget."
    href="/how-to/manage-cuda-memory"
  />
</DocGrid>

## Distributed execution

<DocGrid>
  <DocCard
    title="Choose a multi-GPU partition"
    description="Partition independent inputs, additive terms, or compatible RNS-row computation."
    href="/how-to/choose-multi-gpu-partition"
  />
</DocGrid>

## Diagnosis and performance

<DocGrid>
  <DocCard
    title="Diagnose Compile failures"
    description="Resolve capture errors, specialization misses, export and load errors, and cache fallbacks."
    href="/how-to/diagnose-compile-failures"
  />
  <DocCard
    title="Diagnose a value-state mismatch"
    description="Reconcile configuration, key relation, level, scale, representation, and placement."
    href="/how-to/diagnose-value-state-mismatch"
  />
  <DocCard
    title="Diagnose a Residency failure"
    description="Inspect endpoint availability, budgets, protections, stale decisions, and partial execution."
    href="/how-to/diagnose-residency-failure"
  />
  <DocCard
    title="Diagnose a distributed hang"
    description="Find divergent collective order, rank membership, placement, and local failures."
    href="/how-to/diagnose-distributed-hang"
  />
  <DocCard
    title="Inspect runtime, memory, and CUDA topology"
    description="Record installed backend capability and process-visible memory and topology."
    href="/how-to/inspect-runtime-and-cuda"
  />
  <DocCard
    title="Measure and optimize a workload"
    description="Separate first-call and steady-state latency, read compile and segment statistics, and account for device memory."
    href="/how-to/measure-and-optimize"
  />
</DocGrid>

For the complete benchmark suite and report submission format, see [Run and submit a benchmark](/benchmarks/run-and-submit).

## Experimental features

<DocGrid>
  <DocCard
    title="Translate HEIR programs"
    description="Plan a HEIR CKKS compilation on an FHElium configuration and run the translated program."
    href="/how-to/translate-heir-programs"
  />
  <DocCard
    title="Use multiparty CKKS"
    description="Generate joint keys among several parties, evaluate on a server, and decrypt, switch or refresh results with a threshold of parties."
    href="/how-to/use-multiparty-ckks"
  />
</DocGrid>

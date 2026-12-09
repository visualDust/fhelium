---
name: fhelium
description: Turn a model or application into encrypted inference or computation with FHElium CKKS. Use when designing client/server roles, ciphertext packing, encrypted linear layers, polynomial nonlinearities, bootstrap placement, or a deployable encrypted evaluator; also for FHElium APIs, compilation, CUDA Graphs, profiling, and numerical debugging.
---

# FHElium

FHElium provides tensor-native FHE execution across the stack: computations are written with Tensor operations on CKKS ciphertexts and compiled down to CPU and GPU kernels, with linear, polynomial, and bootstrapping algorithms built from the same operations. This skill covers FHElium 0.70.0. Check `fhelium.__version__` when applying API examples to another installation. [Documentation](https://fhelium.550w.host).

The application design determines most of the cost: what is encrypted, how values occupy slots, which nonlinear functions are approximated, and where levels are refreshed. Use the design guides below to make those decisions; open the API and execution references as needed.

## Mental model

- A CKKS ciphertext contains `S = N/2` complex slots for ring dimension `N`. Arithmetic acts on all slots, and rotations follow `torch.roll(..., shifts=step)`. Packing turns tensor operations into slot products, rotations, masks, and reductions.
- A value carries its prime basis, actual scale, polynomial domain, residue representation, component count, and device. A **level** counts the rescale transitions remaining: `chain[0]` is the bottom, `chain[-1]` the top, and `engine.levels_remaining(value)` reports the value's level. A transition can drop several prime rows.
- `Engine` owns the CKKS context. Values live on their own devices, and operations follow their operands. Ciphertext operators manage common alignment, relinearization, and rescaling; direct Engine methods expose the individual transitions.
- Public weights become plaintext operands; rotations and ciphertext products require evaluation keys. Prepare reused plaintexts and provision keys for the chosen layouts. A server evaluates with evaluation keys while the client retains the secret key.
- Compilation specializes a callable for its input states and layouts. Repeated layers can share a program while weights, masks, and coefficients vary as arguments. CUDA Graph replay additionally depends on stable material addresses.

## Decisions when converting an application

### What is private, and what does the client receive?

Choose the encrypted inputs, public metadata, server computation, and returned values. Moving embedding lookup, input rearrangement, final argmax, or a final normalization to the client can eliminate substantial encrypted work when the threat model permits it. [Client and server roles](design/client-server.md).

### How should tensors occupy slots?

Choose the contiguous axis from the expensive rotations and reductions, then count ciphertexts at the widest intermediates. Padding, replication, output permutations folded into linear maps, and complex pairing each trade arithmetic against capacity. [Packing](design/packing.md).

### How should linear maps be evaluated?

Express dense maps and convolutions as diagonal products, compare direct evaluation with baby-step/giant-step (BSGS), and share baby rotations across outputs. Periodic diagonals and prepared constants reduce memory and repeated encoding. [Linear layers](design/linear.md).

### How should nonlinear functions be approximated?

Establish input intervals from mathematical bounds or representative calibration. Select polynomial degree, composition, and correction steps against application error and available levels; channels can use different coefficients in one program. [Nonlinear layers](design/nonlinear.md).

### Where should levels be consumed and recovered?

Track actual level and scale along every branch. Place bootstraps where few ciphertexts need refreshing, while preserving enough levels for the following circuit and its side paths. Choose a preset or derive a chain from these needs. [Levels, scales, and bootstrapping](design/levels.md).

### Which materials should stay resident?

Estimate encoded plaintexts, evaluation keys, execution workspace, and streaming buffers. Pre-encoding trades startup and host memory for lower inference cost; online encoding and pinned-host streaming serve larger models. [Preparation and placement](design/resources.md).

### Which computations should share an executable?

Compile each distinct circuit structure and reuse it across layers. Prepare and warm the intended signatures, choose a miss policy suitable for serving or measurement, and use fixed buffers for changing Graph materials. [Execution](design/execution.md).

### How will correctness and usefulness be measured?

Compare the original model, the plaintext approximation, and decrypted evaluation. Real-data accuracy, output error, latency, and memory answer different questions and belong together in the result. [Validation](design/validation.md).

### Which application is a useful starting point?

The gallery illustrates Transformer prefill and decode, convolutional image models, and graph-temporal inference. Select examples by their packing, nonlinearities, and resource constraints. [Six application studies](design/applications.md).

## A common path

An initial application sketch often records the client/server contract, one slot-index equation per layout, approximation intervals, a level schedule, and a rough memory estimate. A small Eager subcircuit then checks those choices against a plaintext implementation. Once it runs, a short timing sample can identify the expensive parts while numerical work continues. Reused materials and shared compiled programs follow naturally; real-data evaluation and serving preparation complete the application. Existing implementations may already settle several of these decisions, so enter at the unresolved one and revisit earlier choices when measurements warrant it.

## API and execution references

- [API map](references/api-map.md): modules, principal methods, scopes, and command-line tools.
- [Programming](references/programming.md): presets, value transitions, keys, prepared algorithms, and bootstrap calls.
- [Compile and deploy](references/compile-deploy.md): specialization, miss policies, caches, Graphs, export, and serving.
- [Performance](references/performance.md): timing, calibration, memory estimates, and optimization choices.
- [Troubleshooting](references/troubleshooting.md): numerical, state, capture, deployment, and Graph symptoms.
- [Environment helper](scripts/check_env.py): `python scripts/check_env.py` reports the installation and devices.
- [Runnable arithmetic example](scripts/skeleton.py): `python scripts/skeleton.py --device cpu` verifies a two-level Eager and compiled calculation.

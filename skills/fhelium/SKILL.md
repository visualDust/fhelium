---
name: fhelium
description: Write, compile, deploy, debug, and measure CKKS homomorphic-encryption programs with FHElium (`import fhelium`, `fhelium.eager.Engine`, `fhelium.compile`). Use for encrypted arithmetic on PyTorch tensors, choosing presets and keys, compiling with `@fc.compile`, CUDA Graph execution, exporting compiled artifacts, and diagnosing FHElium errors or performance.
---

# FHElium

FHElium is a PyTorch library for CKKS homomorphic encryption. Programs are written as Eager `Engine` calls on encrypted values, verified against clear computations, then compiled with `fhelium.compile` for repeated execution and export. Documentation: https://fhelium.550w.host.

This skill describes FHElium 0.60.0; check `fhelium.__version__` and prefer the installed package's documentation when they differ.

## Mental model

- Values (`fh.Ciphertext`, `fh.Plaintext`, `fh.CompressedPlaintext`) carry CKKS state: `depth` (consumed-depth index, 0 = full Q basis; `engine.depth_remaining(value)` gives the remaining rescales), actual `scale` (per value, not the preset default), polynomial domain (`coefficient` or `ntt`), modulus basis, component count, and device.
- Every Engine operation has a documented state transition (see its docstring). Explicit Engine calls require matching operand states: Eager raises `ScaleMismatchError` for unequal scales and `StateError` naming the field for depth, prime IDs, basis, domain, or component mismatches, and the program aligns them (`mod_switch_to_depth`, `rescale_to_next_depth`, domain conversions); capture under `fc.compile` applies the same rules (`CaptureError: Operands disagree on <field>`).
- Ciphertext operators (`+`, `-`, `*`, unary `-`, `.roll`, `.sum`, `torch.roll`, `torch.sum`, with ciphertexts, Tensors or Python scalars) act through the Engine the value references. They defer the rescale of a product to its next use ModSwitch the lower-depth factor of a ciphertext product to the other's depth (the product has scale $s_a s_b$), and align addends of different depth or scale by a scaled integer multiply and rescale (ModSwitch when the scales already match). Eager and `fc.compile` apply the same rules; `fhelium.testing.compare(model, *tensors, engine=engine)` checks a function against its Tensor reference.
- `Engine(config)` owns a CKKS context, not a device. Operations run where their operands live, and a Tensor message is encrypted or encoded on its own device; lists, scalars and factories without `device=` use PyTorch's default device. `.to(device)` moves values.
- Evaluation keys live in `engine.keys`, an `fh.EvaluationKeySet`; `Engine(config, keys=keys)` shares a set, for example with a server Engine that holds no secret key. Operators and keyless methods select keys from it; with the default `allow_automatic_key_generation=True` missing keys are generated from the secret key and added, and with `False` they raise `KeyError`. `compiled.required_keys(*args)` returns the `EvaluationKeyRequirements` of a compiled function, and `engine.keys.update(engine.create_keys(requirements, device=...))` provides them. Linked and exported code never generates keys.
- Residue dtype follows the preset's prime widths: primes below 2^30 use int32 residues, wider primes int64.
- `fc.compile` captures a function once per input condition (a *specialization*) as an MLIR module, runs the pass pipeline, lowers it to RNS/NTT operations and fused Triton kernels, links it to a schedule, and runs it on a native Runner, with CUDA Graphs of its segments on CUDA. `placement="managed"` (default) places relinearization, rescaling and alignment for operator results and keeps explicit Engine calls as written; `placement="all"` also moves written relinearizations, rescales and rotations. Compiled results can differ bitwise from Eager where rotation hoisting groups rotations or managed placement merges `roll(a,k) ± roll(b,k)` into `roll(a ± b,k)` (one key switch fewer, usually lower noise).

Concepts: [value model](https://fhelium.550w.host/concepts/ckks/value-model-and-identity), [value-state transitions](https://fhelium.550w.host/concepts/ckks/value-state-transitions), [ciphertext operators](https://fhelium.550w.host/concepts/ckks/ciphertext-operators), [key lifecycle](https://fhelium.550w.host/concepts/ckks/key-lifecycle), [compiled execution](https://fhelium.550w.host/concepts/execution/compiled-execution).

## Workflow

a. **Environment.** Run `python scripts/check_env.py` (or `fhelium version` and `fhelium cuda info`). Stop if native is unavailable; see [Installation](https://fhelium.550w.host/tutorial/installation) and [Inspect runtime, memory, and CUDA topology](https://fhelium.550w.host/how-to/inspect-runtime-and-cuda).

b. **Preset.** Count the multiplicative depth of the computation (each rescale consumes one depth) and the slots needed. Presets are named `slots{n}-scale{bits}-depth{L}`, e.g. `fh.Preset.slots8192_scale40_depth7`; `-boot{k}` presets (`slots32768-scale40-depth{20,24,29}-boot{4,8,13}`, `slots32768-scale50-depth{24,28}-boot{8,12}`) reserve a bootstrap segment and leave k application depths after each refresh. See [Choose a preset and chain depth](https://fhelium.550w.host/how-to/choose-preset-and-depth), example 03.

c. **Eager first.** Write the computation with Engine calls, decrypt, and compare with the same computation on clear tensors. Start from `scripts/skeleton.py`. Report max abs error with the preset and the depth transition. See [Basic CKKS workflow](https://fhelium.550w.host/tutorial/basic-ckks-workflow), [Diagnose a value-state mismatch](https://fhelium.550w.host/how-to/diagnose-value-state-mismatch).

d. **Compile.** Wrap the verified function or method with `@fc.compile`; check it reproduces the Eager result. See [Choose compile boundaries](https://fhelium.550w.host/how-to/choose-compile-boundaries), [Compile a callable](https://fhelium.550w.host/how-to/compile-callable), example 12.

e. **Measure.** Separate first call and steady state; read `compiled.stats()`. See `references/performance.md`, [Measure and optimize a workload](https://fhelium.550w.host/how-to/measure-and-optimize), examples 12, 17.

f. **Deploy.** `fc.export(compiled, path, signatures=[(x,)])`, then `fc.load(path, keys=[...])` in Python or `fhelium::Artifact` in C++. See [Deploy a compiled callable](https://fhelium.550w.host/how-to/deploy-compiled-callable), example 15, `examples/cpp/load_artifact.cpp`.

## Rules

- Verify numerics by decrypting and comparing with a clear reference. Never loosen a tolerance to make a result pass; find the cause.
- Prefer structured operations over Python loops of rotations: `engine.sum_plaintext_products`, `engine.sum_rotations`, `engine.rotate_many_by_steps`, `fhelium.algorithms.linear`, `fhelium.algorithms.polynomial`. Loops inside compiled functions unroll.
- Provide every key the program needs in `engine.keys` before deployment. For linear transforms, `linear.plan(t).required_rotation_offsets(t)` lists the rotation steps; for bootstrapping, `bootstrap.create_evaluation_keys(engine, plan, secret_key)` adds the keys to `engine.keys`; for a compiled function, `compiled.required_keys(*args)`. Deploy with `allow_automatic_key_generation=False` so a missing key raises `KeyError` naming it.
- Prepare constant operands once when they are reused across calls: `prepared = linear.prepare(engine, like, transform, keys=keys)` outside, `linear.apply(engine, x, prepared=prepared)` inside a compiled function, so diagonals are encoded once; likewise `bootstrap.prepare(...)` then `bootstrap.bootstrap(..., prepared=...)`. `linear.apply(engine, x, transform, keys=keys)` and `polynomial.evaluate(engine, x, f, polynomial.plan(f), keys=...)` also work inside compiled functions.
- Keep runtime decisions outside compiled functions: data-dependent branches, request routing, key selection, Residency calls. Pass per-request data (ciphertexts, per-user weights) as arguments; Python scalars specialize by value.
- Release compiled results before the next call when they are not needed (`del out`); a result still referenced when the same specialization runs again is copied out of the output region. Stream inputs with `fhelium.runtime.DoubleBuffer`.
- Size weights and keys before choosing a preset or placement: encode periodic diagonals as `CompressedPlaintext` at the consuming depth, and stream weights or keys that do not fit with `DoubleBuffer` one step ahead; see "Weights and keys" in `references/performance.md`.
- Report timings with first call and steady latency, peak memory, preset, input→output depth, and the full GPU name.

## References

- `references/api-map.md` — modules and their main entry points.
- `references/programming.md` — presets, keys, state transitions, structured operations, bootstrapping, placement.
- `references/compile-deploy.md` — compile boundaries, options, cache, export/load, C++, serving.
- `references/performance.md` — measurement recipe, Graph statistics, memory.
- `references/troubleshooting.md` — error messages, causes, fixes.
- `scripts/check_env.py`, `scripts/skeleton.py` — environment report and a minimal verified Eager-then-compile program.

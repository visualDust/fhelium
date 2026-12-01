# Compile and deploy

Docs: [Choose compile boundaries](https://fhelium.550w.host/how-to/choose-compile-boundaries), [Compile a callable](https://fhelium.550w.host/how-to/compile-callable), [Serve compiled requests](https://fhelium.550w.host/how-to/serve-compiled-requests), [Deploy a compiled callable](https://fhelium.550w.host/how-to/deploy-compiled-callable), [Compiled execution](https://fhelium.550w.host/concepts/execution/compiled-execution).

## Compile boundaries

- `@fc.compile` on a function or method; calling it with new input conditions runs the Python body once under capture and prepares one *specialization*. Everything reached from the body (helpers, `linear.apply`, `polynomial.evaluate`) is one captured MLIR module (`fhelium_ckks` operations); `fc.capture(fn, engine, args)` returns it for inspection (`captured.to_text()`).
- Specialization conditions: Tensor shape/dtype/device; CKKS value depth, scale, domain, modulus basis, component count; Python `bool`/`int`/`float`/`complex`/`str`/`None` by value. A per-request scalar should enter as a Tensor or plaintext.
- Nested compiled functions are inlined with the outer options.
- Python loops unroll; use structured operations (`sum_plaintext_products`, `sum_rotations`, `rotate_many_by_steps`, `algorithms.linear`) for many terms.
- Methods compile per instance; attributes read become materials, located again on each call. Keys and plaintexts reached from arguments, closures, globals, or the Engine are materials too; there is no `keys=` option.
- Constants reused across calls: `prepared = linear.prepare(...)` / `bootstrap.prepare(...)` before compiling, `prepared=prepared` inside, so encoding runs once. `linear.apply(engine, x, t, keys=keys)` without `prepared=` also captures. `fc.compile(prepared_bootstrap)` compiles a `PreparedBootstrap` directly. Methods such as `Plaintext.stack_batch` work inside but make the source cache-ineligible (`Unsupported method call: stack_batch`).
- Runtime decisions (branches on encrypted data, routing, key selection, Residency, I/O) stay outside; their results enter as arguments.
- Compiled results equal Eager bitwise unless rotation hoisting groups rotations (different rounding order, same error level), managed placement merges `roll(a,k) ± roll(b,k)` into `roll(a ± b,k)` (one key switch fewer, usually lower noise), or a public Tensor encoded inside the function draws its rounding samples at preparation; compare decrypted values.
- Tensor inputs must be on one CUDA device for Graphs; a host-resident input runs the specialization directly (`fallback_reason`: `Graph execution requires Tensor inputs on one CUDA device`).
- Larger functions: more fusion, fewer Graph launches, longer first call. Compiled functions on one device share one temporary arena; a result passed to the next compiled function is read in place.

## Options

```python
compiled = fc.compile(fn, graph="auto", cache=True, on_miss="compile")
```

| Option | Values |
| --- | --- |
| `graph` | `"auto"` (CUDA: capture at the second execution of a specialization, keep each segment's Graph only if the median of 3 replays beats direct execution), `True` (always Graph), `False` (direct Runner) |
| `cache` | `True` (directory `$FHELIUM_CACHE_DIR/mlir`, else `~/.cache/fhelium/mlir`; `FHELIUM_CACHE_DIR` set to `''`, `0`, or `off` disables it), a directory path, or `False`. Key and Tensor data are never cached, only their layouts |
| `on_miss` | `"compile"` or `"error"` (raise `SpecializationMiss` for unprepared conditions) |
| `engine` | Engine whose operations are compiled (default: the one Engine among the arguments and reachable from the source) |
| `pipeline` | `fc.Pipeline` of textual MLIR passes and Python passes `fn(module, pass_)`; default `fc.default_pipeline()` (lower-logical-to-ckks, assign-ckks-depths, assign-ckks-scales, cse). Preparation outlining and the lowering stage run after it |
| `lowering` | `fc.Pipeline` or `fn(signature) -> Pipeline` run after preparation outlining; default `fc.default_lowering(sig)` = `fhelium-hoist-rotations{residue-bytes, memory-limit}`, `fhelium-lower-ckks-to-rns{key-switches=true}`, `cse`, and `fhelium-fuse-rns` when a registered fusion implementation covers the arguments' device (Triton: CUDA). Filter `default_lowering(sig).passes` to drop hoisting or fusion; `key-switches=false` keeps key switches whole. Custom stages with Python passes are usually not disk-cacheable; set `memory-limit` explicitly in a cached custom stage |
| `backend` | `OperationBackend(registry)`; a custom registry makes the source cache-ineligible |
| `material_names` | Material symbol names |

Methods: `compiled.prepare(*example)` (prepare without running), `compiled.stats()`, `compiled.specializations`, `compiled.clear()` (release specializations), `compiled.refresh_materials()` (rebind changed captured objects), `compiled.reference` (the uncompiled function).

Cache: a new process reuses an entry without capture when the function source is in the statically checked subset (local assignments, `if`, `for`, `return`, Engine calls, Tensor methods, functions in the subset). `import`, `with`, `try`, attribute/subscript assignment, `**kwargs` expansion, `os`/`sys`/`time`/`random`/`numpy`/`secrets` attributes fall outside; such functions are captured in each process and found by the key of their captured module, which still skips the pipeline, lowering, and linking. `stats()["cache"]` shows `{'ineligible': reason}`.

## Export and load

```python
declared = engine.declare_key(RotationKey, rotation_step=1)   # layout only, data on meta; no secret
# compiled = fc.compile(lambda x, w: ...)  reads `declared`; w is a per-call weight Tensor
fc.export(compiled, "layer.fhelium", signatures=[(x, w)], targets=(), overwrite=False)
fh.save_value(rotation_key, "key-rotation-1.fhelium")       # generated key, same role/layout

# loading process
keys = [fh.load_value("key-rotation-1.fhelium", device="cuda")]
loaded = fc.load("layer.fhelium", keys=keys, device=None, graph="auto", seed=None)
y = loaded(x, w)
```

- Keys are never in the artifact; `keys` are matched by role and prime/digit layout (or a mapping from artifact key symbols). Compact keys are expanded on load. `loaded.bind_key(key)` and `loaded.bind({symbol: tensor})` replace materials.
- Rounding of plaintext encoding and real-scalar arithmetic in the artifact uses one stream per device, from `seed` as `Engine(rng_seed=seed)` or from the OS (C++: `artifact->seed_rounding(seed)` before `prepare()`).
- `engine.declare_key(RotationKey|RelinearizationKey|ConjugationKey, rotation_step=, source_depth=0, digit_prime_ids=, p_prime_ids=)` gives the layout of the matching `create_*_key` without data. `fc.export` and `compiled.prepare` compile without running, so they accept declared keys (arguments, closures, bound objects); later in-process calls with generated keys of the same layout reuse the prepared specialization. Running on declared keys raises `ValueError`.
- A preparation function reading call-argument Tensors (weights/masks encoded inside the function) is exported as per-call entry `call<i>.prepare` (materials with binding `prepare`); `LoadedFunction` reruns it when such a Tensor is replaced or modified (version counter). C++: `artifact->refresh(sig.prepare, {tensors...})` when `sig.prepare` is non-empty (`sig.prepare_arguments` Tensors).
- Tables are stored as builder calls run once on load; prepared plaintexts of function-owned weights and read Tensors are embedded. `targets=("sm_90",)` adds kernel images for other architectures.
- Export refuses schedules with Python calls, mixed CKKS configurations, and compact keys (`KeySwitchKey.expand` first) (`ExportError`).
- Loading requires the same FHElium native library and Triton version; mismatch raises `Artifact identity mismatch: <field>`.

C++ (`#include <fhelium/artifact.h>`, link `FHElium::torch`):

```cpp
auto artifact = c10::make_intrusive<fhelium::Artifact>("layer.fhelium", device);
artifact->bind_key(fhelium::io::load_value(key_path, device));
artifact->prepare();
auto sig = artifact->signatures().at(0);
if (!sig.prepare.empty()) artifact->refresh(sig.prepare, {weight});
auto runner = artifact->runner(sig.entry, std::nullopt, "auto", false);
auto out = runner->run({input.tensors.at("data")}, {}, {}).at(0);
```

Full program: `examples/cpp/load_artifact.cpp` (`load_artifact [--seed SEED] [--tensors FILE] ARTIFACT OUTPUT INPUT KEY...`, FILE a `save_container` file of the per-call Tensors in name order), example 15 writes matching files; Python and C++ outputs are bitwise equal with the same seed.

Collectives: `fhelium.distributed.all_reduce_ciphertext` / `reduce_ciphertext` inside a compiled function become one `fhelium_dist.all_reduce_add_ciphertext` (residue sum modulo the active primes, identical on every rank; `reduce_ciphertext(dst=...)` records a `root` that alone receives the sum). `broadcast_ciphertext` is not captured: broadcast before the call. Artifacts with collectives: `fc.load(path, keys=..., groups={symbol: group})`; the default group `world` binds automatically. The artifact is rank-specific only if the function reads the rank during capture. C++: `artifact->bind_group(symbol, name_or_group)`. Shut groups down with `fhelium.distributed.shutdown(group)` (releases compiled schedules and artifacts bound to it; compiled callables rebind at their next call, artifacts need `fc.load` again); a direct `torch.distributed.destroy_process_group()` can hang on live Graphs. Functions closing over a `ProcessGroup` are cached by its c10d name: create groups in the same order in every process. Docs: [Choose a multi-GPU partition](https://fhelium.550w.host/how-to/choose-multi-gpu-partition).

## Serving loop

```python
layer = fc.compile(forward, on_miss="error")
for example in admitted_examples:
    layer.prepare(*example)
    layer(*example); layer(*example)        # second call captures CUDA Graphs

from fhelium.runtime import DoubleBuffer
with DoubleBuffer(host_requests[0], device="cuda:0") as buffers:
    for request, value in buffers.feed(host_requests):
        result = layer(value)
        send(request, result)
        del result                          # avoid a copy-out at the next call
```

- `feed` accepts an iterable or a `queue.Queue` ending with `None`; use pinned host memory so copies overlap with evaluation. Use `value.pin_memory()` for host requests created and released per call; use `pin_value_tree` once for persistent host weights. See "Host allocation lifetime" in `performance.md`.
- Residency (`fhelium.residency.ResidencyManager`): acquire leases between compiled calls and pass leased values as arguments; example 18.
- Device memory = keys + encoded plaintexts + shared arena and Graph pool (`fhelium.backend.runner.compiled_execution_bytes(device)`) + per-specialization outputs + buffers.

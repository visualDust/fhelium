# Compile a callable

`fc.compile` turns a Python function, bound method, or callable object over Eager CKKS values into a `CompiledCallable`. The first call with a new call signature captures the Engine operations of the call, runs the pass pipeline, lowers and links the result against the Backend, and executes it; later calls with the same signature run the planned schedule directly. On CUDA, a specialization executes through CUDA Graphs of its capture-safe segments by default. [Choose compile boundaries](choose-compile-boundaries.md) explains what to put inside a compiled function; this page lists the options and the methods of the compiled callable.

## Prerequisites

Have a calculation that runs in Eager mode and representative inputs: the configuration, an Engine, ciphertexts, and the keys the calculation uses, as in the [basic CKKS workflow](../tutorial/basic-ckks-workflow.md).

## 1. Wrap the calculation

```python
from fhelium import compile as fc

@fc.compile
def rotated_square(x):
    mixed = engine.add(x, engine.rotate_with_key(x, rotation_key))
    ntt = engine.coefficient_domain_to_ntt_domain(mixed)
    return engine.relinearize(engine.multiply(ntt, ntt), relinearization_key, rescale=True)

result = rotated_square(x)
```

A compiled function takes at least one Ciphertext argument and returns ciphertexts or plaintexts, alone or in tuples and lists. Ciphertext arguments become the arguments of the compiled function. Keys, Tensors, and fixed values that the function reads, from its arguments or from its closure, globals, defaults, and bound instance, become its materials. Python scalars and Python control flow are evaluated during capture. Create keys and run randomized encryption outside the compiled function.

`@fc.compile` uses default options, and `@fc.compile(graph=False, cache=False)` configures the decorator. `fc.compile(function, ...)` wraps an existing function; `compiled.reference` returns the original Python callable. As a method decorator, `@fc.compile` compiles the bound method of each instance separately.

## 2. Options

| Option | Default | Effect |
| --- | --- | --- |
| `engine` | `None` | The Engine whose operations are compiled. `None` selects the one Engine among the arguments and the objects reachable from the source. |
| `graph` | `"auto"` | CUDA Graph policy for CUDA specializations: `"auto"` keeps each segment's Graph only when its replays are faster than direct execution, `True` keeps every Graph, `False` runs every call directly. |
| `cache` | `True` | Persistent cache: `True` uses the `mlir` directory under the cache root that [`FHELIUM_CACHE_DIR`](../api/environment-variables.md#runtime) selects. A path selects a directory, `False` keeps only in-process specializations. |
| `on_miss` | `"compile"` | `"error"` raises `SpecializationMiss` for a call whose signature matches no prepared specialization. |
| `pipeline` | `None` | A `Pipeline`, or a function from `CallSignature` to `Pipeline`, run on the captured module before preparation outlining and Backend lowering; `None` selects `default_pipeline()`. |
| `lowering` | `None` | A `Pipeline`, or a function from `CallSignature` to `Pipeline`, run on the entry and its callees after preparation outlining and before linking; `None` selects `default_lowering(signature)`, which hoists rotations, lowers CKKS operations including key switches to RNS/NTT operations, and, on devices with a registered fusion implementation (Triton on CUDA), fuses them into generated kernels. |
| `backend` | `None` | An `OperationBackend` whose implementation registry links the lowered operations; `None` selects the registry of the Engine's Backend. |
| `material_names` | `None` | Material symbols for objects the function reads, as a mapping from symbol to object. Exported artifacts declare the materials under these symbols. |

Keys and tables need no option: the function's dataflow names the keys it uses, and the Backend builds the NTT, RNS, and key-switching tables from the Engine's configuration.

## 3. Prepare specializations

```python
prepared = rotated_square.prepare(x)
print(prepared.timings)
print(len(rotated_square.specializations))
```

`prepare` compiles a missing call without running the function and returns the `Specialization`. Its arguments may read keys declared with `engine.declare_key(...)`, which have a key layout and no key data; a later call with generated keys of the same role and layout on the execution device reuses the specialization and binds them, and a call that would run on declared keys raises `ValueError`. A call with new ciphertext contents and the same depth, scale, prime ids, domain, residue representation, component count, and payload layout reuses the specialization. Python scalars are specialized by value, so a new value prepares another specialization.

For a service that must not compile during requests, construct the callable with `on_miss="error"` and prepare the admitted inputs at startup:

```python
strict = fc.compile(rotated_square.reference, on_miss="error")
strict.prepare(x)
strict(x)  # a ciphertext at another depth raises SpecializationMiss
```

## 4. Replace materials

Each call locates the materials of its specialization again: by path in the call arguments, among the keys the Engine selects from `engine.keys`, or in the objects reachable from the source. An object that replaced a material and has the same layout is rebound before the call runs. An object of another layout, such as a key with another digit partition, prepares a new specialization.

A function that encodes plaintexts from Tensors has a preparation function, which runs the encoding and the Tensor arithmetic that precedes it. It runs once per specialization and runs again when a Tensor it reads is replaced or modified in place, as PyTorch version counters report; lowering, linking, and kernel compilation are not repeated. `refresh_materials(*args, **kwargs)` reruns it after changes that version counters do not record. `stats()["specializations"][i]["unlocated"]` lists materials that cannot be located, which stay bound as captured.

## 5. Reuse across processes

With `cache` enabled, a specialization is stored as an artifact entry with the planned schedule, kernel images, and table recipes, and the MLIR bytecode of its pipelined module. Material contents never enter the cache: a hit binds the current process's keys and weights. Two keys find an entry. The trace key digests the captured module and is computed after capture; a hit skips the pass pipeline, lowering, linking, and planning. The source key digests the function's Python source and the static values it reads; a hit also skips capture. A source key exists when the source lies within the statically checked subset of Python and every material is located from the arguments, the function, or the Engine. Both keys record the GPU architecture and model and write the call's execution device as a relative device, so a call on another GPU of the same model, such as another `torchrun` rank, finds the entry; a source that names a device index, such as `"cuda:1"`, keeps absolute devices in its source key. `stats()["specializations"][i]["path"]` reports `"compiled"`, `"trace"`, or `"source"`, and `stats()["cache"]` gives the reason when a source is not identified before capture. `stats()["specializations"][i]["categories"]` divides the preparation seconds into compile, data, environment, compute, and guard time; [`FHELIUM_LOG=compile`](../api/environment-variables.md#runtime) logs these values and the cache layer when each specialization becomes ready, and [`FHELIUM_COMPILE_DISABLE=1`](../api/environment-variables.md#runtime) runs compiled callables as their Eager source functions.

## 6. CUDA Graphs and results

A CUDA specialization runs its schedule directly on its first execution, captures its Graph segments on the second, and replays them afterwards. `stats()["graphs"]` holds one record per specialization; each record lists its segments with their `choice` (`"graph"`, `"direct"`, or `"measuring"` before the `"auto"` decision) and gives a `fallback_reason` when the specialization runs without Graphs.

A Graph result is returned in the specialization's output storage without a copy. A result the caller still references when the next execution of the same specialization would overwrite that storage is first moved to newly allocated memory, so its data pointer changes; a result released before the next call costs nothing. A result passed to another compiled callable on the same device is read in place. [Use CUDA Graphs](use-cuda-graphs.md) shows the statistics in use.

## 7. Inspect and clear

```python
stats = rotated_square.stats()
print(stats["prepare_seconds"], stats["executions"], stats["resident_cache_hits"])
for record in stats["specializations"]:
    print(record["path"], record["timings"], record["rebinds"], record["preparations"])
```

| Key | Content |
| --- | --- |
| `specializations` | One record per call signature: `signature`, `path`, host seconds of each preparation stage (`timings`), `executions`, `rebinds`, `preparations` (preparation-function reruns), `materials`, `located`, and `unlocated`. |
| `resident_cache_hits` | Calls served by an in-process specialization. |
| `prepare_seconds`, `graph_capture_seconds` | Total preparation and Graph capture host time. |
| `executions`, `execute_seconds`, `timing` | Execution counts and timings; steady-state timing excludes each specialization's first two calls. |
| `graphs` | Graph records and segment choices. |
| `cache` | Reasons a source is not identified before capture. |

`clear()` releases the specializations, their Graphs, and their statistics; call it after changing Python constants that the function reads, so the next call captures their new values. Persistent cache entries remain.

## 8. Select a pipeline or Backend

```python
from fhelium.backend import OperationBackend

pipeline = fc.Pipeline((*fc.default_pipeline().passes, "func.func(canonicalize)"))
controlled = fc.compile(rotated_square.reference, backend=OperationBackend(), pipeline=pipeline)
```

A supplied `Pipeline` replaces the default CKKS pipeline. Rotation hoisting, CKKS-to-RNS/NTT lowering, and fusion follow it in every specialization. [Compose a pass pipeline](compose-pass-pipeline.md) describes pass composition and Python passes.

## Verify the outcome

Compare encrypted results with Eager execution of `compiled.reference` and with a clear-message oracle. Results agree with Eager residue for residue, except where rotation hoisting groups the rotations of one ciphertext, which changes the rounding order of key switching. Inspect `stats()` to confirm that repeated calls hit a resident specialization and that the Graph segments have the expected choices. [Diagnose Compile failures](diagnose-compile-failures.md) lists capture, specialization, and export errors.

# Compile a callable

`fc.compile` turns a Python function, bound method, or callable object over Eager CKKS values into a `CompiledCallable`. The first call with a new call signature captures the Engine operations of the call and runs the function in Eager mode, while a background thread runs the pass pipeline and a separate compile process lowers and links the result against the Backend and stores it; calls with that signature run in Eager mode until the specialization is resident and then run its planned schedule. A call that the persistent cache serves runs the cached specialization directly. `wait()` blocks until the background compilations finish and raises the error of a failed one. On CUDA, a specialization executes through CUDA Graphs of its capture-safe segments by default. [Choose compile boundaries](choose-compile-boundaries.md) explains what to put inside a compiled function; this page lists the options and the methods of the compiled callable.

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

A compiled function takes at least one Ciphertext argument and returns ciphertexts or plaintexts, alone or in tuples and lists. Ciphertext arguments become the arguments of the compiled function. Keys, Tensors, and fixed values that the function reads, from its arguments or from its closure, globals, defaults, and bound instance, become its materials. A plaintext or ciphertext that the function forms from Tensor operations on the Tensors of an argument value, for example `p.with_storage(p.data.reshape(...), ...)`, is recomputed from the argument of each call. Python scalars and Python control flow are evaluated during capture. Create keys and run randomized encryption outside the compiled function.

### Dataclass arguments

A layer's parameters can be passed as one dataclass argument:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Layer:
    index: int
    weight: Plaintext
    bias: Plaintext
    key: RotationKey
    gain: int

@fc.compile
def apply(x, layer):
    rotated = engine.rotate_with_key(x, layer.key)
    mixed = engine.multiply_plaintext(engine.multiply_integer_scalar(rotated, layer.gain), layer.weight)
    return engine.add_plaintext(mixed, layer.bias)

for layer in layers:
    x = apply(x, layer)
```

Compile decomposes a dataclass argument into its fields. Plaintext, Ciphertext, key, and Tensor fields are leaves of the call like other arguments of those types: their states and layouts enter the call signature, and materials among them are rebound when a later call passes other objects. Tuples, lists, dictionaries, and nested dataclasses are decomposed in turn, and the remaining fields, such as integers, floats, strings, and enumerations, are constants that enter the call signature by value.

The call signature records only the fields that the function reads through attribute chains on the parameter, such as `layer.weight` or `layer.norm.scale`. In the example, `apply` reads `layer.weight`, `layer.bias`, `layer.key`, and `layer.gain`, so layers that differ only in `index`, or in plaintext and key contents of the same layout, share one specialization, and a layer with another `gain` prepares another. Fields that the function does not read are omitted, including plaintext and key fields. A use of the argument or of one of its fields other than an attribute read anywhere in the function, including nested functions and comprehensions, such as passing it to a function, subscripting or iterating over it, or reading a property, records every field below it; this is decided for each parameter separately. When the function's source definition is unavailable, as for a lambda, every field of every argument is recorded. Dataclasses inside tuples, lists, and dictionaries record every field.

Capture builds a new instance from the recorded fields without calling `__init__` or `__post_init__`, setting the fields of frozen dataclasses directly, and leaves the other fields unset. `fc.register_argument_type(cls, flatten, unflatten)` accepts a class that is not a dataclass, or replaces the decomposition of a dataclass: `flatten` returns its fields by attribute name and `unflatten` builds an instance from the recorded fields. Exported artifacts take tuples, lists, and dictionaries of arguments only.

`@fc.compile` uses default options, and `@fc.compile(graph=False, cache=False)` configures the decorator. `fc.compile(function, ...)` wraps an existing function; `compiled.reference` returns the original Python callable. As a method decorator, `@fc.compile` compiles the bound method of each instance separately.

## 2. Options

| Option | Default | Effect |
| --- | --- | --- |
| `engine` | `None` | The Engine whose operations are compiled. `None` selects the one Engine among the arguments and the objects reachable from the source. |
| `graph` | `"auto"` | CUDA Graph policy for CUDA specializations: `"auto"` keeps each segment's Graph only when its replays are faster than direct execution, `True` keeps every Graph, `False` runs every call directly. |
| `cache` | `True` | Persistent cache: `True` uses the `mlir` directory under the cache root that [`FHELIUM_CACHE_DIR`](../api/environment-variables.md#runtime) selects. A path selects a directory, `False` keeps only in-process specializations. |
| `on_miss` | `knobs.on_miss` | `"eager"` runs a call without a resident specialization in Eager mode and compiles the specialization in the background, lowering and linking it in the compile process (section 5); `"compile"` compiles it on the call and runs it; `"error"` raises `SpecializationMiss`. |
| `pipeline` | `None` | A `Pipeline`, or a function from `CallSignature` to `Pipeline`, run on the captured module before preparation outlining and Backend lowering; `None` selects `default_pipeline()`. |
| `lowering` | `None` | A `Pipeline`, or a function from `CallSignature` to `Pipeline`, run on the entry and its callees after preparation outlining and before linking; `None` selects `default_lowering(signature)`, which hoists rotations, lowers CKKS operations including key switches to RNS/NTT operations, and, on devices with a registered fusion implementation (Triton on CUDA), fuses them into generated kernels. |
| `backend` | `None` | An `OperationBackend` whose implementation registry links the lowered operations; `None` selects the registry of the Engine's Backend. |
| `target` | `None` | Device model used to price planning and lowering choices; defaults to the local CUDA Target. |
| `requirement` | `None` | Open collection of named values consumed by compiler passes. |
| `material_names` | `None` | Material symbols for objects the function reads, as a mapping from symbol to object. Exported artifacts declare the materials under these symbols. |

`on_miss` defaults to `knobs.on_miss` (`FHELIUM_ON_MISS`, `"eager"` when unset) when the callable is created; an explicit argument overrides it.

Keys and tables need no option: the function's dataflow names the keys it uses, and the Backend builds the NTT, RNS, and key-switching tables from the Engine's configuration.

## 3. Prepare specializations

```python
prepared = rotated_square.prepare(x)
print(prepared.timings)
print(len(rotated_square.specializations))
```

`prepare` compiles a missing call without running the function and returns the `Specialization`. Its arguments may read keys declared with `engine.declare_key(...)`, which have a key layout and no key data; a later call with generated keys of the same role and layout on the execution device reuses the specialization and binds them, and a call that would run on declared keys raises `ValueError`. A call with new ciphertext contents and the same level, scale, prime ids, domain, residue representation, component count, and payload layout reuses the specialization. Python scalars are specialized by value, so a new value prepares another specialization.

For a service that must not compile during requests, construct the callable with `on_miss="error"` and prepare the admitted inputs at startup:

```python
strict = fc.compile(rotated_square.reference, on_miss="error")
strict.prepare(x)
strict(x)  # a ciphertext on another basis raises SpecializationMiss
```

### Select key layouts and linear plans for a Target

`target` describes the execution device. `Requirement(**fields)` is an immutable, hashable collection of application values; each pass reads its fields with `get(name, default)` and supplies its own defaults. The complete dictionary enters the cache key. `required_keys(...).layouts` lists layouts for implicit Engine keys: rotation, relinearization and conjugation keys selected by the Engine for operations that omit a key argument. Each layout gives the source level, role, rotation step, prime rows and digit partition. Generate these keys on the application side and install them before execution:

```python
from fhelium import compile as fc

@fc.compile(
    engine=engine,
    target=fc.Target.local(),
)
def rotate(x):
    return x.roll(1)

requirements = rotate.required_keys(x)
for layout in requirements.layouts:
    print(layout.role, layout.rotation_step, layout.source_basis, layout.prime_ids)
engine.keys.update(engine.create_keys(requirements, secret_key, device=x.device))
result = rotate(x)
```

Deployment with supplied keys compiles against the keys the application has already installed. With `engine.allow_automatic_key_generation=False`, capture keeps the implicit key that the Engine selects, and Compile uses that layout; `required_keys().layouts` contains no replacement layouts for those keys. The bounded numerical contract still permits another `basis_conversion`. The generation switch enters the resident and persistent compilation keys, so changing it selects another specialization.

Planning before key generation declares the layouts a program will use while `engine.allow_automatic_key_generation=True`. `required_keys()` returns these declarations without generating data; the application can call `engine.create_keys(requirements, secret_key, device=...)` and install the returned keys before execution. A direct compiled call also lets the frontend generate missing declared layouts from the Engine's secret key. Planning uses the configuration and the captured operations, independently of which alternative keys are present in the inventory. `engine.keys.select_layout(layout, ring_dimension=engine.parameters.ring.N, dtype=engine.dtype, device=x.device)` queries a declared layout, and `engine.select_key_layout(layout, device=x.device)` supplies the execution geometry from the Engine.

Application-provided keys use their original bindings and layouts, including function arguments, captured keys, prepared algorithm materials and ordinary `switch_key` inputs. The application maintains each key's source-to-destination secret relation. Compile may select another `basis_conversion` satisfying the operation's numerical contract while continuing to use that bound key.

`engine.parameters.key_layout(basis)` supplies the default for Eager key generation and implicit Compile declarations. It selects the least row work $(k+1)(q+p)$, with consecutive digits whose products are below the auxiliary product. Eager's implicit selection prefers this default layout, then the least row work among compatible inventory keys. Inventory entries are application-provided keys with their original numerical semantics. With no covering key, automatic generation creates the default at that level. Implicit layout planning uses the parameters default independently of inventory contents. Each captured operation supplies its own key layout and basis conversion as the numerical reference.

`engine.keys.retain(keys)` keeps the supplied key object references and removes other entries from the inventory. Selection caches observe this change. Existing prepared computations and application references continue to own their key data; remove those references as well when releasing memory.

Operation work supplies the cost data of key-layout selection, rotation hoisting and automatic linear planning. Compile obtains the work of an operation by lowering it alone and recording the launches of the resulting program on meta operands, without executing them or generating key data; the cost model of the compilation's Target estimates the recorded work. Recording needs a local CUDA device; without one, these decisions keep their reference choices. Work is kept in process memory and under `work/` in the local cost-table directory (`$FHELIUM_CACHE_DIR/cost`, or `~/.cache/fhelium/cost` by default), identified by the isolated operation with its types and attributes together with the build, residue dtype, NTT implementation and Target multiprocessor count. `FHELIUM_CACHE_DIR=off` disables this disk work cache. Estimates and selection are recalculated for each compilation, including shared-key groups and their memory budget. See the [key-layout](../developer/passes/select-key-layouts.md) and [hoisting](../developer/passes/hoist-rotations.md) pass references.

The key-layout pass reads `numerics`, whose default is `"bounded"`. `Requirement(numerics="bitwise")` uses the supplied key layouts and basis conversions. `"bounded"` permits another backend implementation of the same plaintext function when its P-dependent noise bound satisfies $E_P(\mathrm{candidate}) \le E_P(\mathrm{reference}) + R$ at each switched component and use point. The reference is the captured operation with its own key layout and basis conversion, including any CRT approximation it already uses. $R=N(1+N)/(2\,\mathrm{scale})$ is the nearest-rescale rounding bound at that level and actual scale. Here $N$ is the ring dimension, $E$ bounds evaluation-key error coefficients, $D_j$ is a digit's active prime product at the use level and $P$ is the auxiliary prime product. Including coefficient convolution and the canonical embedding gives $N^2 E \sum_j D_j/(P\,\mathrm{scale})$ for exact digit conversion; normalized CRT also includes its digit and quotient approximation terms. The shared calculation in `csrc/include/fhelium/key_layouts.h` applies to Engine-generated keys with ternary destination secrets. This operator-level contract applies to backend choices; the application's polynomial, EvalMod and scale choices determine their own approximation error.

Key-layout selection, rotation hoisting and automatic linear planning read `device_memory`: an integer is bytes, and a float is a fraction of the Target's device-memory capacity. Their default is 90% of that capacity.

For implicit Engine keys, key-layout planning filters candidates by their estimated key and workspace memory before comparing prices. The reference layout is the one captured on the operation. A smaller key is eligible when its predicted time is no slower than the baseline; a larger key needs a predicted gain exceeding the per-family p90 model error. For equal key sizes, the baseline layout is selected. When the memory budget constrains the plan, memory prices and feasibility filtering determine the choice. If every combination exceeds the planning budget, Compile selects the minimum estimated footprint and records `estimated_bytes`, `limit_bytes` and `over_limit` in the module's `fhelium.strategy.key_memory`; `FHELIUM_LOG=compile` also reports the estimate. This planning estimate does not enforce a full-program AOT allocation limit.

Automatic calls to `algorithms.linear.plan` made during capture receive Compile's planning policy. Under bounded numerics, it compares giant-group batches from the transform's actual diagonal partition by estimated rotation times and the bandwidth or modular-multiplication bound of their grouped weighted sums, using the default baby step. `Requirement(numerics="bitwise")` keeps the algorithm's default plan. A plan supplied by the caller is used as written. `BsgsPlan.group_batch_size` batches giant product rows; `product_chunk_size` is the terms per Triton launch and does not reduce the native kernel's storage. Every giant product stays live until `rotation_sum` in the aggregate schedule; the memory estimate includes those live products. The module's `fhelium.strategy.linear_plans` records the chosen plan and its estimated peak. Custom matrix plans control their own scheduling.

### Add requirements for a custom pass

Declare a field at the call site and read it in the pass that owns its meaning:

```python
def choose_tiles(module, pass_):
    width = pass_.requirement.get("tile_width", 8)
    target = pass_.target
    # Use width and target when rewriting the module.

pipeline = fc.Pipeline((*fc.default_pipeline().passes, choose_tiles))
custom = fc.compile(
    rotate.reference,
    engine=engine,
    pipeline=pipeline,
    requirement=fc.Requirement(tile_width=16, numerics="bitwise"),
)
```

Python passes receive the Target and Requirement through the pass context. Native passes read the same collection from the module's `fhelium.requirement` dictionary attribute. `Requirement` stores the supplied field names and values; new pass fields require no change to the compiler entry points.

## 4. Replace materials

Each call locates the materials of its specialization again: by path in the call arguments, among the keys the Engine selects from `engine.keys`, or in the objects reachable from the source. An object that replaced a material and has the same layout is rebound before the call runs. An object of another layout, such as a key with another digit partition, prepares a new specialization.

A function that encodes plaintexts from Tensors has a preparation function, which runs the encoding and the Tensor arithmetic that precedes it. It runs once per specialization and runs again when a Tensor it reads is replaced or modified in place, as PyTorch version counters report; lowering, linking, and kernel compilation are not repeated. `refresh_materials(*args, **kwargs)` reruns it after changes that version counters do not record. `stats()["specializations"][i]["unlocated"]` lists materials that cannot be located, which stay bound as captured.

Materials passed as arguments keep the lifetime the caller gives them. Several layers can share one specialization and pass their own plaintexts, encoding them before the call and releasing them after it:

```python
@fc.compile
def layer(x, plaintexts):
    ...

for weights in model_weights:
    plaintexts = encode_layer(weights)
    x = layer(x, plaintexts)
    del plaintexts  # frees the plaintexts and the materials prepared from them
```

The specialization refers to argument materials weakly. Releasing them frees their device memory and the memory of the prepared materials derived from them, and the next call binds the materials it passes and reruns the preparation function before execution. Repeated calls with the same objects skip rebinding. Materials read from the function's closure, defaults, globals, or bound instance, keys selected from `engine.keys`, and unlocated materials stay held by the specialization until they are replaced or `clear()` releases it.

## 5. Reuse across processes

With `cache` enabled, a specialization is stored as an artifact entry with the planned schedule, kernel images, and table recipes, and the MLIR bytecode of its pipelined module. Material contents never enter the cache: a hit binds the current process's keys and weights. Two keys find an entry. The trace key digests the captured module and is computed after capture; a hit skips the pass pipeline, lowering, linking, and planning. The source key digests the function's Python source and the static values it reads; a hit also skips capture. A source key exists when the source lies within the statically checked subset of Python and every material is located from the arguments, the function, or the Engine. Both keys record the GPU architecture and model and write the call's execution device as a relative device, so a call on another GPU of the same model, such as another `torchrun` rank, finds the entry; a source that names a device index, such as `"cuda:1"`, keeps absolute devices in its source key. `stats()["specializations"][i]["path"]` reports `"compiled"`, `"trace"`, or `"source"`, and `stats()["cache"]` gives the reason when a source is not identified before capture. `stats()["specializations"][i]["compiled_in"]` reports where a compiled specialization was lowered and linked: `"subprocess"` for the compile process of `on_miss="eager"`, `"background"` for a background thread of the calling process, and `"foreground"` for the calling thread. The compile process receives the pipelined module, the layouts of the materials and arguments, and the options in pickled form, links without material contents, and stores an entry that the calling process loads; its Python code does not compete with Eager calls for the calling process's GIL. [`FHELIUM_COMPILE_PRIORITY=low`](../api/environment-variables.md#runtime) runs the compile process and the Triton compilation workers at lower scheduling priority, so Eager calls in the foreground lose less CPU time to compilation while specializations take longer to become resident. A specialization that selects a `backend` registry, reuses an earlier lowering, runs on CPU, or has options that do not pickle, such as a Python pass defined inside a function, compiles on a background thread instead, and `stats()["specializations"][i]["fallback_reason"]` states the reason; [`FHELIUM_LOG=compile`](../api/environment-variables.md#runtime) also logs it. Check this field to confirm that a custom `lowering` compiles in the compile process. `stats()["specializations"][i]["categories"]` divides the preparation seconds into compile, data, environment, compute, and guard time; [`FHELIUM_LOG=compile`](../api/environment-variables.md#runtime) logs these values and the cache layer when each specialization becomes ready, and [`FHELIUM_COMPILE_DISABLE=1`](../api/environment-variables.md#runtime) runs compiled callables as their Eager source functions.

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

Compare encrypted results with Eager execution of `compiled.reference` and with a clear-message oracle. Use `numerics="bitwise"` to keep key-switch residues unchanged, or compare decrypted results under the operator bounds of `numerics="bounded"`. The chosen CKKS placement pipeline determines the managed operation order. Inspect `stats()` to confirm that repeated calls hit a resident specialization and that the Graph segments have the expected choices. [Diagnose Compile failures](diagnose-compile-failures.md) lists capture, specialization, and export errors.

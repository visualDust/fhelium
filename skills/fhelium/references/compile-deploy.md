# Compile and deploy

## Compile a callable

```python
from fhelium import compile as fc

@fc.compile(engine=engine, on_miss="compile", graph="auto")
def projection(x, weights):
    return engine.rescale(engine.multiply_plaintext(x, weights))
```

The arguments in this example are an NTT ciphertext and a multiplication-ready plaintext. Capture applies the same Engine state rules as Eager evaluation. Helpers reached from the function become part of the captured program, and Python loops unroll. Structured sums and rotation APIs can expose a more compact schedule.

A specialization depends on Tensor shape/dtype/device, CKKS basis/scale/domain/components, container structure, execution modes, and Python scalar values. Pass changing numerical data as Tensor or plaintext arguments. A fixed scalar is useful when it selects a genuinely different circuit. Methods compile per instance, so repeated model layers benefit from one shared callable with layer materials passed as data.

`compiled.prepare(*example)` prepares without executing the main program, `compiled.wait()` joins background compilation, `compiled.stats()` describes resident specializations, `compiled.refresh_materials()` rebinds captured materials, and `compiled.clear()` releases them. `compiled.reference` is the original function. `fc.capture(fn, engine, args).to_text()` exposes captured MLIR.

## Select options

| Option | Meaning |
| --- | --- |
| `on_miss=None` | Read `fhelium.knobs.on_miss` / `FHELIUM_ON_MISS` when creating the callable; the default is `"eager"` |
| `on_miss="eager"` | Capture a missed signature, run Eager while it compiles in the background, then use the resident program |
| `on_miss="compile"` | Compile a missed signature synchronously and execute it |
| `on_miss="error"` | Require a resident prepared specialization, otherwise raise `SpecializationMiss` |
| `graph="auto"` | Capture safe CUDA segments and retain replay when its measured time wins |
| `graph=True` / `False` | Retain Graph replay / execute directly |
| `cache=True` | Reuse the persistent MLIR cache; a path selects another directory and `False` disables it |
| `inline=True` | Inline the source into an enclosing compiled function so the caller's passes optimize across the call; by default such calls share this callable's specializations |
| `target` | A `Target` or locally named platform whose GPU description guides lowering; the default describes the arguments' CUDA device |
| `requirement` | `fc.Requirement(**fields)`: named application values read by compiler passes; part of the cache key |
| `material_names` | Symbols under which exported artifacts declare the materials the function reads |
| `pipeline`, `lowering`, `backend` | Supply compiler passes or operation implementations for a custom execution strategy |

The persistent cache stores compiled structure and material layouts. Live key and request data are supplied at binding time. `FHELIUM_CACHE_DIR` selects the cache root; `compiled.stats()["cache"]` explains source-cache ineligibility. A source outside the cacheable subset can still reuse a matching captured-module cache entry. Read [compiled execution](https://fhelium.550w.host/concepts/execution/compiled-execution) when customizing passes or diagnosing cache behavior.

## Reuse CUDA Graphs

The first execution warms a schedule; a repeated material-address combination captures on its second encounter. Host Tensor inputs or unsafe segments can use direct execution. `stats()["graphs"]` reports state, fallback reason, segment choice, replay counts, `graph_nodes`, and `capture_stats` including variants and detached outputs.

A variant includes material and other in-place input addresses. Fixed buffers updated with `copy_` let changing masks and weights reuse Graphs. Replacing their allocations can retain another variant; two streaming buffers can intentionally use two address combinations. `graph="auto"` is useful when direct execution might be faster for a small segment. Compiled callables on one device share temporary arena and Graph-pool resources; each still owns output and variant state.

A previous output still referenced at the next call is copied out before its storage is overwritten. Release it when its consumer finishes, or retain it deliberately and include that cost. [Execution design](../design/execution.md) explains how program sharing and material lifetime interact.

## Export and load

```python
fc.export(compiled, "layer.fhelium", signatures={"layer": (x, weights)})
# Transfer evaluation keys separately from the artifact.
loaded = fc.load("layer.fhelium", keys=evaluation_keys, graph="auto")
result = loaded(x, weights)
```

Each signature names a fixed program entry; loading one entry returns its callable, and multiple entries are available by name. Exported entries consume payloads according to their recorded states (`entry.states`), so the serving interface should supply inputs encoded for that contract. Loading requires compatible native/Triton/Torch/CUDA build identity.

Artifacts contain program structure, prepared constants, and material builders; evaluation keys are supplied separately and matched by role and prime/digit layout, or by symbol. `engine.declare_key` permits preparation/export with layout-only keys, followed by binding actual compatible keys. `loaded.bind_key` and `loaded.bind` replace bound materials. Deployment must not generate keys automatically.

A preparation function that reads Tensor call arguments is exported as a per-call preparation entry. Python loading reruns it when those Tensor objects or version counters change. A C++ caller uses the artifact's preparation entry with its updated inputs. Export requires native schedules and expanded keys; compact supplied keys can be expanded when loading.

C++ consumers use `#include <fhelium/artifact.h>`, link `FHElium::torch`, construct `fhelium::Artifact`, bind keys, call `prepare()`, and run the selected entry. [Deploy a compiled callable](https://fhelium.550w.host/how-to/deploy-compiled-callable) and `examples/cpp/load_artifact.cpp` show the full interface.

## Prepare a serving loop

```python
layer = fc.compile(forward, on_miss="error")
for args in admitted_examples:
    layer.prepare(*args)
    for _ in range(5):
        output = layer(*args)
        del output
```

Warm the signatures and material buffers the service will use, then inspect Graph state when replay matters. `DoubleBuffer` can overlap transfer of a pinned-host request or layer with the previous computation. Residency leases and request routing belong between compiled calls, with selected materials passed into them. `allow_automatic_key_generation=False` turns missing provisioning into a visible error.

For distributed artifacts, initialize process groups before loading and supply non-default groups through `fc.load(..., groups=...)`. Use `fhelium.distributed.shutdown(group)` to release programs holding collective Graph work before destroying their groups. [Multi-GPU partitioning](https://fhelium.550w.host/how-to/choose-multi-gpu-partition) covers the complete lifecycle.

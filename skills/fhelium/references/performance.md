# Performance reference

## Time the path you intend to measure

A short sample can guide development as soon as the intended computation runs; record its error and numerical qualification alongside latency. Accepted performance comparisons use qualified outputs. Separate startup, material preparation, first compilation, and steady execution, including transfers or online encoding that the request actually performs.

```python
compiled = fc.compile(forward, on_miss="compile", graph="auto")
torch.cuda.synchronize(device)
start = time.perf_counter()
y = compiled(x)
torch.cuda.synchronize(device)
first_ms = 1000 * (time.perf_counter() - start)
del y
for _ in range(5):
    y = compiled(x)
    del y
torch.cuda.synchronize(device)
start = time.perf_counter()
for _ in range(repeats):
    y = compiled(x)
    del y
torch.cuda.synchronize(device)
steady_ms = 1000 * (time.perf_counter() - start) / repeats
```

This CUDA example reports a wall-clock mean over `repeats`; per-request synchronized samples can report a median. For CPU, omit CUDA synchronization. With the default `on_miss="eager"`, call `compiled.wait()` after preparing the path and warm the resident program before timing; otherwise a short run can measure Eager fallback while compilation is pending. A changing buffer address may require its own Graph warmup.

Report input shape and request batch size, preset or custom chain, input→output level, scale, active prime basis/key scope, residue dtype, errors, Graph mode, and warmup/sample counts. Keep latency, peak allocated memory, peak reserved memory, and kernel count in separate fields. Include the GPU model, power limit and clocks, host-memory footprint, and CPU thread settings.

## Read the execution statistics

`compiled.stats()` includes per-specialization preparation timings, execution/rebinding counts, persistent-cache information, and Graph records. `on_miss="eager"` also identifies where background compilation occurred. Look for unexpected specialization growth before investigating kernel tuning.

Graph records expose `state`, `fallback_reason`, `replays`, segment `choice`, `graph_nodes`, and `capture_stats`. The latter includes variant and detached-output counts. New material addresses create variants; retained outputs can cause copy-out. `timing["compiled_steady"]` excludes the first two calls per specialization, while application timing must also account for any extra material variants and automatic Graph decisions.

## Calibrate and observe

```bash
fhelium platform calibrate --devices 0
```

Calibration measures hardware and operation prices and stores them for local compilation. `--devices` accepts comma-separated NVML indices or PCI bus IDs; by default it selects visible GPUs. It also measures host/transfer resources, so choose the relevant devices and execution environment. Without calibration, the compiler uses estimates and reports that condition.

Named-platform comparison uses `fhelium platform export calibration.json`, followed by `fhelium platform import calibration.json --name comparison` and `fc.compile(..., target="comparison")`.

## Estimate memory and transfer cost

For `q` active prime rows, ring dimension `N`, and residue width `w`, dense plaintext payload is `q*N*w`; period-`p` compressed payload is `q*2*p*w`. An expanded key-switch key is approximately `2*digits*(Q_rows+P_rows)*N*w`. These estimates guide material placement; use measured allocated/reserved memory for the complete run.

`fhelium.backend.runner.compiled_execution_bytes(device)` reports shared execution arena and Graph-pool storage. Add keys, encoded constants, live activations, per-specialization outputs, and transfer buffers. `DoubleBuffer` overlaps pinned-host transfer and computation; two buffers approach `max(copy, compute)` only when dependencies and bandwidth permit it. Streaming reduces residency while adding per-request traffic.

Compressed diagonals save storage when packing makes weights periodic. Pre-encoding removes repeated NTT preparation; online encoding reduces retained weight volume. Compact keys reduce stored/transferred key payload while adding component generation. Compare end-to-end latency and memory for the actual consumption path.

## Match an optimization to the observed cost

| Dominant cost | Useful choices |
| --- | --- |
| Compilation and host RSS | Shared programs for repeated layer structures; weights as arguments; fewer scalar-specialized variants |
| Rotation/key switching | BSGS, shared baby rotations, hoisted rotation APIs, output permutations folded into maps |
| Plaintext encoding | Prepared linear/polynomial/bootstrap materials; compressed periodic diagonals |
| GPU launch overhead | CUDA Graphs or larger compile regions, with stable materials |
| Weight transfer | Pinned memory, fixed double buffers, online quantized-weight encoding, greater reuse per transferred layer |
| Refresh | Narrow residual/scalar paths, complex pairing, sparse-slot plans for periodic messages |
| Device memory | Streaming materials, smaller live activation sets, selective key residency, fewer Graph variants |

Choose ring size, application scale, and chain length together with packing and approximation requirements. A smaller payload can accelerate many operations, while reduced precision or additional refreshes can offset that saving. See [resource design](../design/resources.md) and [validation](../design/validation.md).

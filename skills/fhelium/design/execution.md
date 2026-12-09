# Executing repeated computation

## Share a program by circuit structure

A compiled specialization records a callable for input shapes, CKKS states, device layouts, Python scalar values, and execution context. Create one compiled callable per distinct layer structure and pass changing weights, masks, and polynomial coefficients as arguments. A Transformer can share attention and FFN programs across repeated blocks; stride-changing CNN blocks can use separate structures. A degree tier is a structural choice, while its coefficients can remain data.

A bound method compiles per instance. Constructing one decorated layer object for every repeated block can therefore duplicate compilation and resident programs. A shared function or program owner makes reuse visible. Python loops inside a compiled callable unroll; structured products and rotations often provide a smaller captured program for repeated terms.

Larger regions permit more fusion and fewer launches, with higher first-call cost and workspace. Choose boundaries that permit material streaming and keep key selection, request routing, and I/O outside capture. The function should compute with supplied materials; changing data then reuses the circuit rather than rebuilding Python structure.

## Select the miss policy

| Policy | Behavior and use |
| --- | --- |
| `on_miss="eager"` | Default: capture a new signature, run Eager while compilation proceeds in the background, then use the resident specialization. Useful when serving can tolerate this transition. |
| `on_miss="compile"` | Prepare synchronously and execute compiled code on the missed call. Useful for an unambiguous first-call measurement and controlled initialization. |
| `on_miss="error"` | Raise `SpecializationMiss` for an unprepared signature. Useful after the admitted inputs have been prepared. |

`FHELIUM_ON_MISS` or `fhelium.knobs.on_miss` supplies the default when constructing a callable; an explicit option overrides it. `compiled.prepare(*example)` prepares a signature without running its main computation. `compiled.wait()` waits for background compilation. Warm the compiled schedule and Graph state before steady timing, and inspect `compiled.stats()` to confirm the intended path.

For measurements, choosing `on_miss="compile"` is a simple way to exclude background Eager fallback. If testing the default interactive behavior, report Eager fallback, compilation completion, and compiled latency separately.

## Keep CUDA Graph materials stable

`graph="auto"` captures safe segments and retains replay where its measured time wins; `graph=True` retains Graphs; `graph=False` executes the Runner directly. Host Tensor inputs can force direct execution. The first execution warms a segment, the second encounter of its address combination captures it, and subsequent calls replay it.

A Graph variant key includes material and other in-place input addresses. Replacing a prepared mask Tensor with a fresh allocation may therefore accumulate variants even when shape and CKKS state match. Keep a finite set of fixed buffers and update their contents with `buffer.copy_(new_data)`. In BERT, valid-token masks are copied into fixed prepared buffers, while full-length and padded circuits retain their distinct prepared materials.

Hold keys and prepared constants alive while their programs use them. Release outputs when they are no longer needed: a still-referenced result is detached to fresh storage before the next call would overwrite its output region. `capture_stats.detached_outputs`, variant counts, and `graph_nodes` expose these costs. `compiled.clear()` releases the specializations and their Graphs.

## Inspect and deploy the same computation

Use `fh.scope("attention")` as a context manager or decorator to name program regions. Calibrate the target with `fhelium platform calibrate --devices 0` when measured device prices are useful; compilation otherwise uses estimates.

`fc.export` stores prepared program entries, and `fc.load` binds evaluation keys for execution. Preparing declared key layouts supports compilation before secret-key owners supply key data. Read [compile and deploy](../references/compile-deploy.md) for options, exported input states, and serving examples; read [performance](../references/performance.md) for timing and calibration.

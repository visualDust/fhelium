# Troubleshooting

## Locate a numerical discrepancy

Compare the ordinary model, the plaintext circuit with the same approximations, and decrypted execution. If the first comparison fails, inspect polynomial intervals, quantization, masks, and client completion. If the second fails, compare stage outputs to find the first mismatch, then inspect packing, actual scale, basis, domain, and refresh range. Keep the original tolerance while finding the cause.

| Symptom | Likely cause | Useful check or correction |
| --- | --- | --- |
| A polynomial fails away from zero | Its normalized coordinate or interval is wrong | `chebyshev_fit(domain=(a,b))` expects evaluation at `(2*x-a-b)/(b-a)` |
| Error appears only on certain examples/channels | Calibration range was exceeded | Inspect held-out pre-activation ranges and per-channel bounds |
| Slot groups are permuted or mixed | Rotation direction, block wrapping, or layout conversion | Simulate masks and `torch.roll` on plaintext indices; verify pack/unpack equations |
| Residual addition has wrong magnitude | Scale-label changes or folded units disagree | Reconstruct the physical message represented on each branch |
| Large error begins after refresh | Input range/scale/period disagrees with the bootstrap plan | Compare against `source_basis`, expected scale, and sparse-message period |

## Values and keys

| Error or symptom | Cause | Resolution |
| --- | --- | --- |
| `ScaleMismatchError` | Direct add/subtract/sum operands have unequal actual scales | Align their mathematical normalization and rescale path; inspect `value.scale` |
| `StateError` naming `prime_ids`, domain, or components | Direct operands have incompatible states | Modulus-switch the higher-level operand, convert domains, or relinearize as the intended operation requires |
| Multiplication requires NTT/Montgomery inputs | Direct `multiply` received coefficient-domain values | Apply `coefficient_domain_to_ntt_domain` to the operands |
| `ChainEndError` | The path has exhausted its rescale transitions | Revisit the schedule, choose a longer chain, or insert a planned refresh |
| Missing rotation/relinearization key | The inventory lacks a usable key/path/layout | Provision from `required_keys` or the algorithm's rotation/key requirements before serving |
| Selected key is on another device | Material placement differs from the operand | Move keys, prepare on the correct device, or select automatic replication |
| Operator operands belong to different Engines | Values have different attached contexts | Select the intended context and use `engine.attach` for compatible loaded values |
| `NativeExtensionError` | Missing native library or binary identity mismatch | Run the environment helper and install a matching FHElium/PyTorch build |

`engine.parameters.chain[level]` identifies a basis by remaining rescale count. When diagnosing scale errors, count the dropped/restored prime products rather than assuming one prime per level. [Value-state diagnosis](https://fhelium.550w.host/how-to/diagnose-value-state-mismatch) provides detailed examples.

## Compilation and Graph execution

| Symptom | Cause | Resolution |
| --- | --- | --- |
| New inputs seem to run Eager | Default `on_miss="eager"` is compiling in the background | Wait with `compiled.wait()` and inspect stats, or use `on_miss="compile"` for controlled timing |
| `SpecializationMiss` | `on_miss="error"` received an unprepared signature | Prepare the intended shape/state/scalar combination |
| Many specializations | Varying Python scalar, CKKS state, shape, or per-layer callable instance | Pass changing data as Tensors/plaintexts and share programs by structure |
| Capture finds zero or multiple Engines | Context discovery is ambiguous | Supply `fc.compile(..., engine=engine)` |
| Capture cannot return a Python object | The return is outside supported traced value outputs | Return computed ciphertext values/containers and keep application metadata outside capture |
| Persistent source cache is ineligible | The source uses unsupported dynamic syntax/calls | Inspect the reason in `stats()["cache"]`; simplify only if repeated capture matters |
| Graph `fallback_reason` mentions host Tensor inputs | Some call/material inputs are on CPU | Stage them on the execution device, or use direct compiled execution intentionally |
| Graph variants and memory grow | Material or in-place input addresses keep changing | Update fixed buffers with `copy_`, or disable Graphs for the streamed stage |
| `detached_outputs` grows | Previous results remain live when output storage is reused | Release consumed outputs or include the required copies in the memory/timing budget |
| Segment choice is `direct` | Automatic selection found direct execution faster | Inspect the segment measurements before forcing `graph=True` |

Python branches and loops resolve during capture. Data-dependent routing, key selection, and Residency actions belong around calls; their selected data enters the program as arguments. [Compile diagnosis](https://fhelium.550w.host/how-to/diagnose-compile-failures) covers source and lowering errors.

## Artifacts and distributed execution

| Symptom | Cause | Resolution |
| --- | --- | --- |
| A call reads declared keys without data | A layout-only key reached execution | Bind generated keys of the declared layout |
| No supplied key matches an artifact symbol | Role, step, or prime/digit layout differs | Supply compatible evaluation keys or a symbol mapping |
| Export rejects a compact key | Export expects expanded material layouts | Expand the key before export |
| Artifact identity/schema mismatch | Exporter and loader builds differ | Use a compatible build or re-export |
| Artifact requires a process group | Collectives are unbound or initialization is missing | Initialize distributed execution and supply `groups` to `fc.load` |
| Shutdown hangs with collective Graphs | Live programs retain collective resources | Use `fhelium.distributed.shutdown(group)` to release them before destroying groups |

For deployment details, see [compile and deploy](compile-deploy.md). For memory-budget failures, inspect live keys, plaintexts, workspace, outputs, and Graph variants before changing a Residency budget.

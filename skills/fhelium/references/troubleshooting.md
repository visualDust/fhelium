# Troubleshooting

Docs: [Diagnose a value-state mismatch](https://fhelium.550w.host/how-to/diagnose-value-state-mismatch), [Diagnose Compile failures](https://fhelium.550w.host/how-to/diagnose-compile-failures), [Diagnose a Residency failure](https://fhelium.550w.host/how-to/diagnose-residency-failure), [Diagnose a distributed hang](https://fhelium.550w.host/how-to/diagnose-distributed-hang).

## Eager values and keys

| Message | Cause | Fix |
| --- | --- | --- |
| `ValueError: Ciphertext multiplication requires NTT/Montgomery inputs; convert with coefficient_domain_to_ntt_domain` | `multiply` on coefficient-domain operands | Convert both operands with `coefficient_domain_to_ntt_domain` |
| `StateError: add operands disagree on depth: 0 and 1; align them before the operation` (also `prime_ids`, basis, domain, components) | Operands in different states | `mod_switch_to_depth(value, other.depth)` on the shallower operand; convert domains to match |
| `ScaleMismatchError: add requires exactly equal scales: lhs.scale=..., rhs.scale=..., ratio=...` | Operands with different actual scales (`add`, `subtract`, `add_plaintext`, `sum_ciphertexts`, `sum_plaintext_products`) | Match rescale paths, or adjust one operand with `multiply_constant` and rescale |
| `MaximumDepthError: Ciphertext modulus-chain depth is exhausted: depth=7, maximum_depth=7.` | More rescales than the preset provides | Larger-depth preset, fewer multiplicative levels, or bootstrapping |
| `KeyError: 'engine.keys has no rotation key path for step S; it holds rotation steps [...]'` | Rotation whose step has no key and no path over the held steps, automatic generation disabled | Add the key: `engine.keys.add(engine.create_rotation_key(S, sk))`, or `engine.create_keys(compiled.required_keys(x))` |
| `KeyError: 'engine.keys has no RelinearizationKey for Q rows of depth d on DEVICE ...'` | Product or `relinearize(v)` without a key in `engine.keys`, generation disabled | `engine.keys.add(engine.create_relinearization_key(sk, device=...))` |
| `ValueError: Operator operands belong to different Engines` / `This Ciphertext has no Engine` | Operator on values of two Engines, or on a loaded value | `engine.attach(ct)` binds a value to one Engine |
| `RuntimeError: Secret-key generation is disabled` | A missing key would be generated, but the Engine has no secret key | Provision the keys in `engine.keys` before evaluation |
| `ValueError: <op> requires <Key> material on cuda:N, but the selected key is on ...` | Key on another device | Create keys with `device=`, `.to(device)`, or `Engine(allow_automatic_key_replication=True)` |
| `ValueError: The periodic message must admit a shorter encoded axis` | `prepare_compressed_plaintext` with a full-length message that does not tile | Pass the period (e.g. 16 values) or use an uncompressed plaintext |
| `NativeExtensionError` on import or first operation | Native library missing or ABI mismatch with installed PyTorch | `python scripts/check_env.py`; reinstall a matching wheel ([Installation](https://fhelium.550w.host/tutorial/installation)) |
| Large decryption error | Scale too small, or input outside the polynomial approximation interval | Check `value.scale`, input range vs `chebyshev_fit(..., domain=...)`, compare per stage with clear values |

## Capture (`fhelium.compile.CaptureError`)

| Message | Cause | Fix |
| --- | --- | --- |
| `compile found <n> Engines reachable from the source and its arguments; select one with engine=` | Zero or several Engines among the arguments and the source's closure, globals, defaults, or instance | Pass `fc.compile(fn, engine=engine)` |
| `compiled functions take at least one Ciphertext argument` | All arguments are plaintexts, Tensors, or scalars | Pass the encrypted input as an argument |
| `captured outputs must be traced values, got <type>` (`TypeError`) | The function returns a captured key, plaintext, or Python object | Return ciphertexts computed from the arguments, in tuples or lists |
| `Compiled argument <name> has unsupported type <type>` (`TypeError`) | An argument outside CKKS values, keys, Tensors, Engines, Python scalars, and containers of them | Pass that object through the closure or convert it |

Capture runs the Python body once on traced ciphertexts: Python branches and loops are evaluated at capture time, and a Residency call or a branch on traced data inside the body does not become part of the schedule. Keep such decisions outside the compiled function.

## Compiled calls, cache, export, load

| Message | Cause | Fix |
| --- | --- | --- |
| `SpecializationMiss: No prepared specialization matches this invocation; ...` | `on_miss="error"` or loaded artifact; argument conditions (depth, scale, shape, scalar value) differ | `compiled.prepare(*args)` or export with that signature; check which argument differs |
| `stats()["cache"] == {'ineligible': 'Unsupported Python cache syntax: ImportFrom'}` | Source outside the cacheable subset (also `Unsupported method call: <name>`, `Unsupported external callable`, `Dynamic call targets are not cached`) | Optional: move imports and unsupported calls out of the function; otherwise each process captures again |
| Many specializations, slow first calls | A scalar argument varies by value, or inputs at different depths | Pass varying values as Tensors/plaintexts; normalize depth |
| `ExportError: Schedules with Python calls cannot be exported: ...` | Operation without a native implementation in the schedule | Remove the Python-only operation or keep the callable in-process |
| `ValueError: a call cannot run on declared keys; ...` / `the specialization reads declared keys without data; ...` | A call reads keys from `engine.declare_key` | Declared keys are for `prepare` and `fc.export`; call with generated keys of the same role and layout |
| `ExportError: material <sym> is a compact key; export expanded keys` | An example call read a compact key | Expand it with `KeySwitchKey.expand` before export; `fc.load` accepts compact keys |
| `ValueError: No supplied key matches artifact keys <sym> (<role>)` | `fc.load(keys=...)` missing a key or wrong layout | Supply the key the exporter used (same step, depth layout); save keys with `fh.save_value` |
| `Artifact identity mismatch: <field>` | Different FHElium native build, Triton, Torch ABI, or CUDA runtime between export and load | Load with the same build, or re-export |
| `Unsupported artifact schema version in <path>` | Artifact from another FHElium version | Re-export |
| Steady latency higher than expected; `detached_outputs` grows | Previous result still referenced at the next call | `del out` before the next call or copy to host |
| `fallback_reason`: `Graph execution requires Tensor inputs on one CUDA device` | A Tensor, ciphertext, or key argument is on the host | Move arguments to the device before the call |
| `RuntimeError: the artifact was captured for process rank R; this process has rank S` | Exported function read `torch.distributed.get_rank()` | Export per rank, or stop reading the rank in the function |
| `ValueError: supply the process group for artifact group '<sym>'` | Artifact uses a non-default process group | `fc.load(..., groups={'<sym>': group})` |
| `RuntimeError: the artifact runs collectives or was captured for one process rank; initialize torch.distributed before loading it` | Loading before `init_process_group` | Initialize first |
| Hang in `torch.distributed.destroy_process_group()` | Live CUDA Graphs of compiled callables or artifacts hold captured NCCL work; the direct call does not release them | Use `fhelium.distributed.shutdown(group)` or let the process exit; reload artifacts with `fc.load(groups=...)` after re-creating groups |
| Cache hit binds the wrong process group | Groups created in a different order than in the process that stored the entry (cache records c10d names) | Create groups in the same order in every process |
| Segment `choice == "direct"` | Replay not faster than direct execution, or capture unsafe (`fallback_reason`) | Usually fine; `graph=True` to force |

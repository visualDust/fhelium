# The compile cache

The compile cache stores compiled specializations on disk so that another process with the same source, call signature, and environment runs them without the pass pipeline, lowering, fusion, linking, or kernel compilation. `fhelium/compile/mlir/_cache.py` implements it as `DiskCache`; `fhelium/compile/mlir/_compile.py:specialize` consults it before compiling.

## Directory and entries

`cache=True` selects the `mlir` directory under the cache root of [`FHELIUM_CACHE_DIR`](../api/environment-variables.md#runtime), `~/.cache/fhelium` when the variable is unset, a path passed as `cache` selects another directory, and `cache=False` keeps only in-process specializations. The directory has two parts:

| Path | Content |
| --- | --- |
| `trace/<key[:2]>/<key>.fhelium` | An artifact container ([Compiled artifact format](compiled-artifact-format.md)) with the planned Runner schedule as entry `entry`, or `entry.graphs` with Graph segments when the specialization runs graphed, the kernel images and fragment constants it reads, the recipes of its constant arguments, the result value states and output structure, and the material locations |
| `trace/<key[:2]>/<key>.mlirbc` | The MLIR bytecode of the pipelined `fhelium_ckks` module |
| `source/<key[:2]>/<key>` | The trace key of the entry compiled for a source key |

Files are written under temporary names and renamed into place, so concurrent processes see complete files. A schedule that the artifact format does not accept, such as one with Python calls, is not stored.

## Keys

A *trace key* digests the bytecode of the captured module, the layouts of the call's ciphertext payloads, the symbols and layouts of the bound materials, the compile options, the architecture (`sm_<major><minor>`, or the HIP `gcnArchName`) and model name of the execution device, and an environment key: the digests of FHElium's Python sources, the compiler extension libraries, and the native library and Triton identity. A process that captures the same module under the same conditions finds the entry by its trace key and skips the pipeline, lowering, fusion, linking, and planning; its own capture supplies the materials.

A *source key* digests the identity of the Python source with the call signature and the compile options. `fhelium/compile/_source.py:source_identity` digests the function's code, defaults, closure cells, the globals and module attributes it loads, the attributes it reads from bound instances, the Engine configurations it reaches, and the layouts of the Tensors and CKKS values among them; Tensor contents are excluded. The scan accepts a statically checked subset of Python, and a source outside it raises `CacheIneligible`, whose reason `stats()["cache"]` reports. A source key also records the architecture and model name of the execution device, and names the trace key of its entry, so a later process skips capture as well.

Both keys are relative to the *execution device*, the CUDA device of the call's Ciphertext payloads: `compile/mlir/_cache.py:relative` writes it as `cuda:<execution>` wherever it appears in the serialized key, which covers the device literals of the module bytecode (Tensor-call descriptors and transfer devices), the devices of payload, material, and located-material layouts, the call signature, the devices of the Tensors that the source scan reads, and the current CUDA device of the execution context when it is the execution device. Other devices remain absolute. A call on `cuda:1` therefore finds an entry that a call on `cuda:0` of the same GPU model wrote, provided its module and conditions agree after this substitution; for example, the ranks of a `torchrun` job that each run on their own device share entries. A source that names an indexed CUDA device, as the string `"cuda:1"`, a `torch.device` with an index, `tensor.to(1)` or `device=1` in its code or static values, sets `SourceIdentity.names_device`, and its source key keeps absolute devices, because a named index may coincide with the execution device; its trace key stays relative, since capture records the named device. A CPU execution device has no relative token and no architecture. The resident specializations of a callable and their guards compare absolute devices.

The compile options record the caller pipeline and the lowering stage (`compile/_callable.py`, `Options.key` in `compile/mlir/_compile.py`): `None` for a default stage, otherwise each textual entry and, for a Python pass, `source_identity(entry).key`. A Python pass outside the scanned subset sets `stats()["cache"]` to `{"ineligible": "Python pass: ..."}` and disables the disk cache for the call. The source key records the default lowering stage as `None`; the trace key records the lowering entries as run, including the `memory-limit` of the default stage, which is 90% of the total memory of the execution device. A custom stage records its options as written. A registry built from FHElium's implementations enters the keys through its identity. A registry with implementations defined outside FHElium disables the cache for the callable, because no key identifies those implementations; a source that reads the process rank records no source key.

## Hits

A hit loads the artifact entry with its recorded execution device placed on the call's execution device; other CUDA devices of the entry keep their index, as `fc.load` places them, and the devices of its constant recipes are placed the same way. On a source-key hit for another execution device, the device literals of the stored module that name the recorded execution device are rewritten to the call's device before its preparation function runs. The load rebuilds the schedule's constants from their recipes: tables from the Backend resources of the device, materials from the material table. With a trace-key hit, capture has already bound the materials. With a source-key hit, the stored locations are resolved from the call arguments, the source function, and the Engine ([Materials and preparation functions](materials-and-preparation.md)), and the preparation function of the stored module computes the prepared materials. An entry whose materials are not all located from these roots, or whose source reads values the source scan does not accept, records no source key. Material data never enters the cache.

The specialization's `path` reports `"trace"` or `"source"` for a hit and `"compiled"` otherwise. Malformed or mismatching files are misses.

## Trust and maintenance

Cache entries contain kernel images and schedules that the Runner executes, so use cache directories whose contents are as trusted as the installed package. Entries are never removed automatically; deleting the directory removes them. `CompiledCallable.clear()` releases resident specializations and leaves the files intact.

Value files and value stores persist CKKS values ([ValueStore](value-store-v1.md)); exported artifacts persist specializations for deployment without the source ([Compiled artifact format](compiled-artifact-format.md)).

# Materials and preparation functions

A material is a value that a captured function reads without computing it from its ciphertext arguments: an evaluation key, a public Tensor, a plaintext, a fixed ciphertext, a process group, or a result of the function's preparation function. The function refers to it by symbol through a `fhelium_ckks.material` operation whose type records the value's state or key layout, and `CapturedFunction.materials` binds each symbol to the live object. This article describes how capture creates materials, how a later call locates them, and how the preparation function recomputes the ciphertext-independent part of the function.

## How does capture create materials?

Capture (`fhelium/compile/mlir/_capture.py`) calls the function once on traced ciphertexts. A value that a recorded operation consumes and that is not traced becomes a material: its symbol is derived from the value's role, such as `rotation_key_3`, `relinearization_key`, or `group`, or taken from the `material_names` option of `fc.compile`, and its type is the MLIR type of the value. Key types carry the key role, the prime ids of the stored Q and P rows, and the digit partition (`digit_offsets`, `digit_ids`), so lowering derives the active digits and key planes from the type. Capture does not copy material contents.

ATen calls on public Tensors execute during capture. When an Engine operation consumes their results, capture records them as `fhelium_ckks.tensor_call` operations on the Tensors they read, so the compiled function recomputes them from its materials rather than storing the computed values. Plaintext encoding and compressed-plaintext preparation become `fhelium_ckks` operations in the same way. `CapturedFunction.sources` records, for each material that a call argument supplied, its path in the arguments.

Lowering adds no materials. Numerical tables that lowered operations read are `fhelium_rns.table` values described by kind and prime rows, which linking resolves against the Backend resources of the execution device ([Lowering, linking, and the Runner](linking-and-runner.md)).

## Preparation functions

`fhelium-outline-preparation` (`csrc/compiler/lib/Dialect/CKKS/Transforms/OutlinePreparation.cpp`), which `fc.compile` runs after the caller's pipeline, moves the operations of the entry `@entry` that do not depend on a function argument and whose results a dependent operation uses, such as public Tensor work and plaintext encoding, into a function `@entry_prepare`. The entry reads their results through the materials `prepared_0`, `prepared_1`, and so on, and records the preparation function in its attribute `fhelium_ckks.preparation`. Materials and batch selections of materials, which need no preparation work, stay in the entry. Private callees, such as the functions that capture creates for bootstrap calls, are left unchanged.

`fhelium.compile.mlir.Preparation` runs `@entry_prepare` through the Eager interpreter on the material table and binds the `prepared_<i>` symbols. Plaintext encoding in the preparation function rounds from the Engine's random stream in the order of the captured calls. `Preparation.rebind` updates the material table with replaced materials and reruns the preparation function only when it reads one of them. A specialization also records the version counters of the preparation inputs and reruns the preparation function when an in-place write changed one; replacing or modifying a public weight Tensor therefore recomputes its encoded plaintext without compiling again. `CompiledCallable.refresh_materials(*args)` reruns it for writes that version counters do not report.

## How does a later call locate materials?

`MaterialGuard` (`fhelium/compile/mlir/_prepare.py`) assigns each material a location with one of three roots:

| Root | Location | Example |
| --- | --- | --- |
| `arguments` | The path recorded in `CapturedFunction.sources` | A weight Tensor passed as an argument |
| `engine` | The role, rotation step and depth of a key the Engine selected from `engine.keys` | A rotation, relinearization, or conjugation key read by a keyless operation or bound to a key symbol of a Ciphertext operator |
| `function` | A path from the source function through its closure cells, defaults, globals, and bound instance attributes | `self.prepared`, a key in the closure |

A material with none of these locations stays bound as captured. Each call resolves the locations again and compares each resolved object with the bound one. The same object is reused; a different object of the same layout is rebound; a different layout, or a location that no longer resolves, makes the call prepare a new specialization. A Tensor's layout is its shape, strides, dtype, device, storage offset, and conjugation and negation bits; a key's layout is its type, prime ids, digit partition, rotation step, and the layout of its data; a CKKS value's layout is its value state and the layouts of its Tensors. Material contents are not compared, so in-place updates of a bound Tensor are visible to later executions. The guard's `located` and `unlocated` counts appear in `stats()["specializations"]`.

The guard keeps weak references to the bound objects, so the identity comparison costs one dereference per material and a released object reads as replaced. `Specialization` (`fhelium/compile/mlir/_compile.py`) holds `arguments`-rooted materials through weak references with a release callback and holds the other materials, the prepared materials, and the payload Tensors in `constants` strongly. When an `arguments`-rooted material is released, the callback removes its payloads from `constants`, and, when `@entry_prepare` reads it, the `prepared_<i>` materials, from the specialization and from the captured and linked function it retains. `PreparedStreams` (`fhelium/compile/_streams.py`) refers to materials weakly and registers their storage with each consumer stream through `record_stream`, so the caching allocator reuses released storage only after the queued work on those streams. The linked function keeps the first call's argument layouts as fake Tensors rather than its payloads.

A key from `Engine.declare_key` has its data on the `meta` device. `_layout(value, device)` compares such data as key data on the execution device, so a generated key of the same type, prime ids, digit partition, and rotation step rebinds in its place, and the call signature (`compile/_specialization.py`) matches a declared key argument to keys on the device of the first Ciphertext argument. `prepare` and export compile without executing the linked function; `Specialization.run` raises `ValueError` while any constant is still `meta` data.

## Materials in persistent entries and artifacts

The compile cache stores material locations, not material data: a later process resolves the stored locations from its own arguments, function, and Engine, and runs the stored module's preparation function to compute the prepared materials ([The compile cache](compilation-persistence.md)). An entry whose materials are not all located records no source key. Exported artifacts record keys as `caller` materials, tables as `built` outputs of the builder calls that produce them, and other materials as `embedded` Tensors, including the computed `prepared_<i>` values. When the preparation function reads materials located in the call arguments, export records it as a per-call preparation entry and its `prepared_<i>` outputs as `prepare` materials ([Compiled artifact format](compiled-artifact-format.md)).

## Extension points

An implementation that needs a numerical table reads it from the Backend resources of its device when it lowers, or declares it through the table descriptions of `fhelium-lower-ckks-to-rns`. Place table construction beside its numerical owner, such as `backend/rns/tables.py` or `backend/ntt/tables.py`. [Registration and selection](operation-registration-and-selection.md) describes how implementations enter the registry.

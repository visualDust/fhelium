# Choose compile boundaries

A compiled function is the unit that `fc.compile` captures, transforms, links, and executes as one specialization. Where an application places `@fc.compile` determines the size of each captured module, the number of specializations, the CUDA Graph segments, the storage shared between calls, and whether a new process can reuse the compiled result without capture. This guide gives the rules that follow from capture and specialization; [Compile a callable](compile-callable.md) lists the options.

## 1. One call captures the whole function body

Calling a compiled function with new input conditions executes its Python body once under capture. Every FHElium operation reached from the body, including operations inside helper functions and library calls such as `fhelium.algorithms.linear.apply`, becomes part of one captured module, and the result is one specialization for those conditions. Python control flow runs during capture only: the module records the operations it produced.

## 2. Nested compiled functions are separate compilation units

A compiled function called from another compiled function during capture is compiled on its own. The call selects the inner function's specialization for the call's input conditions, preparing it if none matches, with the same signatures, guard, and caches as a direct call; the outer module records one `fhelium_ckks.call` of that specialization. With `on_miss="eager"`, the outer capture needs only the inner function's capture and pass pipeline, and the inner specialization compiles in the compile process alongside the outer one, which waits for it before linking. Every call site with the same conditions shares one specialization, whether it belongs to one outer function, several outer functions, or a direct call, so a layer called by several models or at several positions is captured, linked, and compiled once per distinct input condition. With `on_miss="error"`, an inner function reached with unprepared conditions raises `SpecializationMiss` during the outer capture.

At run time the outer schedule calls the inner function's linked schedule on the same stream, and an outer CUDA Graph segment covers the inner kernels. The inner temporaries are dead when the call returns, so the inner function uses the device's shared arena above the caller's temporaries, as an inlined body would. The outer call passes the Ciphertext arguments and the materials that differ between call sites: the plaintexts, keys, and Tensors among the call arguments and the prepared materials derived from them, which each call site prepares from its own arguments. Materials that the inner function reads from its closure or instance are bound once in its specialization. The result level and scale are those of the inner specialization, and the outer function's placement, fusion, and rotation hoisting stop at the call.

With `@fc.compile(inline=True)` the inner callable runs its source function instead, so its operations become part of the outer module and are compiled with the outer function's options. Inlining lets the outer passes optimize across the call, such as aligning scales or fusing operations on both sides, at the cost of compiling the inner body again in every outer function and at every call site. A call is also inlined when its Ciphertext arguments have no assigned level or scale, or when a non-Ciphertext argument is computed inside the outer function, such as a plaintext encoded during capture or a Tensor result.

## 3. Python loops unroll

A `for` loop over a Python range executes once per iteration during capture, so a loop of $k$ iterations produces $k$ copies of its operations. Module size, pass time, and kernel compilation time grow with the iteration count. Structured operations keep one operation per group regardless of the term count: `Engine.sum_plaintext_products` for a weighted sum of ciphertext-plaintext products, `Engine.sum_rotations` and `Engine.rotate_many_by_steps` for hoisted rotations, and `fhelium.algorithms.linear` for a diagonal linear transform with a baby-step/giant-step plan.

## 4. Scalars specialize by value

Python `bool`, `int`, `float`, `complex`, `str`, and `None` arguments are part of the call signature by value. Each distinct value prepares and stores another specialization; a gain that takes two values produces two specializations. Pass a value that changes per request as a Tensor or a plaintext, whose contents may change without a new specialization, and keep Python scalars for values that select the computation's structure, such as a polynomial degree.

Tensor and CKKS value arguments are specialized by their conditions: shape, strides, dtype, device, and, for CKKS values and keys, level, scale, prime ids, polynomial domain, residue representation, modulus basis, and component count. A ciphertext at another level prepares another specialization.

## 5. Methods compile per instance

Decorating a method compiles it for each instance: accessing the method on an instance returns a compiled callable bound to that instance, with its own specializations, stored in the instance `__dict__`. Attributes the method reads, such as weights, prepared plaintexts, and keys, become materials of that instance's specializations, located on each call by their attribute paths. Assignments to attributes inside a compiled method run once, during capture, and are not repeated by later calls; set state before the call.

The cache identity of a method contains its function and the attributes it reads: Engines by configuration, Tensors and CKKS values by layout, immutable values by value. Instances whose attributes have equal layouts share one cache entry, and each binds its own materials. A method that passes `self` as a value, reads a property or another descriptor, or reads an object without a supported identity is found by its captured module instead.

## 6. Graph segments follow the schedule

Compile divides each planned schedule into CUDA Graph segments at instructions that cannot be captured, such as Python calls and CPU operations, and with `graph="auto"` keeps each segment's Graph only when its replay is faster than its direct execution. The boundary of a compiled function is also a segment boundary: one larger function can form fewer, longer segments, while a chain of smaller functions replays one Graph per function and segment.

## 7. Weigh function size

| Larger compiled functions | Smaller compiled functions |
| --- | --- |
| More fusion opportunities across operations | Shorter capture and pass time |
| Fewer Graph launches per request | More reuse of one specialization in several places |
| Longer first call and more specializations when any input condition varies | One more call and result per boundary |

Compiled functions on one device share one arena for their temporaries, so splitting a computation does not multiply temporary memory; a function called from another places its temporaries above those of its callers. The output of one compiled function passed to the next is read where it lies, without a copy. Each function keeps its own output storage for the results it returns.

## 8. Keep runtime decisions outside

A compiled function records arithmetic; decisions that depend on runtime state belong in the calling code. A branch on a traced ciphertext fails during capture, and a branch on public Tensor contents is evaluated once, during capture, and baked into the specialization. Residency transitions, leases, and holds manage storage between calls; run them before the call and pass the resulting values as arguments. Request routing, admission, I/O, key selection per request, and placement decisions run between compiled calls, and their results enter as arguments.

## 9. Write cache-friendly functions

A new process finds a cached entry without capture when the function source lies in the statically checked subset and every material is located from the arguments, the function, or the Engine. The subset consists of assignments to local names, `if`, `for` over supported iterables, `return`, expressions including starred unpacking, calls of pure builtins, `math` and `torch` functions, Engine methods, other Python functions in the subset, and compiled callables, and reads of CKKS and Tensor metadata attributes, with global and closure values read through their attributes. Module attributes from `os`, `sys`, `time`, `random`, `numpy`, and `secrets`, assignments to attributes or subscripts, dynamic call targets, `**kwargs` expansion, and other statements such as `import`, `with`, and `try` fall outside the subset; the subset applies to every function the source calls. A function outside it is captured in each process and found by its captured module, which skips the pass pipeline, lowering, and linking. A function that calls other compiled functions without inlining them is also found by its captured module, which records only references to the inner specializations, together with the constant inputs and result states of the inner schedules that it calls; the inner functions are found by their own sources, so editing an inner function invalidates its entries and leaves the outer entries usable while the inner schedules keep those inputs and states.

`compiled.stats()["cache"]` reports the reason when the source falls outside the subset, for example `{'ineligible': 'Unsupported Python cache syntax: ImportFrom'}`.

## Verify the outcome

After representative calls, `len(compiled.specializations)` gives the number of specializations, `stats()["graphs"]` the segment choices, and `stats()["cache"]` the cache key in use. [Example 12](../tutorial/compile-layer.md) compiles a layer class with nested methods and a scalar gain, and [Measure and optimize a workload](measure-and-optimize.md) separates first-call and steady-state latency.

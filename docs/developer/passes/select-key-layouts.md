# `fhelium-select-key-layouts`

`fhelium-select-key-layouts` chooses evaluation-key layouts and basis conversions from numerically admitted candidates by estimated time and memory. It is a module pass at the end of `default_pipeline`, before preparation outlining. Callable compilation binds the key materials at that position in the pipeline and registers the cost provider that estimates candidates.

## Reference and selection

The reference is each captured operation's key layout and `basis_conversion`. With automatic key generation enabled, implicit Engine selections declare the configuration's default layout at their use level, independently of inventory contents. With `allow_automatic_key_generation=False`, capture selects the supplied key and its layout stays fixed. Function arguments, captured keys, prepared algorithm materials, and ordinary `switch_key` inputs also keep their bindings and layouts.

The pass reads `numerics` from `Requirement`, defaulting to `"bounded"`. `"bitwise"` preserves layouts and conversions. Bounded selection admits candidates satisfying $E_P(\mathrm{candidate}) \le E_P(\mathrm{reference}) + N(1+N)/(2\,\mathrm{scale})$ under the shared key-switch noise calculation. A fixed key can still use another admitted basis conversion.

Operations with the same source level, reference layout, and layout-selection permission share one layout choice. Their predicted times are summed, while each operation can use its own conversion. A smaller key is eligible when it is predicted to be no slower; a larger key requires a gain exceeding the model's uncertainty margin. For equal key sizes, the pass selects the reference layout. The pass coordinates groups using their total key bytes and maximum workspace under the `device_memory` requirement, which defaults to 90% of Target capacity.

## Operation work

When at least two candidates of a use pass admission, the pass estimates each: it clones the use with the candidate layout and conversion and asks the registered cost provider for the work of the clone. A use with one admitted candidate takes it without an estimate. Uses with equal operand types, key layouts and options share their candidate list.

The provider (`csrc/compiler/include/fhelium-compiler/Cost/Graph.h`) returns the work graph of one operation: its kernel launches with their configurations and accesses, where an access names an operand, result, workspace or constant slot and an offset in it. The pass builds the graph of the operation's slots in a placed arena and evaluates it with the cost model of the compilation's Target, giving the predicted time and the arena bytes as workspace. [`fhelium-hoist-rotations`](hoist-rotations.md) uses the same provider.

The provider registered by callable compilation obtains the work of an operation it has not seen by lowering the operation alone: CKKS operations through [`fhelium-lower-ckks-to-rns`](lower-ckks-to-rns.md) with key switches expanded, then linking without execution and running the linked program in record mode on meta Tensors, which notes the launches of native operations and Triton kernels without executing them. No key or ciphertext data is generated; candidate keys are declared on the meta device. Recording runs the CUDA launch code and needs a local CUDA device; without one, no provider is registered and the pass keeps the reference choices. Work is kept by the operation's signature for the compilation, by its isolated module in process memory and under `work/` in the local cost-table directory (`$FHELIUM_CACHE_DIR/cost`, or `~/.cache/fhelium/cost` by default), within a namespace of the build, the residue dtype, the NTT implementation and the Target's multiprocessor count. `FHELIUM_CACHE_DIR=off` disables disk persistence of this work. Evaluation with the Target's model happens on each use, so layout and conversion decisions are recomputed for each compilation's groups and memory budget.

Selected implicit layouts become material declarations and appear in `required_keys().layouts`. The application can generate their data with `engine.create_keys(requirements, ...)`, or the callable frontend can provide missing keys when automatic generation is enabled. The pass itself operates on layout declarations and cost data.

## Implementation

Candidate layouts and the noise calculation are in `csrc/include/fhelium/key_layouts.h`, which the parameter planner of the native library shares. Candidate admission, estimation, joint selection and material rewriting are in `csrc/compiler/lib/Dialect/CKKS/Transforms/SelectKeyLayouts.cpp`; the provider of callable compilation is in `fhelium/compile/mlir/_provider.py`. The pass writes the selected choices and memory estimates to module attributes for inspection.

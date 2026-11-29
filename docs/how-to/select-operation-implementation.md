# Choose operation implementations

An *implementation* is the Backend code registered for one or more operations, identified by an implementation name; an operation is identified by its MLIR name, such as `fhelium_ckks.rotate` or `fhelium_rns.montgomery_weighted_sum`. Eager dispatch and Compile linking resolve each operation to an implementation through the same registry. Use these controls to inventory the registered implementations, request a named implementation where an operation accepts one, and supply a Backend with another implementation set.

## Prerequisites

Have a correct Eager evaluator or compiled callable and a clear-message reference. Keep the input state, parameter set, and measurement scope fixed while comparing candidates.

## 1. Inspect the available implementations

```python
from fhelium.backend import OperationBackend

backend = OperationBackend()
for implementation in backend.registry.implementations:
    print(implementation.name, implementation.operations)
print(backend.registry.available("fhelium_rns.montgomery_weighted_sums"))
```

`registry.available(operation)` lists the implementation names registered for one operation. `registry.resolve(operation, requested=None)` returns the implementation an unannotated operation uses: the only registered implementation that does not set `requires_request`. An implementation with `requires_request = True`, such as `triton-montgomery-weighted-sum`, runs only where an operation names it or a fused region requests it.

## 2. Request an implementation for weighted plaintext sums

`Engine.sum_plaintext_products` and `Engine.sum_plaintext_product_groups` accept `implementation=`. `None` uses native dispatch, `"auto"` selects the Triton implementation for compressed plaintext operands on CUDA and native execution otherwise, and a name selects that implementation:

```python
total = engine.sum_plaintext_products(ciphertexts, plaintexts, implementation="auto")
```

Under `fc.compile`, capture records the request as the `implementation` attribute of `fhelium_ckks.sum_plaintext_products`, and linking resolves the lowered weighted sum to the named implementation. `engine.plaintext_product_implementation(device, compressed=True, implementation="auto")` returns the name that `"auto"` selects on a device.

## 3. Select the NTT policy

```python
import fhelium as fh
from fhelium.eager import Engine

engine = Engine(fh.Preset.slots8192_scale40_depth7, ntt_backend="radix2_indexed")
```

The NTT policy selects the transform algorithm used by the NTT tables and kernels of every device the Engine uses, in Eager and in compiled functions of that Engine. [Choose an NTT implementation](choose-ntt-implementation.md) measures the compatible policies.

## 4. Supply another implementation set

```python
from fhelium import compile as fc

registry = backend.registry.with_implementations([custom_implementation])
compiled = fc.compile(layer, backend=OperationBackend(registry))
```

`with_implementations` returns a registry extended by caller-supplied implementations and, through `catalog=`, by operations the catalog does not define. A compiled callable created with `backend=` links its lowered operations through that registry. A second default implementation of an operation makes its unannotated resolution ambiguous, so an alternative for an existing operation sets `requires_request = True` and is named where it applies. Specializations linked through implementations defined outside FHElium are not stored in the persistent cache, because their source is not part of the cache identity.

## 5. Validate the selected execution

Compare decoded results against the clear-message reference before accepting performance evidence, and compare the compiled result with Eager execution of the source. [Inspect compiled IR](inspect-compiled-ir.md) shows the lowered operations and the `implementation` attribute of each fused region. Record whether timing includes capture, lowering, linking, first device-code compilation, input staging, and steady execution.

See [Operation definitions and registration](../developer/operation-registration-and-selection.md) for registration, [RNS and NTT](../developer/rns-and-ntt.md) for numerical resources, and [Generated kernels and fusion](../developer/compiled-execution-and-kernels.md) for fused execution.

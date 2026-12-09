# API map

Import the package as `import fhelium as fh`, and compilation as `from fhelium import compile as fc`. This map covers FHElium 0.70.0; [API documentation](https://fhelium.550w.host/api/) gives full signatures and state transitions.

| Module | Responsibility | Main entry points |
| --- | --- | --- |
| `fhelium` | Parameters, values, keys, serialization, scope names | `Preset`, `CkksParameters.parse`, `Ciphertext`, `Plaintext`, `CompressedPlaintext`, `EvaluationKeySet`, `EvaluationKeyRequirements`, `save_value`, `load_value`, `inspect_value`, `scope` |
| `fhelium.eager` | CKKS evaluation and material creation | `Engine(parameters, keys=None, allow_automatic_key_generation=True, allow_automatic_key_replication=False, expand_keys=True)` |
| `fhelium.algorithms.linear` | Diagonal linear maps | `LinearTransform`, `plan`, `DirectPlan`, `BsgsPlan`, `prepare`, `apply`, `radix2_dft` |
| `fhelium.algorithms.polynomial` | Fitting, planning, and evaluating polynomials | `Polynomial`, `chebyshev_fit`, `plan`, `prepare`, `evaluate`, `BlockedChebyshevPlan`, `BalancedPowerPlan`, `PatersonStockmeyerPlan`, `HornerPlan` |
| `fhelium.bootstrap` | Full-slot and periodic-message refresh | `plan`, `create_evaluation_keys`, `prepare`, `bootstrap`, individual coefficient/slot and EvalMod stages |
| `fhelium.compile` | Capture, specialization, passes, execution, artifacts | `compile`, `capture`, `Pipeline`, `default_pipeline`, `default_lowering`, `export`, `load`, `SpecializationMiss`, `Platform` |
| `fhelium.testing` | Encrypted-versus-Tensor comparisons | `compare`, `Comparison`, `shadow_records`, `clear_shadow_records` |
| `fhelium.runtime` | Reusable storage, streaming, manual Graph capture | `DoubleBuffer`, `ReusableValueBuffer`, `pin_value_tree`, `value_tree_nbytes`, `CudaGraphProgram` |
| `fhelium.residency` | Host/device placement under budgets | `ResidencyManager`, `ResidencyPlan`, `PINNED_HOST`, `cuda_location` |
| `fhelium.store` | Named value storage | `ValueStore`, `ValueCollection`, `StoredValueRef` |
| `fhelium.distributed` | Collectives over encrypted values | `init_process_group`, `broadcast_ciphertext`, `all_reduce_ciphertext`, `reduce_ciphertext`, `shutdown` |
| `fhelium.native` | Installation and native library status | `native_status`, `native_available`, `cmake_prefix_path` |

## Engine operations by purpose

| Purpose | Methods |
| --- | --- |
| Key creation and selection | `create_secret_key`, `create_public_key`, `create_relinearization_key`, `create_rotation_key`, `create_conjugation_key`, `create_keys`, `declare_key`, `keys`, `rotation_key`, `relinearization_key`, `attach` |
| Encoding and encryption | `encode`, `decode`, `encrypt_message`, `decrypt_message`, `prepare_compressed_plaintext`, `prepare_plaintext_for_multiplication`, `prepare_plaintext_for_addition` |
| Arithmetic | `add`, `subtract`, `negate`, `add_plaintext`, `multiply`, `multiply_plaintext`, `multiply_constant`, `multiply_integer_scalar`, `relinearize` |
| Basis and scale | `rescale`, `mod_switch`, `levels_remaining`, `rescale_divisor`, `rescale_output_scale`, `reinterpret_at_scale` |
| Polynomial domain | `coefficient_domain_to_ntt_domain`, `ntt_domain_to_coefficient_domain` |
| Rotations | `rotate_by_step`, `rotate_with_key`, `rotate_many_by_steps`, `rotate_many_with_keys`, `conjugate` |
| Structured sums | `sum_plaintext_products`, `sum_plaintext_product_groups`, `sum_rotated_plaintext_product_groups`, `sum_integer_scalar_products`, `sum_rotations`, `sum_ciphertexts`, `sum_ciphertext_batch` |

Ciphertext operators include `+`, `-`, `*`, unary `-`, `.roll`, `.sum`, `torch.roll`, and `torch.sum`. They use the Engine attached to the value and manage common state transitions. Direct Engine calls expose the transition documented by each method.

## Compilation and observation

`compiled.prepare(*args)` prepares a signature, `compiled.required_keys(*args)` reports key requirements, `compiled.wait()` joins background compilation, `compiled.stats()` reports compilation and execution, and `compiled.clear()` releases specializations. `compiled.reference` accesses the original function. `on_miss` accepts `"eager"`, `"compile"`, or `"error"`; the default comes from `fh.knobs.on_miss` / `FHELIUM_ON_MISS` when the callable is created.

```python
@fh.scope("model")
def model(x):
    with fh.scope("projection"):
        return projection(x)

result = model(encrypted)
```

`fh.scope` names nested regions with `/`-separated paths. It works as a context manager, `@fh.scope("name")`, or `@fh.scope` using the function name.

## Command-line tools

| Command | Purpose |
| --- | --- |
| `fhelium version` | Inspect the package and native build |
| `fhelium platform show` | Inspect the devices and interconnect of this machine |
| `fhelium platform calibrate --devices 0` | Measure platform and operation costs on the selected NVML index or PCI bus ID; a comma-separated list selects several devices |
| `fhelium platform export calibration.json` | Export local calibration |
| `fhelium platform import calibration.json --name comparison` | Install a named platform |

See [programming](programming.md), [compile and deploy](compile-deploy.md), and [performance](performance.md) for worked usage.

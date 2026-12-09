# Captured IR and pass pipelines

**Example source:** [`examples/13_compile_pipeline.py`](https://github.com/VisualDust/fhelium/blob/main/examples/13_compile_pipeline.py)

Example 13 shows the MLIR module that Compile captures from an Eager function and composes the pass pipeline that runs on it. It captures $(x + \mathrm{roll}(x, 3))^2$, prints the captured `fhelium_ckks` function, extends the default pipeline with MLIR's canonicalizer, compiles the function with that pipeline, and reports the operation counts after the pipeline and after lowering, together with the error against the clear result and against Eager.

## Run

```bash
python examples/13_compile_pipeline.py
python examples/13_compile_pipeline.py --rotation 5
```

`--rotation` selects the rotation step $s$, and `--device` the execution device. The example uses the preset `slots8192_scale40_levels7`.

## The function

```python
def rotated_square(x):
    mixed = engine.add(x, engine.rotate_with_key(x, rotation_key))
    ntt = engine.coefficient_domain_to_ntt_domain(mixed)
    return engine.relinearize(engine.multiply(ntt, ntt), relinearization_key, rescale=True)
```

The function reads `rotation_key` and `relinearization_key` from its closure. It adds a rotation to the input in the coefficient domain, converts the sum to the NTT domain with Montgomery residues, squares it, and relinearizes with rescale, which takes the product from three to two components and from level 0 to level 1.

## Capture

```python
captured = fc.capture(rotated_square, engine, (x,))
print(captured.to_text())
```

`fc.capture` calls the function once on a traced ciphertext and records each Engine call as an operation. The printed function, with the chain attribute and type parameters abbreviated, is:

```text
func.func @entry(%arg0: !fhelium_ckks.ciphertext<level = 0, scale = 34608298348641.012, domain = coefficient, residues = standard, components = 2>)
    -> !fhelium_ckks.ciphertext<level = 1, scale = 1105505280162.5217, domain = coefficient, residues = standard, components = 2> {
  %0 = fhelium_ckks.material "rotation_key_3" : !fhelium_ckks.key<role = "rotation", prime_ids = [0, ..., 14], digit_offsets = [0, 3, 6, 8, 10, 12], ...>
  %1 = fhelium_ckks.rotate %arg0, %0 {step = 3}
  %2 = fhelium_ckks.add %arg0, %1
  %3 = fhelium_ckks.to_ntt %2                     // domain = ntt, residues = montgomery
  %4 = fhelium_ckks.multiply %3, %3               // scale = 1.1977e27, components = 3
  %5 = fhelium_ckks.material "relinearization_key" : !fhelium_ckks.key<role = "relinearization", ...>
  %6 = fhelium_ckks.relinearize %4, %5 {rescale = true}   // level = 1, scale = 1.1055e12
  return %6
}
```

Every value type carries the state Eager assigns. The product's scale is the square of the input scale, $\Delta^2 \approx 1.198\times 10^{27}$, and the rescale divides it by the binary64 rescale ratio $\rho_0$ of level 0, giving $1.106 \times 10^{12}$ at level 1. The keys appear as `fhelium_ckks.material` operations whose types record the key role, its prime ids (ids 0–11 name the twelve Q primes and 12–14 the three P primes of this preset), and its digit partition. `captured.materials` binds the symbols `rotation_key_3` and `relinearization_key` to the key objects.

## Compose the pipeline

```python
pipeline = fc.Pipeline((*fc.default_pipeline().passes, "func.func(canonicalize)"))
pipeline.run(captured)
```

`fc.default_pipeline()` assigns unassigned levels and scales, places and lowers `fhelium_logical` arithmetic, folds identities, and runs common-subexpression elimination. The captured function already has assigned state and contains only written CKKS operations, so these passes leave its eight operations unchanged; `func.func(canonicalize)` is an upstream MLIR pass appended by its textual name.

## Compile with the pipeline

```python
compiled = fc.compile(rotated_square, engine=engine, pipeline=pipeline, cache=False)
result = compiled(x)
(specialization,) = compiled.specializations
linked = specialization.compiled.captured.function
```

`cache=False` makes the call compile in this process, so `specialization.compiled` holds the lowered function even when an earlier run stored the specialization in the persistent cache. `fc.compile` runs the pipeline on its own capture of the call, then preparation outlining, which finds no ciphertext-independent work here, rotation hoisting, CKKS-to-RNS/NTT lowering, fusion, and linking. The lowered function, which `specialization.compiled.captured` holds, has 50 operations: 21 `fhelium_rns.table` values that linking resolves to Backend tables, the two key materials, 10 `fhelium_rns.hybrid_modup_digit` operations of the two hybrid key switches (five active digits each), a coefficient automorphism for the rotation, two `fhelium_rns.extract_component` operations, the ModDown operations `moddown_qp_to_q` and `moddown_add_rescale`, and 11 `fhelium_rns.fused` regions that generated Triton kernels execute.

## Output

```text
stage              operations  by name
after pipeline     8           {'fhelium_ckks.material': 2, 'fhelium_ckks.rotate': 1, 'fhelium_ckks.add': 1, 'fhelium_ckks.to_ntt': 1, 'fhelium_ckks.multiply': 1, 'fhelium_ckks.relinearize': 1, 'func.return': 1}
lowered and fused  50          {'fhelium_rns.table': 21, 'fhelium_ckks.material': 2, 'fhelium_rns.coefficient_automorphism': 1, 'fhelium_rns.extract_component': 2, 'fhelium_rns.hybrid_modup_digit': 10, 'fhelium_rns.fused': 11, 'fhelium_rns.moddown_qp_to_q': 1, 'fhelium_rns.moddown_add_rescale': 1, 'func.return': 1}

result                   value
level                    1
scale                    1.105505e+12
max abs error            2.138e-08
max difference to Eager  0.000e+00
```

The compiled result has the level and scale of the captured result type, and its decryption equals the decryption of Eager execution of the same function. `specialization.timings` reports the host seconds of each stage; linking, which compiles the generated kernels, dominates the first call.

[Compose a pass pipeline](../how-to/compose-pass-pipeline.md) describes pipeline composition, [Inspect compiled IR](../how-to/inspect-compiled-ir.md) the inspection of each stage, and [Compiler IR](../concepts/compiler-ir.md) the dialects and types.

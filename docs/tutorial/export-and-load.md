# Export and load a compiled callable

**Example source:** [`examples/15_compile_export_load.py`](https://github.com/VisualDust/fhelium/blob/main/examples/15_compile_export_load.py)

`fhelium.compile.export` writes the linked execution of a compiled callable for a set of named example calls to one artifact file. `fhelium.compile.load` reads the file in another process and returns fixed programs that run without capture, transformation, linking, or Triton compilation. Example 15 separates the two roles of an encrypted service: a client that owns the secret key and a server that holds only the artifact, the evaluation keys, and the per-call inputs.

## Run the example

```bash
python examples/15_compile_export_load.py
python examples/15_compile_export_load.py --device cpu --output-dir /tmp/fhelium-export
```

The client writes `layer.fhelium`, the rotation key file, the encrypted input, and the weight Tensor as `weight.fhelium`, starts the server as a separate Python process, and decrypts the server's `output.fhelium`. It prints the file sizes and the result's Q prime count, scale, and error. With `--output-dir`, the files remain and the example prints a command line for `examples/cpp/load_artifact` that reads the same artifact, key, input, and weight.

## Client: compile and export

```python
declared_key = engine.declare_key(RotationKey, rotation_step=1)

@fc.compile
def layer(value: Ciphertext, weight: torch.Tensor) -> Ciphertext:
    plain = engine.prepare_compressed_plaintext(weight, basis=value.prime_ids, device=value.device)
    rotated = engine.add(value, engine.rotate_with_key(value, declared_key))
    product = engine.multiply_plaintext(engine.coefficient_domain_to_ntt_domain(rotated), plain)
    return engine.rescale(engine.ntt_domain_to_coefficient_domain(product))

fc.export(layer, artifact, signatures={"layer": (x, weight)}, overwrite=True)
fh.save_value(rotation_key, directory / "key-rotation-1.fhelium", overwrite=True)
fh.save_value(x, directory / "input.fhelium", overwrite=True)
save_container(directory / "weight.fhelium", {"0": weight}, {}, overwrite=True)
```

`layer` computes $(x+\operatorname{roll}(x,1))\odot w$ for a 16-slot period tiled over 8192 slots, with one rescale from the highest-level chain basis to the second. The weight $w$ is a Tensor argument of each call.

`engine.declare_key(RotationKey, rotation_step=1)` returns a rotation key with the prime rows and digit partition that `create_rotation_key(1, ...)` produces and its data on the `meta` device, so the function is compiled against the key's layout without key data or a secret key. `signatures` maps entry names to example calls; `export` compiles each call without running it and stores its planned schedule as the named entry, here `layer`, together with a copy planned with CUDA Graph segments. The rotation key is recorded as a key material with its role and prime and digit layout, and the client saves its generated rotation key as a separate value file.

The compressed plaintext of the weight does not depend on the ciphertext, so compilation outlines its encoding into the preparation function. The preparation function reads the weight argument, so export writes it as the per-call preparation entry `layer.prepare`, whose input is the caller's weight Tensor and whose output is the prepared plaintext that `layer` reads.

## Server: load and call

```python
keys = [fh.load_value(path, device=device) for path in sorted(directory.glob("key-*.fhelium"))]
layer = fc.load(directory / "layer.fhelium", keys=keys, device=device)
x = fh.load_value(directory / "input.fhelium", device=device, expected_type=Ciphertext)
weight = load_container(directory / "weight.fhelium", device)[0]["0"]
fh.save_value(layer(x, weight), directory / "output.fhelium", overwrite=True)
```

The server runs in its own process and never sees the secret key or the source of `layer`. `fc.load` matches each key object to the key materials recorded in the artifact by role and layout; a key read from a value file is compact and is expanded on its device before binding. Loading runs the artifact's table entry once, which builds the NTT, RNS, and key-switching tables on the server's device, and returns the `LoadedFunction` of the single entry; an artifact with several entries loads as a mapping from entry name to `LoadedFunction`. A loaded function is the fixed program of its example call: it passes the payload of `x` to the entry without reading its CKKS state, and `layer.states` reports the input and output states recorded at export. Before running `layer`, the loaded function runs `layer.prepare` on the weight when that Tensor was replaced or modified since the last preparation, as its version counter records.

Plaintext encoding and real-scalar arithmetic in the loaded entries round with a random stream per device, seeded from the operating system unless `fc.load(..., seed=s)` derives it as `Engine(rng_seed=s)` does on that device. With the same seed, the Python and C++ loaders produce bitwise equal outputs.

## Client: decrypt

The client reads `output.fhelium` and decrypts it with its secret key. The artifact dominates the file sizes: it contains the planned schedules, the preparation entry, kernel images, and the builder calls of the tables; the rotation key file is the next largest.

[Deploy a compiled callable](../how-to/deploy-compiled-callable.md) describes the export options, key matching, per-call preparation, and the C++ loading interface.

::: details Source
<<< @/../examples/15_compile_export_load.py
:::

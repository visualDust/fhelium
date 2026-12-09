# fhelium-heir

`fhelium-heir` is an Experimental FHElium plugin that runs CKKS programs compiled by [HEIR](https://heir.dev). HEIR lowers an MLIR program over secret tensors to a CKKS program: it chooses slot layouts and places relinearizations, rescales, and bootstraps. The plugin plans that program on an FHElium configuration and translates HEIR's output into a Python module. The module's server function issues FHElium Engine operations and is compiled with `fhelium.compile`; its client functions encrypt inputs and decrypt results in HEIR's slot layouts.

The plugin reads the output syntax of the HEIR nightly named by `fhelium_heir.HEIR_NIGHTLY` (`nightly-2026.11.29`). Its interface and generated modules can change between releases.

## Installation

Install FHElium first, then install the plugin from this directory:

```bash
python -m pip install ./plugins/heir
```

In the repository's uv developer environment, `uv sync` installs the plugin in editable mode. Translation needs no HEIR installation; producing a new HEIR output needs a `heir-opt` executable of the matching nightly.

## Usage

The workflow has three steps: generate HEIR options for an FHElium configuration, compile the MLIR program with `heir-opt`, and translate HEIR's output.

```python
import torch
import fhelium as fh
import fhelium_heir

parameters = fh.CkksParameters.catalog_suffix_chain(logN=14, scale_bits=40, level=6, p_count=2)

# 1. HEIR parameter file and heir-opt arguments for this configuration.
options = fhelium_heir.heir_options(parameters, parameter_file="params.yaml")
open("params.yaml", "w").write(options.parameters)
print(" ".join(options.command("heir-opt", "matvec.mlir")))  # 2. run this, saving stdout

# 3. Translate the generic-form CKKS output and load the generated module.
program = fhelium_heir.load("matvec.ckks.mlir", parameters)

engine = program.engine(device="cuda:0", allow_automatic_key_generation=False)
program.create_keys(engine, device="cuda:0")
x = torch.tensor([0.5, -0.25, 0.75, 1.0], dtype=torch.float64, device="cuda:0")
result = program.matvec(engine, program.encrypt_arg0(engine, x))
print(program.decrypt_result0(engine, result))
```

`fhelium_heir.compile_source(source, parameters, heir_opt="heir-opt")` runs all three steps. `fhelium_heir.translate(..., output="program.py")` writes the module source, which `fhelium_heir.load_file` imports and `fhelium.compile` can cache on disk. The command line offers the same steps:

```bash
python -m fhelium_heir options --parameters-file parameters.json --output-dir build   # prints heir-opt arguments
python -m fhelium_heir translate matvec.ckks.mlir --parameters-file parameters.json -o program.py
```

`parameters.json` holds `CkksParameters.dumps()`; `--preset` names a built-in preset instead.

## Generated module

| Name | Content |
| --- | --- |
| `<function>(engine, ...)` | The server computation under `fhelium.compile`; `.reference` is the Eager function. Ciphertext tensors are Python lists. |
| `encrypt_arg<i>`, `encrypt_zero<i>`, `decrypt_result<i>` | Client functions that pack, encrypt, decrypt, and unpack in HEIR's slot layouts. |
| `engine(device=None, **options)` | An Engine for `PARAMETERS`; with `device`, it also installs a secret key and a public key. |
| `create_keys(engine, secret_key=None, *, device=None)` | Adds the relinearization and rotation keys at the levels where the server computation uses them. |
| `bootstrap_plan(engine)`, `prepare_bootstrap(engine, ...)` | Present when HEIR inserted bootstraps; prepare one refresh per bootstrap input signature after the bootstrap keys exist. |

## Bootstrapping

Pass keyword arguments of `fhelium.bootstrap.plan` as `plan` to both `heir_options` and the translator, for example `plan={"intermediate_weight": 48}` with `fh.Preset.slots32768_scale40_levels29_boot13`. HEIR then plans application levels from the plan's output level to one level before its source level and bootstraps when a ciphertext reaches level 0.

## Example

`examples/translate_matvec.py` runs a checked-in HEIR compilation of an $8\times4$ matrix-vector product (`examples/matvec.mlir` → `examples/matvec.ckks.mlir`) through Eager execution and `fhelium.compile` and compares the decrypted result with the clear product. `--heir-opt PATH` regenerates the HEIR output first.

## Scope

The translator reads CKKS arithmetic, relinearization, rescale, level reduction, rotation, and bootstrap operations, structured `scf.for`/`scf.if` control flow with integer bounds, and static-shape tensors of ciphertexts. It rejects BGV/BFV modules, HEIR `kernel` operations (generate with `hasKernelLinearTransform=0` and `hasKernelChebyshev=0`, as `heir_options` does), `scf.while`, and floating-point arithmetic in the server computation. HEIR's parameter selection and noise analysis do not certify the translated program; its security is that of the FHElium configuration and keys used to run it. The documentation page [Translate HEIR programs](https://fhelium.550w.host/how-to/translate-heir-programs) describes the level and scale correspondence.

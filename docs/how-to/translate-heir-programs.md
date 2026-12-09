# Translate HEIR programs

The `fhelium-heir` plugin executes CKKS programs compiled by [HEIR](https://heir.dev) with FHElium. HEIR lowers an MLIR program over secret tensors to a CKKS program with slot layouts, relinearizations, rescales, and bootstraps; the plugin plans that program on an FHElium configuration and translates HEIR's output into a Python module whose server function runs under `fhelium.compile`. This guide generates the HEIR options for a configuration, compiles and translates a program, provisions its keys, and runs it with and without bootstrapping.

::: warning Experimental
`fhelium-heir` is an Experimental plugin. Its interface, its generated modules, and the HEIR syntax it reads can change between releases. It reads the output of the HEIR nightly named by `fhelium_heir.HEIR_NIGHTLY`.
:::

## Prerequisites

Install FHElium and then the plugin from the repository's `plugins/heir` directory with `python -m pip install ./plugins/heir`; in the uv developer environment `uv sync` installs it. Obtain a `heir-opt` executable of the matching HEIR nightly. The program must take its secret inputs as function arguments with the `{secret.secret}` attribute, for example the matrix-vector product below.

```text
func.func @matvec(%arg0 : tensor<4xf32> {secret.secret}) -> tensor<8xf32> {
  %matrix = arith.constant dense<[[0.0, 1.0, 2.0, 3.0], ...]> : tensor<8x4xf32>
  %out = arith.constant dense<0.0> : tensor<8xf32>
  %0 = linalg.matvec ins(%matrix, %arg0 : tensor<8x4xf32>, tensor<4xf32>) outs(%out : tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
```

## 1. Plan the program on a configuration

HEIR and FHElium count remaining rescale steps. `heir_options` selects the inclusive FHElium range `(bottom, top)` returned by `fhelium_heir.level_range`; HEIR level $h$ corresponds to FHElium level $h+\mathrm{bottom}$. Without a bootstrap plan, `headroom_bits` can exclude the lowest FHElium levels. With a plan, `bottom` is one above the source level because HEIR's bootstrap model divides by its level-0 modulus, and `top` is the refreshed output level. The integer offset preserves that usable subchain while keeping the same decreasing level direction.

```python
import fhelium as fh
import fhelium_heir

parameters = fh.assemble_chain(
    ring=fh.Ring(logN=14), rescales=(40,) * 6, terminal=40, auxiliary=(2, 60), scale=2.0**40
)
options = fhelium_heir.heir_options(parameters, parameter_file="params.yaml")
open("params.yaml", "w").write(options.parameters)
print(options.levels)              # (0, 5)
print(options.command("heir-opt", "matvec.mlir"))
```

Without a bootstrap plan, `bottom` is the lowest level whose basis modulus exceeds its default scale by `headroom_bits` bits (default 20), so HEIR level 0 decodes values with $|x|<2^{19}$. `top` is the highest level above it whose intervening rescale ratios fit HEIR's 64-bit moduli. The arguments select greedy ciphertext management with level budget `top - bottom` and disable HEIR's linear-transform and Chebyshev kernels, whose operations the translator does not read. `pipeline_options` adds or replaces `--mlir-to-ckks` options.

## 2. Compile with HEIR

Run the returned command. It prints the CKKS module in MLIR's generic form, which the translator parses:

```bash
heir-opt --annotate-module="backend=openfhe scheme=ckks" \
  --apply-config-override="config=bootstrapLevelsConsumed=0,hasKernelLinearTransform=0,hasKernelChebyshev=0" \
  --mlir-to-ckks="parameter-file=params.yaml ciphertext-management-style=greedy greedy-level-budget=5 scaling-mod-bits=40" \
  --mlir-print-op-generic --mlir-print-local-scope matvec.mlir > matvec.ckks.mlir
```

`fhelium_heir.compile_source(source, parameters, heir_opt=...)` performs steps 1–3 in one call.

## 3. Translate and load

```python
source = fhelium_heir.translate("matvec.ckks.mlir", parameters, output="matvec_program.py")
program = fhelium_heir.load_file("matvec_program.py")
```

Pass the same `parameters`, `plan`, and `headroom_bits` given to `heir_options`; they determine the chain basis of each HEIR level. The command `python -m fhelium_heir translate matvec.ckks.mlir --parameters-file parameters.json -o matvec_program.py` performs the same translation for a configuration saved from `CkksParameters.dumps()`. A module written to a file is eligible for the disk cache of `fhelium.compile`; `fhelium_heir.load` returns a module translated in memory.

The translator evaluates the client and preprocessing functions of the HEIR module at translation time and emits:

| Name | Content |
| --- | --- |
| `PARAMETERS`, `engine(device=None, **options)` | The configuration and an Engine for it; with `device`, `engine` also installs a secret key and a public key. |
| `matvec(engine, arg0, ...)` | The server computation, compiled with `fhelium.compile`; `matvec.reference` is the Eager function. Arguments and results that HEIR types as tensors of ciphertexts are Python lists. |
| `encrypt_arg<i>(engine, value, public_key=None)` | Packs argument `i` into HEIR's slot layout and encrypts it on the basis and at the scale of the server function's argument. |
| `encrypt_zero<i>(engine, public_key=None, device=None)` | Encrypts a zero ciphertext that HEIR passes as an additional server argument. |
| `decrypt_result<i>(engine, value, secret_key=None)` | Decrypts result `i` and gathers its elements from HEIR's slot layout. |
| `create_keys(engine, secret_key=None, *, device=None)` | Adds the relinearization and rotation keys to `engine.keys` for the chain bases on which the server computation uses them. |
| `RELINEARIZATION_DEPTHS`, `ROTATIONS` | The key requirements read by `create_keys`; a HEIR rotation by $k$ is the FHElium step $-k$. |

HEIR's preprocessed plaintexts become Tensor constants that the server function encodes on the basis and at the scale of each use. A layout of $R$ requested slots is repeated over all $N/2$ slots, which preserves HEIR's cyclic rotations over $R$ slots.

## 4. Execute

```python
import torch

engine = program.engine(device="cuda:0", allow_automatic_key_generation=False)
program.create_keys(engine, device="cuda:0")
x = torch.tensor([0.5, -0.25, 0.75, 1.0], dtype=torch.float64, device="cuda:0")
result = program.matvec(engine, program.encrypt_arg0(engine, x))
print(program.decrypt_result0(engine, result))
```

The server needs only the public evaluation keys: build its Engine with `keys=engine.keys` and no secret key, and attach the client's ciphertexts. `examples/translate_matvec.py` in `plugins/heir` runs this program from a checked-in HEIR output and compares the result with $Wx$.

## Bootstrapping

HEIR inserts `ckks.bootstrap` when a computation exceeds the level budget. Plan such a program with keyword arguments of `fhelium.bootstrap.plan`; `preset` names the profile.

```python
parameters = fh.Preset.slots32768_scale40_levels29_boot13
plan = {"intermediate_weight": 48}
options = fhelium_heir.heir_options(parameters, plan, parameter_file="params.yaml")
print(options.levels)              # (16, 28)
# heir-opt ... as in step 2
program = fhelium_heir.load("iterate.ckks.mlir", parameters, plan=plan)
```

For source level $s$ and output level $b$, the exposed range is $(s+1,b)$. HEIR fresh and refreshed ciphertexts both start at its highest level, corresponding to FHElium level $b$. When HEIR bootstraps a pending product, the translator rescales it to level $s$ if this moves its scale toward the bootstrap input scale; other inputs are switched to the source basis. The refreshed result is switched to the level required by HEIR. Each distinct bootstrap input scale has its own prepared refresh, listed in `BOOTSTRAP_INPUTS`:

```python
import fhelium.bootstrap as bootstrap

engine = program.engine(device="cuda:0", allow_automatic_key_generation=False)
bootstrap.create_evaluation_keys(engine, program.bootstrap_plan(engine), engine.secret_key, into=engine.keys)
program.create_keys(engine, device="cuda:0")
program.prepare_bootstrap(engine, device="cuda:0")
```

## Level and scale

Every translated value carries the prime ids of its chain basis and an actual scale. A product has the product of its operands' scales, and a rescale from chain basis $B_d$ divides the scale by the configuration's rescale ratio $\rho_d$, which can differ from HEIR's nominal power of two. FHElium's additions require operands of equal actual scale, so the translator solves the encoding scale of each plaintext and the encryption scale of each input such that every addition in the program sees equal float64 scales; the solved scales are literals in the generated module. A level switch to a modulus that is a subset of the source basis keeps the scale; other switches use the configuration's default scale at the target level.

## Supported programs

The translator reads CKKS modules with `ckks.add`, `sub`, `negate`, `mul`, `add_plain`, `sub_plain`, `mul_plain`, `relinearize`, `rescale`, `level_reduce`, `rotate`, and `bootstrap`, their `lwe` ring counterparts, `scf.for` and `scf.if` with integer bounds and conditions, integer `arith` operations, and `tensor` operations on ciphertext tensors of static shape. It rejects BGV and BFV modules, `kernel` operations, `scf.while`, floating-point arithmetic in the server computation, and plaintexts whose slot count does not divide $N/2$, with a `fhelium_heir.UnsupportedProgram` error that names the construct. HEIR's security and noise analysis applies to its own parameters; the security of the translated program is that of the FHElium configuration and keys used to run it.

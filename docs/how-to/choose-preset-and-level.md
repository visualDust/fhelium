# Choose a preset and modulus chain

Choose a CKKS parameter set from the circuit's slot capacity, rescale schedule, precision, range, security budget, and memory requirements, then validate it against a cleartext oracle before optimizing execution.

## Prerequisites

Write the clear-message calculation and define its output precision and input magnitude requirements. The same planning applies to Eager operations and to the CKKS operations of a compiled function.

## Read a preset name

Preset values have the form

```text
slots{capacity}-scale{bits}-rescales{count}
slots{capacity}-scale{bits}-rescales{count}-boot{k}
```

and the Python members replace hyphens with underscores. `slots16384-scale40-levels16` (`fh.Preset.slots16384_scale40_levels16`) resolves to 16,384 complex slots, a modulus chain of 17 bases that allows 16 rescales, and default scale $2^{40}$ on the last basis.

- The scale field is $\log_2$ of `parameters.chain.scales[-1]`. The default scales of earlier bases are derived from the rescale ratios and stay within about one bit of it; the first basis may hold a larger scale when its first rescale ratio exceeds the target.
- The rescales field is `len(parameters.chain) - 1`, the number of rescales available from the highest-level chain basis.
- A `-boot{k}` suffix marks a chain for full-slot bootstrapping: its first 16 rescales form the segment consumed by the default `"3/38"` profile of `fhelium.bootstrap.plan`, leaving `k` application rescales after each refresh. These presets use chain primes of about 25, 28, and 30 bits; the key layout of a basis takes its auxiliary primes from the spare primes and from the chain primes outside that basis.

The residue dtype follows the prime widths: the Engine selects `torch.int32` residues when every configured prime is below $2^{30}$ and `torch.int64` otherwise. Every built-in preset uses primes below $2^{30}$ and therefore runs with `torch.int32`; `engine.dtype` reports the selection.

## Built-in presets

Every preset resolves to a prime pool `parameters.primes` and a modulus chain `parameters.chain` whose bases are tuples of prime ids, the positions of primes in the pool. The table lists the number of rescales, the number of chain primes (the primes of the highest-level basis) and of spare primes (the pool primes outside every chain basis, which supply key-switch auxiliary moduli), the bit length of the pool product, and the security budget for the ring dimension.

| Python member | `logN` | slots | scale bits | rescales | chain / spare primes | pool bits / budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Preset.slots8192_scale30_levels9` | 14 | 8,192 | 30 | 9 | 11 / 4 | 430 / 430 |
| `Preset.slots8192_scale40_levels7` | 14 | 8,192 | 40 | 7 | 12 / 3 | 430 / 430 |
| `Preset.slots8192_scale50_levels5` | 14 | 8,192 | 50 | 5 | 11 / 4 | 430 / 430 |
| `Preset.slots16384_scale30_levels22` | 15 | 16,384 | 30 | 22 | 24 / 5 | 860 / 868 |
| `Preset.slots16384_scale40_levels16` | 15 | 16,384 | 40 | 16 | 24 / 6 | 866 / 868 |
| `Preset.slots16384_scale50_levels11` | 15 | 16,384 | 50 | 11 | 21 / 6 | 790 / 868 |
| `Preset.slots32768_scale30_levels46` | 16 | 32,768 | 30 | 46 | 48 / 11 | 1,747 / 1,747 |
| `Preset.slots32768_scale40_levels34` | 16 | 32,768 | 40 | 34 | 48 / 11 | 1,747 / 1,747 |
| `Preset.slots32768_scale50_levels27` | 16 | 32,768 | 50 | 27 | 48 / 11 | 1,738 / 1,747 |
| `Preset.slots65536_scale30_levels100` | 17 | 65,536 | 30 | 100 | 102 / 17 | 3,523 / 3,523 |
| `Preset.slots65536_scale40_levels75` | 17 | 65,536 | 40 | 75 | 103 / 16 | 3,514 / 3,523 |
| `Preset.slots65536_scale50_levels55` | 17 | 65,536 | 50 | 55 | 95 / 17 | 3,298 / 3,523 |
| `Preset.slots32768_scale40_levels20_boot4` | 16 | 32,768 | 40 | 20 | 38 / 22 | 1,747 / 1,747 |
| `Preset.slots32768_scale40_levels24_boot8` | 16 | 32,768 | 40 | 24 | 44 / 16 | 1,731 / 1,747 |
| `Preset.slots32768_scale40_levels29_boot13` | 16 | 32,768 | 40 | 29 | 50 / 10 | 1,747 / 1,747 |
| `Preset.slots32768_scale50_levels24_boot8` | 16 | 32,768 | 50 | 24 | 47 / 13 | 1,731 / 1,747 |
| `Preset.slots32768_scale50_levels28_boot12` | 16 | 32,768 | 50 | 28 | 53 / 7 | 1,747 / 1,747 |

Among the `-boot{k}` presets of one scale, a larger `k` gives more application rescales per refresh and leaves fewer spare primes, which changes key-switch decomposition and key size. `CkksParameters.parse(preset)` resolves a preset and accepts a `ring={...}` override of the ring fields. To define another parameter set, construct `CkksParameters(ring=Ring(logN), primes=..., chain=ModulusChain(bases, scales))`, build a suffix chain from ordered prime groups with `CkksParameters.suffix_chain(ring=..., groups=..., auxiliary=..., scale=...)`, or use `assemble_chain(ring=..., rescales=..., terminal=..., auxiliary=(count, bits), scale=...)`, which searches NTT primes for the bit width of each rescale ratio; primes of 30 or more bits select `torch.int64` residues.

Example 03 prints the chain bases, default scales, and rescale ratios of a preset:

```bash
python examples/03_eager_level_and_scale.py --preset slots16384-scale40-levels16
```

## 1. Specify the cleartext workload

Record:

- logical input and output shapes;
- slot packing, padding, masks, and replicated regions;
- ciphertext-ciphertext and ciphertext-plaintext multiplications;
- summation structure;
- rotations and conjugations;
- input and intermediate magnitude bounds;
- output error requirements.

Implement a cleartext oracle with the same packing and rotation convention.

## 2. Determine slot capacity

A ring with `logN = k` provides $S=2^{k-1}$ complex slots. Count physical packed slots, including padding and intermediate layouts, and select the smallest ring that accommodates them under the security budget.

## 3. Draw the basis and scale schedule

For each value, annotate:

```text
operation
basis before
actual scale before
primes dropped and restored, if any
basis after
actual scale after
```

Count `engine.rescale` calls on every execution path, including the rescales consumed by algorithm calls such as `fhelium.algorithms.linear.apply` and `fhelium.algorithms.polynomial.evaluate`, whose plans report `consumed_levels`. Addition preserves the basis; multiplication preserves the basis and multiplies actual scales; one rescale moves from basis $B_i$ to the next chain basis $B_{i-1}$ and divides the actual scale by the rescale ratio $\rho_i$.

Verify that the number of rescales on every path is at most `len(parameters.chain) - 1`, which `engine.levels_remaining(value)` reports for a value; for a bootstrapped circuit, verify that each segment between refreshes fits the `k` application rescales. Calculate scale transitions with `parameters.rescale_divisor(basis)` or `engine.rescale_output_scale(input_scale, basis)` and default scales with `parameters.chain.scale(basis)`, rather than assuming a prime width from the preset name.

## 4. Check precision and range

Evaluate fractional error and integer headroom together. Exercise:

- representative and maximum input amplitudes;
- positive and negative values;
- wide sums and multiplication chains;
- several random seeds;
- early, middle, and final chain bases used by the circuit.

Record the observed error distribution under the intended output criterion.

## 5. Check memory and key requirements

At each important basis, record its prime count and the value size. Evaluation-key storage depends on the key layout of its source basis, hybrid digit decomposition, and required rotation inventory; see [Manage evaluation keys](provision-keyset.md). Measure peak temporary storage for the actual operation schedule.

## 6. Preserve parameter identity

Store or report:

- the preset, when one was used;
- `CkksParameters.dumps()` output, or its ring, prime pool, chain bases and scales;
- default scales of the bases used and the actual scales;
- the chain bases of checkpoints;
- active `prime_ids` at a failure;
- Engine residue dtype and target device;
- error, amplitude, and random-seed evidence.

## 7. Optimize against the same oracle

Keep the clear-message oracle and one correctness-qualified execution path as the comparison point. Introduce hoisting, retained NTT state, compilation, streaming, or distributed execution one mechanism at a time, and keep the parameter set and cleartext criterion unless the experiment is a parameter tradeoff.

## Verify the outcome

The selected configuration fits the physical packing, every rescale transition, the security budget of the prime pool, and the measured output error requirement. Keep the configuration and clear-message oracle with the evaluator, then [evaluate it eagerly](../tutorial/basic-ckks-workflow.md) or [compile it](compile-callable.md).

## Related documentation

- [Configuration and modulus chain](../concepts/ckks/context-and-modulus-chain.md)
- [Evaluator operation transitions](../concepts/ckks/evaluator-operation-transitions.md)
- [Level and scale tutorial](../tutorial/level-and-scale.md)
- [Composable CKKS bootstrapping](../concepts/ckks/composable-bootstrapping.md)

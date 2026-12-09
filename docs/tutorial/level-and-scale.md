# Modulus chain and scale

**Example source:** [`examples/03_eager_level_and_scale.py`](https://github.com/VisualDust/fhelium/blob/main/examples/03_eager_level_and_scale.py)

This example prints the modulus chain of one preset, the prime ids, default scale, and rescale ratio of selected chain bases, and then plans the scales of two plaintext products so that the rescaled result can be added to a second branch moved to the same basis by a modulus switch. It closes with a power-of-two scale allocation and a bounded scale reinterpretation.

## Run the example

```bash
python examples/03_eager_level_and_scale.py --preset slots8192-scale40-levels7
```

Select the levels of the table:

```bash
python examples/03_eager_level_and_scale.py \
  --preset slots32768-scale40-levels34 \
  --levels 33,16,0
```

## 1. Each chain basis is a set of prime ids

A resolved configuration stores

```python
parameters.primes        # prime pool q_0 ... q_{n-1}; a prime id is a position in it
parameters.chain.bases   # chain bases B_0 ... B_L, each an increasing tuple of prime ids
parameters.chain.scales  # default scale of each chain basis
```

`parameters.moduli_of(B)` lists the prime values of a basis $B$. $B_L$ contains every chain prime; the pool primes outside every chain basis, `parameters.spare_prime_ids`, supply key-switch auxiliary moduli. The `primes` and `log2 B_i` columns report $|B_i|$ and $\log_2\prod_{q\in B_i}q$, and `level` reports `engine.levels_remaining(B_i)`, which is $i$.

## 2. A rescale drops and restores primes

A rescale from $B_i$ moves a value to the next chain basis $B_{i-1}$. It drops $D_i=B_i\setminus B_{i-1}$, restores $R_i=B_{i-1}\setminus B_i$, and divides the actual scale by

$$
\rho_i=\frac{\prod_{q\in D_i}q}{\prod_{q\in R_i}q}.
$$

The `|D|/|R|` column reports the numbers of dropped and restored primes from `parameters.basis_transition(B_i, B_{i-1})`, and `log2 rho_i` reports $\log_2\rho_i$ from `parameters.rescale_divisor(B_i)`. The built-in presets combine primes near $2^{30}$ and $2^{25}$ so that $\rho_i$ is close to the preset scale while the prime count falls by one or two per rescale.

`parameters.chain.scale(B_i)` is the scale used when a value is created on $B_i$ without a `scale` argument; the `log2 scale` column lists it. The level-0 entry equals the preset scale, and higher levels satisfy $\Delta_i=\sqrt{\Delta_{i-1}\rho_i}$, so a product of two default-scale values on $B_i$ rescales to $\Delta_{i-1}$.

The `CT size` column shows that a ciphertext on $B_L$ is the largest. A two-component ciphertext stores approximately $2\,|B_i|\,N\,W$ bytes, where $W$ is the residue element size; the header line reports the residue dtype selected from the prime widths, `int32` for every built-in preset.

## 3. Plan two plaintext products against the actual ratio

Every value owns its actual binary64 scale. Two plaintext products multiply it and keep the basis, and one rescale divides by $\rho_i$:

$$
\Delta(c_{\mathrm{out}})=\frac{\Delta(c_{\mathrm{in}})\Delta(p_1)\Delta(p_2)}{\rho_i}.
$$

The example reads $\rho_0$ before encoding either plaintext and solves for the second scale that reaches a chosen target:

```python
rescale_ratio = engine.rescale_divisor(source.prime_ids)
first_scale = float(1 << (math.floor(math.log2(target_scale)) // 2))
second_scale = target_scale * float(rescale_ratio) / (source.scale * first_scale)
```

`engine.rescale_output_scale(pre_rescale_scale, basis)` computes the recorded scale after one rescale from `basis` without residue arithmetic; the example prints it beside the target.

## 4. Align the basis independently from the scale

The second branch stays on $B_L$ until a modulus switch moves it to $B_{L-1}$:

```python
switched_source = engine.mod_switch(source, parameters.chain.next(source.prime_ids))
target_scale = switched_source.scale
```

When $B_{L-1}\subseteq B_L$, the switch selects rows and keeps the scale; otherwise it multiplies by an integer and rescales, and the result records `parameters.chain.scale(B_{L-1})`. The example uses the switched scale as the target of the planned product, so the two branches have the same prime ids and the same binary64 scale, and `engine.add(planned, switched_source)` receives compatible operands.

## 5. Reinterpret a mismatched scale within a bound

Replacing $\rho_0$ by the nearest power of two $2^k$ in the allocation gives the scale $\Delta_t2^k/\rho_0$ after rescale, which differs from the target $\Delta_t$ by the factor $2^k/\rho_0$; the example prints that relative difference. A bounded reinterpretation records the target scale and leaves the residues unchanged:

```python
reinterpreted = engine.reinterpret_at_scale(
    approximate, target_scale, max_relative_change=args.reinterpret_bound
)
```

The decoded message is multiplied by `old_scale / target_scale`, and the bound limits the accepted ratio. The final table compares each decoded result with the corresponding cleartext expression.

::: details Source
<<< @/../examples/03_eager_level_and_scale.py
:::

## Next step

Continue with [Late relinearization and NTT reuse](late-relinearization-and-ntt-reuse.md). The chain is defined in [Configuration and modulus chain](../concepts/ckks/context-and-modulus-chain.md), and the basis and scale effects of every operation in [Evaluator operation transitions](../concepts/ckks/evaluator-operation-transitions.md). [Choose a preset and modulus chain](../how-to/choose-preset-and-level.md) applies them to parameter selection.

# Levels, scales, and bootstrapping

## Budget a path through the circuit

A level is the number of remaining rescale transitions along the modulus chain. `engine.parameters.chain[0]` is the bottom basis and `chain[-1]` the top; `engine.levels_remaining(x)` reports the level of `x`. For a polynomial plan, `consumed_levels(p)` describes the decrease. A linear diagonal stage normally consumes one level. Additions and rotations preserve the level when their operands already have compatible states.

Write an input→output level for each operation, including masks, alignment, residual branches, and reductions with plaintext factors. A residual kept at a higher level can be modulus-switched to the branch it joins. Ciphertext operators manage common alignment automatically, but that alignment may consume capacity when scales differ; inspect the resulting state instead of counting only the products in the source expression.

For example, ResNet repeats convolution `1→0`, bootstrap `0→13`, and ReLU `13→1`. Its sign stages consume `13→8→2`, and the final product consumes `2→1`. ST-GCN's extra sign stage needs a refresh to level 19, then follows `19→14→8→2→1`. The downstream linear operation consumes the last available level.

## Choose a preset or construct a chain

Preset strings use `slots{n}-scale{bits}-levels{L}`. `fh.Preset.slots8192_scale40_levels7` is `slots8192-scale40-levels7`. A `-boot{k}` suffix describes a preset reserving the top 16 transitions for the default `3/38` bootstrap profile, with `k` application levels after refresh: `slots32768-scale40-levels29-boot13` is a common gallery configuration.

Choose slot capacity from the packing and levels from the longest unrefreshed path. Inspect `parameters.chain`, its `scales`, and the active bases. A custom `CkksParameters` can retain a bootstrap segment while changing the application scales or number of levels. ResNet uses application scales near `2^35`; ST-GCN uses roughly `2^30` and 19 application levels. A custom chain also changes modulus size, key layouts, noise, and the security-budget calculation; derive these together from the application's selected assumptions.

## Track actual scale

A value's `scale` is its actual encoding scale. For multiplication, the product scale is `s_a*s_b`; a rescale divides it by `rho = product(dropped_primes)/product(restored_primes)`. One transition can drop several primes and restore others. Prime-row count therefore determines payload size while level determines remaining rescale capacity.

When a plaintext product should leave scale `s_out`, encode its plaintext at `s_plain = s_out*rho/s_in`. Prepared linear and polynomial algorithms perform this planning. Direct Engine methods expose it when a custom circuit needs a different schedule. `reinterpret_at_scale` changes the interpretation of the encoded value and must agree with the mathematical normalization; using it merely to silence a mismatch changes the result.

Scale is a precision and modulus-budget choice. A smaller application scale can reduce prime requirements but increases rounding error; a larger one can improve arithmetic accuracy while reducing the available chain under a fixed ring/security choice. Track normalized message magnitude as well, especially through variance, reciprocal, and high-degree polynomial calculations.

## Place refreshes where they recover useful work

Bootstrapping refreshes a ciphertext onto a higher-level basis through an approximate circuit. `bootstrap.plan` identifies `source_basis`, `output_basis`, `refresh_window`, and key requirements. `bootstrap.prepare` prepares reusable materials; `bootstrap.bootstrap(..., prepared=...)` evaluates them. The supported input message range and scale follow the selected plan.

Count the ciphertexts at each possible refresh point. A Transformer residual stream may be narrower than the expanded FFN; a mean square or softmax denominator may occupy just one ciphertext. Refreshing a scalar factor can save many wide-vector refreshes, provided enough levels remain to apply it. Pairing two real scalar paths in one complex ciphertext can reduce refresh count further, with conjugation and splitting included in the schedule.

A periodic message can use `bootstrap.plan(..., slots=period)` for sparse-slot refresh. The ResNet stages have periods 16384, 8192, and 4096 within 32768 physical slots. Choose the bootstrap from the actual message layout, and compare its cost with a full-slot refresh after any required repacking.

For each candidate schedule, record input/output level and scale, recovered usable levels, bootstrap count, and how many ciphertexts are live. That connects the numerical plan to latency and memory. API calls appear in [programming](../references/programming.md).

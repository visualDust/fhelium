# Ciphertext operators

Ciphertext operators are the slot-vector arithmetic of a `Ciphertext`: `+`, `-`, `*`, unary `-`, `Ciphertext.roll`, `Ciphertext.sum`, and `torch.roll`/`torch.sum` applied to a ciphertext. They follow PyTorch semantics on the message: slot $j$ of `a * b` holds $a_j b_j$, `a.roll(k)` holds $a_{(j-k) \bmod S}$ for $S$ slots, and `a.sum()` holds $\sum_i a_i$ in every slot. One function can therefore evaluate on Tensors and on Ciphertexts. The CKKS steps that the operators run, relinearization, rescaling and basis or scale alignment, are decided by FHElium; this page defines that decision. Engine methods such as `engine.multiply` and `engine.rescale` run exactly the step they name, and this page calls such values *written*.

## Engine binding

Every Ciphertext that an Engine produces holds a reference to that Engine, and every operator result holds the Engine of its operands. An operator runs on that Engine and selects its keys from `engine.keys`, as defined in [Key lifecycle](key-lifecycle.md). Combining values of two different Engines raises `ValueError`. `engine.attach(value)` validates a value against the Engine's configuration and binds it; deserialized and transferred values need it before their operators run. The binding keeps the Engine, its keys and its tables allocated while the value is alive, and it is excluded from serialization, compile call signatures and compile cache keys.

## Pending state

An operator result may be *pending*: it stores an unrescaled product, possibly with three components in the NTT domain, and the steps still to apply. A pending value reports the state it has after those steps:

$$
\text{basis} = B_{d-1},\qquad \Delta = \frac{\Delta_\text{raw}}{\rho_d},\qquad \text{rows} = I_{d-1},
$$

where $B_d$ is the stored chain basis, $\Delta_\text{raw}$ the stored scale and $\rho_d$ the rescale ratio of $B_d \to B_{d-1}$ from [Configuration and modulus chain](context-and-modulus-chain.md). Reading any other field, passing the value to an Engine method, decrypting or serializing it *materializes* it in place: a three-component value is relinearized with the fused rescale, and a two-component value is rescaled with nearest rounding. A materialized value is an ordinary two-component coefficient-domain ciphertext. Operations that cannot reach $B_{d-1}$ because $B_d$ is the level-0 chain basis raise `ChainEndError`.

## Operation rules

With $B_d$ the operand's chain basis, $\Delta_d$ its default scale, $t$ a Tensor of slots, $x$ a float and $k$ an int:

| Expression | Steps | Result |
| --- | --- | --- |
| `a * b` | materialize both, ModSwitch the operand at the higher level to the other's basis, NTT, multiply | pending, three components, scale $s_a s_b$ |
| `a * t` | materialize, encode $t$ at $(d, \Delta_d)$, NTT, multiply | pending |
| `a * x` | materialize, multiply by $\operatorname{RandRound}(x\Delta_d)$ | pending |
| `a * k`, `-a` | multiply each residue by $k$ or $-1$ in the stored state | state of `a` |
| `a + b`, `a - b` | add directly when both have the same component count, pending state, basis, scale and domain; otherwise materialize and align both | pending when both were pending |
| `a + t`, `a + x` | materialize, add $t$ encoded or $x$ rounded at the actual scale of `a` | materialized |
| `a - t`, `t - a` | $-(-a + t)$ and $-a + t$ | materialized |
| `a.roll(k)` | relinearize a three-component value, rotate by $k$; `roll(0)` returns `a` | keeps a pending rescale |
| `a.sum()` | as `roll`, then $\log_2 S$ steps $a \leftarrow a + \operatorname{roll}(a, 2^i)$ | keeps a pending rescale |

Encoding, float scalars and scalar additions draw stochastic-rounding samples from the Engine's random stream; the other steps are deterministic.

## Alignment

A product of two ciphertexts needs equal bases only: the operand at the higher level is ModSwitched to the basis of the other, and the product records scale $s_a s_b$. Addition and subtraction need equal bases and equal scales, so their two materialized operands on chain bases $B_{d_a}$ and $B_{d_b}$ with $d_a \ge d_b$ and actual scales $s_a$ and $s_b$ are aligned to one basis $B_T$ and scale $S$. When $d_a > d_b$, $T = d_b$ and $S = s_b$. When the ModSwitch of the higher-level operand to $T$ reaches $S$, that ModSwitch is the alignment. Otherwise the higher-level operand is ModSwitched to $T+1$ and

$$
k = \operatorname{round}\!\left(\frac{S\,\rho_{T+1}}{s_a}\right),\qquad a' = \operatorname{Rescale}(k \cdot a),\qquad \Delta(a') = S,
$$

so the aligned operand records $S$ with a relative scale error at most $1/(2k)$. On equal bases with different scales, $T = d-1$: the second operand is ModSwitched to $T$ and the first is aligned as above. Alignment raises `ScaleMismatchError` when $T$ is below zero or $k < 1$. Written values are not aligned: Engine methods such as `engine.add` raise `ScaleMismatchError` for operands of different scales.

## Compiled operators

Inside a compiled function, operators record `fhelium_logical` operations on ciphertext types of the materialized state. The placement pass of the default pipeline assigns pending states and inserts relinearization, rescaling and alignment by the rules above, so a compiled function produces the ciphertexts of its Eager execution for operations that draw no stochastic-rounding samples, except where the rotation merge below applies. A public Tensor that a compiled function encodes is prepared once, and its samples are drawn at preparation rather than in call order. Keys appear as the materials `relinearization_key`, `conjugation_key` and `rotation_key_<step>`, bound to the keys a level-0 operation of the Engine selects. The default pipeline keeps written Engine operations as written; `default_pipeline(placement="all")` also lets placement move written relinearizations, rescales and rotations, which can change ciphertext residues. The default pipeline rewrites $\operatorname{roll}(a,k) \pm \operatorname{roll}(b,k)$ as $\operatorname{roll}(a \pm b,k)$ by rotation linearity; the merged result uses one key switch fewer than Eager execution and differs from its ciphertext, usually with lower noise.

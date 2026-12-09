# Evaluator operation transitions

FHElium evaluator operations transform values through separately invoked arithmetic, component-count, key-dependency, and modulus-chain steps. This page defines the state effects and operand requirements of addition, scalar arithmetic, multiplication, relinearization, rescale, modulus switching, scale reinterpretation, key switching, and rotation. The state axes themselves and the primitive domain and residue conversions are defined in [Value-state transitions](value-state-transitions.md); the modulus chain and rescale ratio are defined in [Configuration and modulus chain](context-and-modulus-chain.md).

Throughout, a value $v$ on Q basis $B$ has actual scale $\Delta(v)$ and rows `prime_ids` $=B$ (followed by the auxiliary rows for a QP value). For a target basis $B'$, $D=B\setminus B'$ are the primes leaving the basis, $R=B'\setminus B$ the primes entering it, and

$$
\rho=\frac{\prod_{i\in D}q_i}{\prod_{i\in R}q_i}
$$

is the rescale ratio. When $B=B_\ell$ is a chain basis, the default target is the next chain basis $B_{\ell+1}$ with ratio $\rho_\ell$ and default scale $\Delta_{\ell+1}$.

```mermaid
flowchart TB
    S["state (basis=B, scale=s)"]
    M["multiply<br/>(B, s*t)"]
    R["rescale(B')<br/>(B', s/rho)"]
    MS["mod_switch(B')<br/>(B', s or Delta')"]
    RI["reinterpret_at_scale(u)<br/>(B, u)<br/>same residues"]

    S -->|"multiply by scale t"| M
    S -->|"multiply by R, divide by D, round"| R
    S -->|"select rows or rescale to B'"| MS
    S -->|"replace scale metadata"| RI
```

## Addition requires matching state

```mermaid
flowchart LR
    A[Ciphertext A<br/>basis B, scale s]
    B[Ciphertext B<br/>matching state]
    ADD[add]
    C[Ciphertext<br/>basis B, scale s]
    A --> ADD
    B --> ADD
    ADD --> C
```

Ciphertext addition and subtraction preserve basis and scale. Their operands satisfy

$$
B_a=B_b,
\qquad
\Delta(a)=\Delta(b)
$$

with binary64 equality, together with broadcasting batch shapes and equal component count, polynomial domain, modulus basis, residue representation, and prime IDs. A scale difference of one unit in the last place violates this requirement. The caller supplies compatible operands to `add`, `subtract`, and `sum_ciphertexts`; Tensor dispatch does not align scales, bases, or keys. Binary64 expression order is observable, so branches that will be added use a common scale calculation history.

`add_plaintext` adds a prepared plaintext to ciphertext component zero and preserves the later components. The operands match in actual scale, prime rows, modulus basis, and polynomial domain. The plaintext uses Montgomery residues; the ciphertext uses standard residues in coefficient domain or Montgomery residues in NTT domain. The plaintext and ciphertext batch shapes broadcast as described in [Value model and identity](value-model-and-identity.md).

`add(a, b)` returns a new value; `add_(a, b)` updates the left operand's storage.

A program aligns the two axes separately:

1. choose encoding scales and multiplication histories that produce equal actual scales;
2. use `mod_switch` when only the Q basis must change;
3. apply `reinterpret_at_scale` with a bound when the resulting message-ratio change is part of the numerical policy.

## Scalar arithmetic

`add_scalar(ciphertext, u, scalar_scale=δ)` samples $k=\operatorname{RandRound}(u\delta)$ and adds $k\bmod q_i$ to the constant coefficient of component zero in every active row. Its input is coefficient-domain with standard residues. The ciphertext actual scale $\Delta_c$ is preserved, so the represented change is approximately $u\delta/\Delta_c$; the default $\delta=\Delta_c$ gives slot-wise addition of $u$.

`multiply_constant(ciphertext, u, output_scale=Δ', rescale=...)` multiplies the represented message by a constant:

- with the default `rescale=True`, it multiplies by the compact plaintext of the constant slot vector $u$ at plaintext scale $\Delta_p=\Delta'\rho_\ell/\Delta_c$ and rescales once, so the result lies on $B_{\ell+1}$ with actual scale $\Delta'$, which defaults to $\Delta_{\ell+1}$; complex $u$ is supported;
- with `rescale=False`, it multiplies every component modulo each active prime by $k=\operatorname{RandRound}(u\delta)$ with $\delta=\Delta'/\Delta_c$, where $\Delta'$ defaults to $\Delta_c^2$; the basis is preserved and the actual scale becomes $\Delta_c\delta$; $u$ is real.

`multiply_integer_scalar(ciphertext, k)` performs modular integer multiplication without an encoding scale and preserves both $\Delta_c$ and the basis.

## Multiplication preserves the basis and multiplies scale

For compatible operands,

$$
\Delta(ab)=\Delta(a)\Delta(b),
\qquad
\ell(ab)=\ell(a)=\ell(b).
$$

`multiply` and `multiply_plaintext` both consume and produce NTT/Montgomery ciphertext state over the Q basis; neither inserts a round trip through `(coefficient, standard)`. Rescale is a separate operation.

### Plaintext multiplication

```mermaid
flowchart LR
    CT[Coefficient ciphertext<br/>basis B_l, scale s_ct]
    NTT[coefficient_domain_to_ntt_domain]
    PT[Prepared plaintext<br/>NTT/Montgomery, scale s_pt]
    PM[multiply_plaintext]
    OUT[NTT ciphertext<br/>basis B_l, scale s_ct * s_pt]
    RS[rescale]
    NEXT[NTT ciphertext<br/>basis B_l+1, scale s_ct * s_pt / rho_l]
    CT --> NTT --> PM
    PT --> PM
    PM --> OUT --> RS --> NEXT
```

`multiply_plaintext` accepts a plaintext prepared with `engine.prepare_plaintext_for_multiplication(engine.encode(...))` and a two- or three-component NTT/Montgomery ciphertext. The result keeps the input basis and component count and records the product of the operand scales. Compatible terms can be accumulated and rescaled once without an intermediate inverse transform:

```python
source_ntt = engine.coefficient_domain_to_ntt_domain(source)
term_ntt = engine.multiply_plaintext(source_ntt, prepared_weight)
sum_ntt = engine.add(sum_ntt, term_ntt)
result = engine.rescale(sum_ntt)
```

`sum_plaintext_products(ciphertexts, plaintexts)` computes $\sum_t c_tp_t$ as one operation under the same requirements: every ciphertext shares its NTT/Montgomery state, rows, shape, and actual scale; every plaintext shares a common actual scale; the result has scale $\Delta_c\Delta_p$. For repeated model weights, encode and prepare plaintexts once on the bases used by the evaluator.

### Ciphertext multiplication

For two two-component ciphertexts,

$$
(c_0+c_1s)(d_0+d_1s)
  =c_0d_0+(c_0d_1+c_1d_0)s+c_1d_1s^2.
$$

The $s^2$ term gives the three-component output.

```mermaid
flowchart LR
    A[ct A<br/>CT2 coefficient, scale Delta]
    B[ct B<br/>CT2 coefficient, scale Delta]
    NA[coefficient_domain_to_ntt_domain]
    NB[coefficient_domain_to_ntt_domain]
    MUL[multiply]
    T[CT3<br/>NTT/Montgomery, scale Delta squared]
    RELIN[relinearize]
    R[rescale]
    O[CT2 coefficient<br/>scale Delta squared / rho_l]
    A --> NA --> MUL
    B --> NB --> MUL
    MUL --> T --> RELIN --> R --> O
```

`multiply` requires two components on each input, matching state, NTT domain, Montgomery residues, and the Q basis. It returns a three-component NTT ciphertext at the product scale whose batch shape is the broadcast of the two input batch shapes. Ciphertext-plaintext and ciphertext-ciphertext multiplication share the multiplication domain and differ in component convolution and subsequent key requirements.

## Relinearization is a specialized key switch

Relinearization transforms the $s^2$ dependency into two components under the original secret key. It key-switches the third component with a relinearization key, adds the two correction components to the first two components, and returns a two-component ciphertext in coefficient/standard state by default, or NTT/Montgomery state with `output_domain="ntt"`. Basis and scale are preserved; `rescale=True` additionally rescales to the next chain basis in the same quotient.

Because relinearization is a separate step, compatible triplet products may be added first and relinearized once:

```mermaid
flowchart TB
    P1[multiply -> triplet]
    P2[multiply -> triplet]
    P3[multiply -> triplet]
    SUM[sum compatible triplets]
    R[one relinearization]
    P1 --> SUM
    P2 --> SUM
    P3 --> SUM
    SUM --> R
```

This **late relinearization** trades larger three-component live storage for fewer key switches. It applies while all accumulated triplets have compatible state and no intervening operation requires two components.

## Rescale changes basis, scale, and payload

`rescale(value, basis=None)` moves a Q or QP ciphertext from basis $B$ to the target $B'$, by default the next chain basis. It accepts a ciphertext with two or three components in either arithmetic state and preserves that state. For every coefficient it computes

$$
c'=\left\lfloor\frac{c\prod R+H}{\prod D}\right\rfloor
\pmod{B'},
\qquad
H=\begin{cases}\lfloor\prod D/2\rfloor,&\texttt{rounding="nearest"},\\0,&\texttt{rounding="floor"},\end{cases}
$$

and records

$$
B'\text{ as the basis},
\qquad
\Delta'=\frac{\Delta}{\rho}.
$$

The dropped set is divided in one rounding step, regardless of how many primes it contains. The retained rows receive an arithmetic correction derived from the dropped residues, and the rows of $R$ are obtained by basis conversion of the same correction. For QP input, the Q rows change in the same way and every auxiliary row is retained. The NTT path processes the dropped rows for quotient rounding and transforms the correction without inverting the surviving rows.

With default scales, the rescaled product of two values on $B_\ell$ has scale $\Delta_\ell^2/\rho_\ell=\Delta_{\ell+1}$ for the built-in presets. Any positive finite pre-rescale scale follows the same quotient law. The Engine reports the ratio as a `fractions.Fraction` and the binary64 quotient recorded by `rescale`:

```python
ratio = engine.rescale_divisor(ciphertext)
predicted_scale = engine.rescale_output_scale(pre_rescale_scale, ciphertext)
```

`predicted_scale` equals `pre_rescale_scale / float(ratio)` after the finite-positive check.

## Modulus switching changes the basis

`mod_switch(value, basis)` moves a ciphertext from basis $B$ to the target basis $B'$. When $B'\subseteq B$, it selects the rows of $B'$, and the auxiliary rows of a QP value:

$$
c'=c\pmod{B'},
\qquad
\Delta'=\Delta.
$$

The coefficient representatives are preserved; the message is preserved while its centered value remains within the smaller modulus.

When $B'\not\subseteq B$, the target basis contains primes the source does not represent; the target is then a chain basis with default scale $\Delta_{B'}$, and the source must drop at least one prime. With $\rho=\prod(B\setminus B')/\prod(B'\setminus B)$, the operation multiplies by the integer $k=\operatorname{round}(\Delta_{B'}\rho/\Delta)$ and performs one rescale from $B$ to $B'$:

$$
c'=\left\lfloor\frac{k\,c\prod(B'\setminus B)+H}{\prod(B\setminus B')}\right\rfloor
\pmod{B'},
\qquad
\Delta'=\Delta_{B'}.
$$

The recorded scale $\Delta_{B'}$ differs from the arithmetic scale $k\Delta/\rho$ by a relative amount of at most $1/(2k)$.

## Scale reinterpretation changes metadata

`reinterpret_at_scale(ciphertext, target_scale, max_relative_change=...)` leaves every residue, the basis, and the arithmetic state unchanged and records the target scale:

$$
c'=c,
\qquad
\Delta'=\Delta_{\mathrm{target}}.
$$

Decoding divides by the recorded scale, so the interpreted message becomes

$$
m'=m\frac{\Delta_{\mathrm{old}}}{\Delta_{\mathrm{target}}}.
$$

`max_relative_change` bounds the symmetric ratio between the current and target scales.

## Rotation is automorphism plus key switching

```mermaid
sequenceDiagram
    participant App
    participant Engine
    participant Auto as Galois automorphism
    participant Key as RotationKey(step)
    participant KS as Hybrid key switch

    App->>Engine: rotate_by_step(ciphertext, step)
    Engine->>Engine: normalize signed step
    Engine->>Key: select direct or decomposed key path
    Engine->>Auto: transform components
    Engine->>KS: switch transformed dependency
    KS-->>Engine: correction components
    Engine-->>App: rotated two-component ciphertext
```

`rotate_with_key` consumes a CT2 Q ciphertext in either arithmetic state. `rotate_many_with_keys` applies several rotation keys to one input; with hoisting, the outputs share key-switch preparation and each output equals the corresponding independent rotation. `sum_rotations` adds rotated values with one rounded quotient of their key products. The default output state of these operations, and of `switch_key` and `conjugate`, is `(coefficient, standard)`; `output_domain="ntt"` returns the equivalent `(ntt, montgomery)` result. `rotate_by_step` and `rotate_many_by_steps` return `(coefficient, standard)`. Every rotation preserves the Q basis, component count, and actual scale; each output still needs its own automorphism, key products, and ModDown. `real` returns $\Re z=(z+\bar z)/2$ from one conjugation and one addition, and `real_imag` returns $(\Re z,\Im z)$ from one shared conjugation with $\Im z=X^{3N/2}(z-\bar z)/2$; the factor $1/2$ is the recorded actual scale $2\Delta$, so both preserve the Q basis. Here $X^{N/2}$ multiplies every slot by $i$.

## State requirements by operation

| Operation | Basis | Scale | Arithmetic state |
| --- | --- | --- | --- |
| `plaintext`, `encode`, `encrypt_message` | Set the requested basis, default `chain[-1]` | Set the requested scale; an omitted argument selects `parameters.chain.scale(basis)` | Produce the documented initial representation |
| `encrypt`, `decrypt` | Preserve | Preserve | Coefficient/standard ciphertext |
| `add`, `subtract`, `sum_ciphertexts` | Require equality; preserve | Require binary64 equality; preserve | Require matching state; preserve |
| `add_plaintext` | Require equality; preserve | Require binary64 equality; preserve | Matching polynomial domain |
| `negate` | Preserve | Preserve | Preserve |
| `add_scalar` | Preserve | Preserve | Coefficient/standard |
| `multiply_constant` | Next chain basis; preserve with `rescale=False` | Set `output_scale`, default $\Delta_{\ell+1}$; with `rescale=False`, multiply by $\delta$ | Preserve |
| `multiply_integer_scalar` | Preserve | Preserve | Preserve |
| `multiply`, `multiply_plaintext`, `sum_plaintext_products` | Require equality; preserve | Record the product of operand scales | NTT/Montgomery in and out |
| `relinearize` | Preserve; next chain basis with `rescale=True` | Preserve; divide by the ratio with `rescale=True` | CT3 NTT/Montgomery in; `output_domain` selects the output |
| `rescale` | Set the target, default the next chain basis | Divide by $\rho$ | Preserve |
| `mod_switch` | Set the target basis | Preserve when $B'\subseteq B$; otherwise set $\Delta_{B'}$ | Preserve |
| `reinterpret_at_scale` | Preserve | Replace with the requested scale | Preserve |
| `rotate_with_key`, `rotate_many_with_keys`, `switch_key`, `conjugate` | Preserve | Preserve | Either state in; `output_domain` selects the output |
| `rotate_by_step`, `rotate_many_by_steps` | Preserve | Preserve | Coefficient/standard out |

## Transition placement in Compile

A captured function contains the relinearizations, rescales, and modulus switches its source applies, at the positions the source applies them, so a compiled function performs the same transitions as Eager execution of the source. For slot arithmetic written in the `fhelium_logical` dialect, `fhelium-lower-logical-to-ckks` places relinearization and rescale immediately after each encrypted product, and `fhelium-assign-ckks-bases` assigns every value its chain basis and inserts a modulus switch on the operand nearer the chain start of an addition or subtraction whose operand bases differ. The scale assignment pass propagates per-value actual scales and inserts no arithmetic or reinterpretation operations.

## Functional and in-place forms

| Form | Meaning |
| --- | --- |
| `engine.add(a, b)` | Returns a new value; inputs are unchanged |
| `engine.add_(a, b)` | Mutates the first argument |
| `value.to(device)` | Returns the same value state on another device |
| `value.replace_(other)` | Rebinds an object's storage and state |

Mutation changes the data visible through storage aliases. Its valid lifetime begins after preceding readers complete and ends before consumers that require the updated value. Functional operations retain the input contents and allocate their result according to the operation's storage behavior.

## Related concepts

- [Value-state transitions](value-state-transitions.md)
- [Configuration and modulus chain](context-and-modulus-chain.md)
- [Key lifecycle](key-lifecycle.md)
- [Composable CKKS bootstrapping](composable-bootstrapping.md)

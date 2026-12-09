# Configuration and modulus chain

`CkksParameters` fixes the mathematical CKKS parameter set of an execution context. It has three parts: a `Ring` (ring dimension, error distribution and security selection), a prime pool (`primes`, the NTT primes that any value or key may use), and a `ModulusChain` (an ordered sequence of bases over the pool with a default scale per basis). This page defines these parts, the RNS representation of coefficients, the relation between bases, rescale ratios and scale, and the residue format the Engine derives from the primes.

## Ownership

| Object | Responsibility |
| --- | --- |
| `Preset` | Select a named parameter baseline and resolve it to a ring, prime pool and chain |
| `CkksParameters` | Store the placement-independent CKKS and security parameters |
| `fhelium.eager.Engine` | Select an RNS execution format and lazily create device-local arithmetic, random, and key resources |

A benchmark profile and a Bootstrap circuit are separate objects. Neither redefines CKKS parameters.

## Ring and slots

`Ring(logN=k, sigma=3.19, security_bits=128, enforce_security_budget=True)` defines

$$
N=2^k, \qquad S=N/2.
$$

$N$ is the degree of the polynomial ring $\mathbb Z[X]/(X^N+1)$, and $S$ is the number of complex CKKS slots (`ring.N`, `ring.num_slots`). Encryption and key generation sample errors from a discrete Gaussian of standard deviation `sigma` and secrets from the uniform ternary distribution. Increasing $N$ increases slot capacity and the available security and noise budget, and also increases every polynomial, key, transform, and residue tensor.

## Prime pool and prime ids

The prime pool $q_0,\ldots,q_{M-1}$ is stored in `parameters.primes`; every prime satisfies $q_i\equiv1\pmod{2N}$. A **prime id** is the index $i$ of a prime in the pool. A **basis** is an increasing tuple of prime ids; row $j$ of a value on basis $B$ is reduced modulo `primes[B[j]]`, and

$$
Q_B=\prod_{i\in B}q_i .
$$

`parameters.moduli_of(B)` returns the primes of a basis. Every value records its basis in `prime_ids`, so the meaning of each Tensor row follows from the value and the pool; no other index identifies the rows.

## Modulus chain

`parameters.chain` is a `ModulusChain` indexed by the number of remaining rescale steps, called the **level**. A chain with $L+1$ bases stores $B_0,\ldots,B_L$: `chain[0]` is the terminal basis, and `chain[L]` (or `chain[-1]`) is the full-chain basis. A rescale from level $\ell>0$ moves from $B_\ell$ to $B_{\ell-1}$. `chain.scales[ell]` and `chain.scale(B)` give the default scale of a basis. The level counts chain transitions, independently of the number of prime rows in a basis. The chain is the default rescale route of Eager values and captured programs. `chain.prime_ids` is the union of its bases; the pool primes outside that union are the **spare primes** (`parameters.spare_prime_ids`), which supply auxiliary primes for key switching.

A transition from basis $B$ to basis $B'$ drops the primes

$$
D=B\setminus B'
$$

and restores the primes

$$
R=B'\setminus B .
$$

`parameters.basis_transition(B, B')` returns $(D, R)$. Every consecutive pair of chain bases drops at least one prime, and a prime may leave a basis and return in a later one. The **rescale ratio** of a transition is

$$
\rho=\frac{\prod_{i\in D}q_i}{\prod_{i\in R}q_i},
$$

which `parameters.transition_ratio(B, B')` returns as a `fractions.Fraction`; `parameters.rescale_divisor(B)` returns the ratio to the next chain basis. A chain whose bases are suffixes of `chain.prime_ids` is a **suffix chain** (`chain.is_suffix_chain`): its rescales restore no prime, so each ratio is the product of the dropped group. `CkksParameters.suffix_chain(ring=..., groups=..., auxiliary=..., scale=...)` builds one from ordered prime groups, and `assemble_chain(ring=..., rescales=..., terminal=..., auxiliary=(count, bits), scale=...)` builds one from the bit widths of its rescales, drawing primes with `ntt_primes`.

`chain.level(B)` returns the level of a chain basis. `chain.next(B)` returns the basis at the next lower level and raises `ChainEndError` at level 0 or for a basis outside the chain. `engine.levels_remaining(value)` returns the same level for the Q basis of a value.

```mermaid
stateDiagram-v2
    [*] --> BL: chain[-1]
    BL --> BLM1: rescale
    BLM1 --> B1: further rescales
    B1 --> B0: rescale
```

A value may also hold a basis outside the chain, for example a subset of a chain basis produced by `mod_switch`. Operations defined by a source and target basis, such as `rescale(x, basis)` and `mod_switch(x, basis)`, apply to such values; defaults that name the next basis use the chain.

## Auxiliary primes and key layouts

Hybrid key switching temporarily extends a value on basis $B$ to $B\cup P$ and removes $P$ by ModDown. `parameters.key_layout(B)` returns the default `KeyLayout` for consumers with source basis $B$: `source_ids` lists $B$, `auxiliary_ids` the primes of $P$, and `digit_prime_ids` consecutive runs of $B$ whose products are below $\prod P$. The auxiliary primes are the largest pool primes outside $B$ and the next chain basis, which may include chain primes inactive on $B$ as well as spare primes. A chain may list the auxiliary primes of each basis explicitly (`chain.auxiliary`).

For a dense RNS tensor, the limb axis is ordered as

```text
[Q basis rows in prime-id order, auxiliary rows]
```

when `modulus_basis="QP"`, and contains only the first region when `modulus_basis="Q"`. An Eager value's `prime_ids` lists every row, including the auxiliary rows of a QP value; the compiler IR type records only the Q basis, and a QP value's auxiliary rows are the spare primes.

## Rescale ratios of the built-in presets

A parameter planner chooses each ratio $\rho$ near the scale introduced by one multiplication. The built-in presets combine primes near $2^{30}$ and $2^{25}$ in their application chain, for example in `slots16384-scale40-levels16`:

```text
chain[15] -> chain[14]: D = [q_21, q_22, q_23] (near 2^30), R = [q_0, q_1] (near 2^25), log2 rho = 40.07
chain[14] -> chain[13]: D = [q_0 ... q_3] (near 2^25),     R = [q_21, q_22] (near 2^30), log2 rho = 39.87
```

Each such transition reduces the active modulus by approximately 40 bits without requiring one 40-bit prime per rescale. The execution cost on a basis follows its row count $|B|$, which these chains keep close to the minimum needed for the remaining modulus. A preset name records the slot count, the scale bits of level 0, and the number of rescales `len(chain) - 1`.

A preset with a `-boot{k}` suffix additionally contains the rescales consumed by its bootstrap profile, whose ratios follow that circuit's schedule and whose primes have about 25, 28, and 30 bits; `k` application rescales remain after a refresh. [Composable CKKS bootstrapping](composable-bootstrapping.md) describes that segment.

## Integers, RNS, and the Chinese remainder theorem

A **Residue Number System (RNS)** represents an integer modulo a product of pairwise-coprime moduli. On a basis with primes $q_0,\ldots,q_{L-1}$ and product $Q$, the map from an integer $a$ to its residue vector is

$$
a\longmapsto(a_0,\ldots,a_{L-1}),
\qquad a_i=a\bmod q_i.
$$

Each remainder fits its individual modulus even when $Q$ is much larger than a machine integer. The **Chinese remainder theorem (CRT)** establishes the ring isomorphism

$$
\mathbb Z/Q\mathbb Z
\;\cong\;
\prod_{i=0}^{L-1}\mathbb Z/q_i\mathbb Z.
$$

The residues therefore determine one integer class modulo $Q$. Integers differing by a multiple of $Q$ have the same representation, and selecting a representative interval makes reconstruction unique within that interval.

### Reconstruction and signed representatives

Let $Q_i=Q/q_i$ and $u_i=Q_i^{-1}\bmod q_i$. The standard representative is

$$
a_{\mathrm{std}}
=\left(\sum_{i=0}^{L-1}a_i Q_i u_i\right)\bmod Q,
\qquad 0\le a_{\mathrm{std}}<Q.
$$

Each term reproduces its own residue and vanishes modulo the other primes. For odd moduli, the centered representative is

$$
a_{\mathrm{ctr}}=
\begin{cases}
a_{\mathrm{std}},&a_{\mathrm{std}}\le (Q-1)/2,\\
a_{\mathrm{std}}-Q,&a_{\mathrm{std}}>(Q-1)/2.
\end{cases}
$$

A signed integer in the centered interval is recovered with its sign; a value outside that interval wraps to another representative of its class.

With moduli $(5,7,11)$, $Q=385$. The integer $123$ maps to $(3,4,2)$. The reconstruction weights $Q_i u_i$ are $(231,330,210)$, giving

$$
(3\cdot231+4\cdot330+2\cdot210)\bmod385=123.
$$

The integer $-123$ maps to $(2,3,9)$. Its standard reconstruction is $262$, and its centered reconstruction is $262-385=-123$.

A mixed-radix form expresses the same standard representative as

$$
a_{\mathrm{std}}=\sum_{i=0}^{L-1}d_i\prod_{k=0}^{i-1}q_k,
\qquad 0\le d_i<q_i,
$$

where an empty product equals one. The digits $d_i$ are computed successively from the residues using inverses of preceding prime products modulo $q_i$; they support centered comparison and numerical reconstruction through multiply-add steps.

### Polynomial coefficients

CKKS applies this representation to every coefficient of a polynomial in $\mathbb Z_Q[X]/(X^N+1)$. If $a(X)=\sum_{j=0}^{N-1}a_jX^j$, row $i$ stores

$$
a^{(i)}(X)=\sum_{j=0}^{N-1}(a_j\bmod q_i)X^j.
$$

An RNS Tensor therefore has a prime-row axis and a polynomial-coordinate axis; a row contains one residue of every coefficient. CRT preserves addition and multiplication, so polynomial arithmetic modulo $Q$ becomes independent polynomial arithmetic modulo each $q_i$ with the same reduction by $X^N+1$. An NTT transforms each row's coefficients to evaluations for multiplication; Montgomery representation changes how each row's residues are stored for modular arithmetic. Both retain the prime basis.

Decryption uses mixed-radix reconstruction over the Q basis rows to select the centered phase, then produces binary64 approximate coefficients for slot decoding. The CRT formulas define the represented integer class; binary64 conversion determines the precision of the decoded output.

### Removing and extending a basis

Dropping rows projects the residue class onto the product of the remaining primes and preserves the recorded scale. Rescaling from $B$ to $B'$ divides every coefficient by $\rho$ with one rounding step for the complete dropped set; its equation is given in [Evaluator operation transitions](evaluator-operation-transitions.md#rescale-changes-basis-scale-and-payload).

Extending a basis requires a representative convention. One residue vector identifies a class containing both $a$ and $a+Q$, which can have different residues modulo a new prime. The convention selects the integer representative whose residues are computed in the extended basis. Hybrid ModUp extends the selected decomposition digit, and centered ModRaise extends a centered source representative.

## Scale is independent of prime width

`chain.scales[i]` is the default scale $\Delta_i$ of basis $B_i$: values created on $B_i$ without a scale use it. Every plaintext and ciphertext carries its own positive finite actual scale, and a rescale divides it by the transition ratio $\rho$. Built-in presets set the level-0 default scale $\Delta_0=2^{b}$ for their scale bits $b$ and derive higher-level entries by

$$
\Delta_i=\sqrt{\Delta_{i-1}\,\rho_i},
$$

so the rescaled product of two default-scale values on $B_i$ has scale $\Delta_{i-1}$ (`balanced_scales` computes this sequence). Because $\rho_i$ is a ratio of prime products, a scale near $2^{40}$ does not require an approximately 40-bit prime per rescale.

In `slots16384-scale40-levels16`, $\log_2\Delta_{15}=40.002$, $\log_2\rho_{15}=40.069$, and $\log_2\Delta_{14}=39.936$. Multiplying two values on $B_{15}$ with scale $\Delta_{15}$ gives scale $\Delta_{15}^2$ on $B_{15}$; rescaling multiplies by $q_0q_1$, divides by $q_{21}q_{22}q_{23}$ with one rounding step, represents the result over $B_{14}$, and records $\Delta_{15}^2/\rho_{15}=\Delta_{14}$. The remaining rescales change from 15 to 14.

Prime widths, actual scale, and residue dtype are therefore separate quantities. The prime set controls the represented modulus, the actual scale controls the interpretation of the encoded magnitude, and the residue dtype controls the word size and modular arithmetic of each row. The full scale and basis transition laws of each operation are given in [Evaluator operation transitions](evaluator-operation-transitions.md).

## RNS execution format

Encoding and residue execution use two consecutive representations:

```text
slots
  -> integer coefficients stored as integer-valued float64
  -> residues modulo every prime of the basis
  -> Engine-selected integral RNS Tensor
```

`integer_coefficients_to_rns` reduces each integer coefficient modulo the basis primes and writes the result in `engine.dtype`. Ciphertexts and live keys retain that dtype. Binary64 represents every integer below $2^{53}$ and, above it, integers $\mu 2^e$ with a 53-bit $\mu$, so encoding at a large scale keeps the 53 leading bits of each scaled coefficient. An encoded coefficient $x$ on basis $B$ satisfies $|x| < Q_B/2$; in this range its residues determine $x$. The bound depends on the basis and not on the residue dtype, so a plaintext can be encoded at a scale such as $\Delta^2$ to match the scale of a product before rescale.

When an Engine is constructed, it examines every pool prime and selects the narrowest supported residue Tensor and Montgomery radix: `torch.int32` with a 32-bit radix when every prime is below $2^{30}$, otherwise `torch.int64` with a 62-bit radix. Every built-in preset uses primes below $2^{30}$ and therefore runs with `torch.int32` residues. `rns_dtype=` requests a dtype and is checked against the lazy-reduction range of that format: $2^{30}$ for `torch.int32` and $2^{60}$ for `torch.int64`. The Engine uses one format for its lifetime. Device-local `RnsContext` resources own the dense RNS parameters, Montgomery radix, lazy-reduction bounds, and residue arithmetic in that format; `NttContext` composes that context and owns the NTT policy, transform tables, and transforms. None of these enter `CkksParameters`.

The registered CKKS and RNS operations have one schema for every format; native dtype dispatch selects the scalar specialization of the same implementation. The operation graph, Ciphertext type, basis transition, and Backend registration are the same for `int32` and `int64` execution.

## Parameter identity and serialization

A resolved configuration contains:

```text
ring:   logN, sigma, security_bits, enforce_security_budget
primes: the prime pool in prime-id order
chain:  bases, scales, optional auxiliary primes per basis
```

`CkksParameters.dumps()` serializes these values with the FHElium package version. `CkksParameters.parse()` reconstructs a configuration from such a mapping or from a `Preset`, accepts `ring`, `primes` and `chain` overrides (a mapping as `ring` replaces only the named ring fields), and rejects unknown fields and serializations written by another FHElium version. `parameters.parameter_digest()` identifies the meaning of stored residues: the ring degree, the pool primes, their NTT roots and the residue format; the chain and default scales do not enter it. Runtime placement, process groups, caches, NTT implementation choice, and RNS dtype do not enter configuration identity.

## Cost and security consequences

Let $L=|B|$ be the number of rows of a basis. An unbatched two-component Q ciphertext on $B$ stores

$$
2\,L\,N\,W
$$

bytes of Tensor payload, where $W$ is the number of bytes per residue element. A homogeneous batch multiplies this by the product of its batch extents. Evaluation keys add digit, component, and QP axes and commonly dominate memory. More rows provide modulus capacity and increase transforms, key products, and storage.

The built-in security assessment applies to the product of the prime pool, which bounds the modulus of every value and key. A parameter plan must also validate numerical precision, message range, error growth, and native arithmetic bounds for its workload.

## Related concepts

- [Value-state transitions](value-state-transitions.md)
- [Value model and identity](value-model-and-identity.md)
- [Evaluator operation transitions](evaluator-operation-transitions.md)
- [Key lifecycle](key-lifecycle.md)

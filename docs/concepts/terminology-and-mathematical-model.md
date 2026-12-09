# Terminology and mathematical model

This page defines FHElium terminology for CKKS parameters, value state, tensor layouts, and execution.

## Ring, modulus, and scale notation

FHElium implements the Cheon–Kim–Kim–Song (CKKS) approximate homomorphic encryption scheme over $R=\mathbb Z[X]/(X^N+1)$.

| Symbol or term | Meaning | FHElium representation |
| --- | --- | --- |
| $N=2^{\mathtt{logN}}$ | Polynomial-ring dimension | `parameters.ring.N` |
| $S=N/2$ | Complex slot capacity | `engine.num_slots` |
| $q_0,\ldots,q_{n-1}$ | Prime pool; prime id $i$ names $q_i$ | `parameters.primes` |
| $B$ | Q basis of a value: an increasing tuple of prime ids | `value.prime_ids` of a Q value |
| $Q_B=\prod_{i\in B}q_i$ | Ciphertext modulus of a value on $B$ | Product of `parameters.moduli_of(B)` |
| $B_0,\ldots,B_D$ | Modulus chain: the default rescale route | `parameters.chain[i]`, `parameters.chain.bases` |
| $D_i$, $R_i$ | Primes dropped and introduced by the rescale $B_i\to B_{i-1}$ | $B_i\setminus B_{i-1}$, $B_{i-1}\setminus B_i$ |
| $\rho_i$ | Rescale ratio $\prod D_i/\prod R_i$ | `parameters.transition_ratio(chain[i], chain[i - 1])` |
| $P=\prod_{j\in A}q_j$ | Auxiliary modulus of hybrid key switching over the auxiliary prime ids $A$ | `parameters.key_layout(B).auxiliary_ids` |
| $Q_B$ or $Q_BP$ | Modulus of a Q or QP value | `modulus_basis` and `prime_ids` |
| $i$ | Chain rescales remaining from $B_i$ | `engine.levels_remaining(value)` |
| $\Delta_i$ | Default creation and planning scale of $B_i$ | `parameters.chain.scales[i]`, `parameters.chain.scale(B_i)` |
| $\Delta(v)$ | Actual scale carried by value $v$ | `value.scale` |
| $s(X)$ | Secret-key polynomial | `SecretKey` |
| $c(X)=(c_0,\ldots,c_{k-1})$ | Ciphertext component polynomials | Leading component axis |
| $\sigma_g$ | Galois automorphism $X\mapsto X^g$ | `galois_element` |
| $\operatorname{Rot}_r$ | Signed slot rotation | `rotation_step` |
| $\operatorname{SRound}$ | Stochastic integer quantization | Encoding quantizer |

The **prime pool** is the ordered tuple of NTT primes of a configuration; a **prime id** is a position in it. A **Q prime** of a value is a prime of its Q basis, a factor of its ciphertext modulus. The **modulus chain** is an ordered sequence of Q bases $B_0,\ldots,B_D$ indexed by remaining level, with a default scale per basis. A rescale replaces $B_i$ by $B_{i-1}$ and divides by the rescale ratio $\rho_i$; a transition drops at least one prime and may restore primes that an earlier transition dropped. $B_0$ is the terminal chain basis; it remains available for ordinary arithmetic. In a **suffix chain**, every $B_{i-1}$ is a suffix of $B_i$, and the dropped primes $D_i$ form the **Q group** of transition $i$. An **auxiliary prime** is a prime of the auxiliary basis $P$ of a key layout; the **spare primes** are the pool primes outside every chain basis and form the default auxiliary basis.

A **slot** is one packed complex message position. Applications decide how vectors, matrices, padding, and masks map to the $S$ slots.

### Construction and compatibility objects

| Term | Definition |
| --- | --- |
| `Preset` | A reviewed named recipe that resolves to a `CkksParameters` containing prime values. Its name records slot capacity, default-scale target, number of chain rescales, and the default Engine residue dtype selected by its primes. |
| `CkksParameters` | The immutable CKKS parameter set: a `Ring` (dimension, Gaussian error standard deviation, security category and budget-enforcement policy), the prime pool, and a `ModulusChain` of Q bases with default scales. |
| `RnsExecutionFormat` | The device-local residue dtype and Montgomery radix selected from the configured prime values, optionally constrained by an expert Engine override. |
| `fhelium.eager.Engine` | The process-local eager evaluator. It selects an RNS execution format, lazily creates device resources, selects evaluation keys from its key set `engine.keys`, and invokes registered implementations. |

Runtime values and keys do not store a parameter-set identifier. The caller retains provenance and supplies mathematically compatible configurations, values, and keys.

See [Configuration and modulus chain](ckks/context-and-modulus-chain.md).

## CKKS value-state coordinates

A **CKKS value state** is the combination of concrete value type, tensor topology, actual scale, ordered `prime_ids`, plaintext representation, polynomial domain, modulus basis, residue representation, and component or key specialization. Device placement is a separate storage property.

| Coordinate | Values | Meaning |
| --- | --- | --- |
| Plaintext representation | `slots`, `integer_coefficients`, `approximate_coefficients`, `rns` | Meaning of the plaintext payload |
| Polynomial domain | `coefficient`, `ntt` | Polynomial coefficients or NTT evaluations |
| Residue representation | `standard`, `montgomery` | Ordinary or Montgomery residues |
| Modulus basis | `Q`, `QP` | Rows of $Q_B$, or rows of $Q_B$ followed by the auxiliary rows of $P$ |
| `prime_ids` | Ordered prime ids | Modulus represented by each physical limb row; the Q part is the Q basis $B$ |
| Actual scale | Positive finite binary64 $\Delta(v)$ | Per-value encoding factor |
| Component count | Usually two or three for ciphertexts | Degree of the ciphertext phase in $s(X)$ |
| Placement | CPU or indexed CUDA device | Tensor storage location |

Each coordinate identifies a different property: QP names a modulus basis; `prime_ids` identify the Q basis and the physical rows; polynomial domain describes the coordinate system within each polynomial; plaintext representation describes the payload's numerical meaning. Placement locates its storage.

### Plaintext representation

| Representation | Payload and use | Dense layout |
| --- | --- | --- |
| `slots` | Real or complex CKKS message before encoding | Scalar or `[*batch, slot]` |
| `integer_coefficients` | Integer-valued float64 coefficients after encoding and before modular reduction | `[*batch, coefficient]` |
| `approximate_coefficients` | Binary64 centered reconstruction of the active-Q phase for decoding | `[*batch, coefficient]` |
| `rns` | Operation-ready residues with complete RNS state | `[*batch, limb, coefficient_or_ntt_index]` |

`integer_coefficients_to_rns` is the representation boundary that reduces each signed integer coefficient modulo every active prime and materializes the Engine's RNS dtype. An `approximate_coefficients` plaintext stores the binary64 result of centered reconstruction over the active Q basis. Rounding during that conversion prevents general recovery of the original residue vector.

### Polynomial domain, residue representation, and basis

A coefficient-domain polynomial is indexed by coefficients. An NTT-domain polynomial is indexed by Number Theoretic Transform evaluations. Montgomery representation stores residues in a form suitable for modular multiplication. Public ciphertexts couple these axes into two supported arithmetic states:

```text
(coefficient, standard)
(ntt, montgomery)
```

RNS plaintexts additionally support `(coefficient, montgomery)`. A **Residue Number System (RNS)** represents an integer polynomial by residues modulo pairwise-coprime primes. One residue-polynomial row is a **limb**, and `prime_ids[limb_index]` identifies its modulus. The Chinese remainder theorem identifies that residue vector with a unique integer class modulo the prime product. [Integer-to-RNS conversion and reconstruction](ckks/context-and-modulus-chain.md#integers-rns-and-the-chinese-remainder-theorem) gives the maps and representative conventions.

A value on Q basis $B$ has the rows of $B$; QP appends the auxiliary rows to those Q rows. A rescale moves to the target basis, by default the next chain basis, and divides scale by the transition ratio; modulus switching to a basis contained in the source basis selects rows and preserves scale. Default scales and prime widths are independent.

## Tensor and dimension terminology

A **homogeneous batch** is zero or more local message dimensions whose members share one value's CKKS metadata. It is not the slot axis, limb distribution, hybrid key digits, or a set of distributed processes. `*batch` means those zero or more leading logical batch dimensions; broadcasting is valid only where an operation explicitly documents it.

| Value | Dense tensor layout |
| --- | --- |
| `Ciphertext.data` | `[component, *batch, limb, coefficient_or_ntt_index]` |
| `CompressedPlaintext.data` | `[*batch, limb, unique_index]`, with optional per-batch/per-limb implicit values |
| RNS `Plaintext.data` | `[*batch, limb, coefficient_or_ntt_index]` |
| Integer or approximate coefficient plaintext | `[*batch, coefficient]` |
| Slots plaintext | Scalar or `[*batch, slot]` |
| `SecretKey.data` | `[limb, coefficient_or_ntt_index]` |
| `PublicKey.data` | `[key_component=2, limb, coefficient_or_ntt_index]` |
| `KeySwitchKey.data` | `[key_digit, key_component=2, limb, coefficient_or_ntt_index]` |

A **compressed plaintext** stores a structured polynomial or NTT layout whose compact entries and optional implicit values expand to a full RNS plaintext. Compression follows the encoded axis and retains actual scale, domain, basis, and prime rows. [Value model and identity](ckks/value-model-and-identity.md#compressed-plaintext-represents-a-structured-rns-layout) defines cyclic, contiguous, and strided-sparse expansion.

A **ciphertext component** is one polynomial $c_j(X)$. Fresh ciphertexts have two components; ciphertext-ciphertext multiplication produces three until relinearization. In key switching, `key_digit_index` is the stable key-storage digit identity, whereas a local `digit_index` is the position among digits active on one Q basis.

The tensor axes and identifiers have the following distinct meanings:

| Term | Meaning |
| --- | --- |
| Process rank | Integer position of a process globally or within a process group |
| `LOCAL_RANK` | Node-local process index commonly used to choose a local device |
| Device index | CPU/CUDA storage location identifier; not a process rank |
| `tensor.ndim` | Number of tensor dimensions |
| Slot index | Semantic packed-message position |
| Limb index | Physical RNS-row position interpreted through `prime_ids` |

## CKKS encoding, encryption, and arithmetic laws

### Encoding and decoding

Let $m\in\mathbb{C}^S$, and let $\mathcal{E}^{-1}$ map canonical slot order to a real coefficient polynomial. Encoding at actual scale $\Delta$ uses

$$
\widehat m_i=\operatorname{SRound}\!\left(
  \Delta\,\mathcal{E}^{-1}(m)_i
\right).
$$

For the finite-word rounding rule, write $a=|x|$, $n=\lfloor a\rfloor$, and $f=a-n$. With a 32-bit stream word $U$, the implemented threshold and result are

$$
T=\lfloor 2^{32}f\rfloor,
\qquad
\operatorname{SRound}(x)=\operatorname{sgn}(x)
\left(n+\mathbf{1}_{U<T}\right).
$$

Under the uniform-word model $U\in\{0,\ldots,2^{32}-1\}$,

$$
\Pr[U<T]=\frac{T}{2^{32}},
\qquad
\left|\mathbb{E}[\operatorname{SRound}(x)]-x\right|<2^{-32}.
$$

The ideal stochastic-rounding probability is $f$; the implementation quantizes it to $T/2^{32}$. This bound is in coefficient units before division by the actual scale and applies to finite inputs within the supported integer-encoding range.

`encode` returns `integer_coefficients`. `integer_coefficients_to_rns` performs modular reduction into coefficient-domain standard RNS. `decode` consumes integer coefficients or bounded `approximate_coefficients`; it does not consume unreconstructed RNS.

### Ciphertext phase and key relations

A $d$-component ciphertext has decrypted phase

$$
u(X)=\sum_{j=0}^{d-1}c_j(X)s(X)^j\pmod{B_\ell},
\qquad d\in\{2,3\}.
$$

For two components this is $c_0+c_1s$; after multiplication it may include $c_2s^2$. Decryption reconstructs the centered phase over the active Q basis into binary64 approximate coefficients for decoding.

An **external cryptographic relation** is an application-owned relation not represented by a symbolic lineage field. A public key is related to one destination secret polynomial through

$$
k_0(X)+k_1(X)s_{\mathrm{dst}}(X)=e(X)\pmod{B_0}.
$$

Here $e(X)$ is the sampled public-key error polynomial.

A generic key-switch key is directed from one source secret dependency to one destination dependency:

$$
c_0+c_1s_{\mathrm{src}}
\longmapsto
c'_0+c'_1s_{\mathrm{dst}}.
$$

A **key switch** performs that transformation up to the configured key-switch error. **Relinearization** is its specialized three-to-two-component form:

$$
w_0+w_1s+w_2s^2
\longmapsto
c'_0+c'_1s.
$$

The object stores no generic source/destination secret identifiers, so the application preserves the direction. A `RotationKey` does store its normalized signed `rotation_step` specialization. See [Key lifecycle](ckks/key-lifecycle.md).

| Key material | Cryptographic relation or use |
| --- | --- |
| `SecretKey` | Stores $s(X)$ for decryption and derivation of other keys. |
| `PublicKey` | Encrypts under its externally tracked destination secret relation. |
| `KeySwitchKey` | Maps $s_{\mathrm{src}}$ dependency to $s_{\mathrm{dst}}$ dependency. |
| `RelinearizationKey` | Maps the $s^2$ multiplication dependency back to $s$. |
| `RotationKey` | Maps $\sigma_g(s)$ back to $s$ for its stored signed slot step. |
| `ConjugationKey` | Maps $\sigma_{-1}(s)$ back to $s$ for complex conjugation. |

### Domain and residue transitions

For ciphertexts, forward and inverse transitions preserve the ring element while applying the coupled domain/residue change:

$$
(\text{coefficient},\text{standard})
\xrightarrow{\mathrm{forward\ NTT}}
(\text{ntt},\text{montgomery}),
$$

$$
(\text{ntt},\text{montgomery})
\xrightarrow{\mathrm{inverse\ NTT}}
(\text{coefficient},\text{standard}).
$$

For RNS plaintexts, `standard_residues_to_montgomery_residues` and its inverse change residue representation in coefficient domain, while the NTT methods change polynomial domain on Montgomery residues. These transitions preserve actual scale, basis, and `prime_ids`. An inverse NTT remains RNS and is not CRT reconstruction. Every primitive transition requires its named source state. Callers inspect state before choosing a transition; numerical dispatch does not generally reject a value solely because its metadata already names the target state.

### Addition, subtraction, and negation

Compatible ciphertexts add or subtract componentwise:

$$
c_{\mathrm{out},j}=c_{\mathrm{lhs},j}\mathbin{\pm}c_{\mathrm{rhs},j}
\pmod{B_\ell}.
$$

The operands must already match in tensor shape, binary64 actual scale, component count, polynomial domain, basis, residue representation, and `prime_ids`. FHElium does not hide basis, scale, domain, or component alignment inside addition. The caller is responsible for selecting operands produced with compatible CKKS parameters. Negation maps each component to $-c_j\bmod B_\ell$ and preserves state metadata.

### Ciphertext multiplication

For two two-component NTT/Montgomery ciphertexts, multiplication is component convolution:

$$
w_0=a_0b_0,
\qquad
w_1=a_0b_1+a_1b_0,
\qquad
w_2=a_1b_1
\pmod{B_\ell}.
$$

It returns three NTT/Montgomery components on the unchanged Q basis with $\Delta(w)=\Delta(a)\Delta(b)$. The primitive does not implicitly relinearize, change domain, or rescale. Public relinearization accepts a three-component NTT/Montgomery Q ciphertext and uses internal QP key material and scratch space. After P ModDown it returns two Q components in coefficient/standard state by default, or NTT/Montgomery state when that output domain is selected.

### Plaintext arithmetic

An **operation-ready plaintext** is encoded on a Q basis and prepared in the arithmetic state required by an evaluator operation; write its polynomial as $a_{\rm pt}$. For addition it is Montgomery RNS in the ciphertext’s polynomial domain and updates only component zero. The following equations describe ordinary polynomial residues; the implementation accounts for the operand residue representations:

$$
c'_0=c_0+a_{\rm pt},
\qquad
c'_j=c_j\quad(j>0),
\qquad
\Delta(c')=\Delta(c)=\Delta(a_{\rm pt}).
$$

For multiplication it is NTT-domain Montgomery RNS and multiplies every component:

$$
c'_j=c_ja_{\rm pt},
\qquad
\Delta(c')=\Delta(c)\Delta(a_{\rm pt}).
$$

In plaintext addition and multiplication, the plaintext batch shape and the ciphertext batch shape broadcast as in `torch.broadcast_shapes`, and the result has the broadcast batch shape. Neither arithmetic primitive implicitly rescales.

### Rescale and modulus switch

For a value on Q basis $B$ and a target basis $B'$, let $D=B\setminus B'$ and $R=B'\setminus B$ be the dropped and introduced primes, and $\rho=\prod_{i\in D}q_i/\prod_{i\in R}q_i$. **Rescale** computes a rounded quotient on the rows of the target basis:

$$
c'=\operatorname{Round}\!\left(\frac{c\prod_{i\in R}q_i}{\prod_{i\in D}q_i}\right)
\pmod{Q_{B'}},
\qquad
\Delta(c')=\frac{\Delta(c)}{\rho}.
$$

`engine.rescale(value)` targets the next chain basis, for which $\rho=\rho_i$; `engine.rescale(value, basis)` targets any basis that drops at least one prime. `rounding="nearest"` and `rounding="floor"` identify distinct quotient laws. A QP rescale retains the auxiliary rows, so its output modulus is $Q_{B'}P$. The **rescale divisor** $\rho$ is available as a `Fraction` through `engine.rescale_divisor(value)` or `engine.rescale_divisor(source, target)`.

A **modulus switch** to a target basis $B'\subseteq B$ restricts rows from $Q_B$ or $Q_BP$ to the rows of $B'$ without dividing coefficients:

$$
c'=c\pmod{Q_{B'}},
\qquad
\Delta(c')=\Delta(c).
$$

Message preservation requires the centered represented value not to wrap under the smaller target modulus. When $B'\not\subseteq B$, `engine.mod_switch(value, B')` multiplies by the integer $k=\operatorname{round}(\Delta_{B'}\rho/\Delta(c))$, where $\Delta_{B'}$ is the default scale of the chain basis $B'$, and rescales from $B$ to $B'$; the result records $\Delta(c')=\Delta_{B'}$.

### Rotation, automorphism, and hoisting

For a signed **rotation step** $r$,

$$
\operatorname{Rot}_r(m)_j=m_{(j-r)\bmod S},
$$

matching `torch.roll(m, shifts=r)`. Slot $j$ holds the evaluation at $\zeta^{5^j}$ with $\zeta=e^{i\pi/N}$, so the backend maps $r$ to the odd **Galois element** $g=5^{-r}\bmod 2N$, applies $\sigma_g$, and key-switches the transformed secret dependency. `rotation_step` is a user-visible slot displacement; `galois_element` is a polynomial automorphism exponent.

**Rotation hoisting** reuses decomposition, ModUp, and NTT preparation shared by several direct rotations of one component. Each output still performs its step-specific automorphism, key products, ModDown, and output construction. Conjugation applies $\sigma_{-1}$ and computes $m'_j=\overline{m_j}$ with a matching key switch.

### Hybrid key switching and bootstrapping terms

| Term | Definition |
| --- | --- |
| ModUp | Basis extension of each active hybrid digit from its source-prime subset into $Q_BP$, preserving the integer represented by that digit. |
| ModDown | Hybrid key-switch down-conversion from QP to Q, including division by $P$ under its documented rounding law. |
| ModRaise | Centered RNS basis extension used by bootstrapping. It reconstructs over a depleted source basis, chooses the centered representative, and reduces it into a larger Q basis. The current full-slot entry uses the single structural row `[q_b]`. |
| Bootstrapping | CKKS refresh that raises available modulus, maps coefficients to slots, applies periodic reduction, and maps slots back to coefficients. A bootstrap callable executes this composition; its output is a refreshed ciphertext. |
| CoeffsToSlots / SlotsToCoeffs | Linear transforms between coefficient coordinates and cyclotomic slot coordinates. Full-slot branch construction obtains the conjugate coordinate by conjugation. |
| BSGS | Baby-step/giant-step decomposition of a diagonal linear transform into caller-selected rotation groups and an execution schedule, trading key families and repeated work against intermediate computation. |
| Periodic reduction | Bootstrap approximation of the periodic map that removes the encoded large-modulus quotient. The composition field is named `modular_reduction`. |
| Structural base Q prime | The single Q prime of the bootstrap source basis, left after the bootstrap entry drops every other prime. `[q_b]` remains a Q basis, not a third `modulus_basis` value. |

### Basis-conversion equations

The equations in this section state the mathematical maps independently of a particular RNS kernel or table layout. For active hybrid-digit index $\kappa$, let $D_\kappa\subseteq I_\ell$ be its source-prime index set and let

$$
M_\kappa=\prod_{i\in D_\kappa}q_i.
$$

For one coefficient, the source residues uniquely determine $\chi_\kappa\in[0,M_\kappa)$; mixed-radix decomposition represents $\chi_\kappa$ for basis extension. ModUp evaluates that same integer in every destination row:

$$
\left(\operatorname{ModUp}_{D_\kappa\rightarrow Q_\ell P}
  (\chi_\kappa)\right)_{q_i}
=\chi_\kappa\bmod q_i
\quad(i\in I_\ell),
\qquad
\left(\operatorname{ModUp}_{D_\kappa\rightarrow Q_\ell P}
  (\chi_\kappa)\right)_{p_j}
=\chi_\kappa\bmod p_j
\quad(j\in J_P).
$$

ModUp changes the RNS basis of each hybrid digit; it does not divide the represented integer.

ModDown is a basis reduction with division by $P$. Let $y$ be a QP residue vector and let $\widetilde y\in\mathbb Z$ be the integer representative selected for the operation. Let $\operatorname{rep}_P^{\tau}(\widetilde y)$ be the representative of $\widetilde y\bmod P$ selected by rounding convention $\tau$. Two standard choices are

$$
\operatorname{rep}_P^{\mathrm{floor}}(\widetilde y)\in[0,P),
\qquad
\operatorname{rep}_P^{\mathrm{nearest}}(\widetilde y)\in(-P/2,P/2].
$$

Then

$$
\operatorname{ModDown}^{\tau}_{QP\rightarrow Q_\ell}(y)
=\frac{\widetilde y-\operatorname{rep}_P^{\tau}(\widetilde y)}{P}
\pmod{Q_\ell}.
$$

Equivalently, for every active $q_i$ row,

$$
z_i=
\left(y_i-\left(\operatorname{rep}_P^{\tau}(\widetilde y)\bmod q_i\right)\right)
\left(P^{-1}\bmod q_i\right)
\bmod q_i.
$$

Here $y_i=\widetilde y\bmod q_i$, and $z_i$ is the resulting Q-basis residue.

#### Basis-conversion methods

Key-switching operations take one `basis_conversion` value that selects how both conversions are evaluated. For a source prime set with product $M=\prod_i m_i$, let $M_i=M/m_i$, $u_i=M_i^{-1}\bmod m_i$, and let $a_i$ be the source residues of one coefficient.

| Value | ModUp of digit $\kappa$ | ModDown remainder |
| --- | --- | --- |
| `exact` | $\chi_\kappa\in[0,M_\kappa)$ by mixed-radix decomposition | $\operatorname{rep}_P^{\tau}(\widetilde y)$ by mixed-radix decomposition of the P rows |
| `crt` | $\sum_i [a_iu_i]_{m_i}M_i$ with $[a_iu_i]_{m_i}\in[0,m_i)$ | same as `exact` |
| `normalized_crt` | $\sum_i c_iM_i$ with centered $c_i=[a_iu_i]_{m_i}\in[-(m_i-1)/2,(m_i-1)/2]$ | $\sum_j c_jP_j$ with $P_j=P/p_j$ and centered $c_j$ over the removed primes |

The `crt` and `normalized_crt` digit lifts are congruent to $\chi_\kappa$ modulo $M_\kappa$ and differ from it by $kM_\kappa$ with $0\le k<|D_\kappa|$ or $|k|<|D_\kappa|/2$ respectively. The integer $k$ multiplies the key's $M_\kappa$-related noise term, so these lifts change key-switching error but preserve the decrypted message. With `normalized_crt`, the centered sum over removed primes equals $\operatorname{rep}_P^{\mathrm{nearest}}(\widetilde y)+kP$ with $|k|$ smaller than half the number of removed primes; ModDown therefore returns the nearest quotient plus an integer error $-k$, and the `moddown_rounding` selection does not apply. When relinearization rescales in the same quotient, the centered quotient by P is followed by the exact quotient by the dropped Q group $D$ under `rescale_rounding`, so the error $k$ is divided by $D$.

An implementation may evaluate this quotient one P prime at a time, but its tables and residue recurrences must realize the selected map above.

FHElium's current hybrid key-switch path selects $\tau=\mathrm{floor}$; the nearest form above is the standard alternative rather than the current evaluator law.

For centered ModRaise, let $I_{\rm src}$ identify a depleted source-prime set, let

$$
Q_{\rm src}=\prod_{j\in I_{\rm src}}q_j,
$$

and let $a_{\rm src}\in[0,Q_{\rm src})$ be the canonical CRT reconstruction of the source residues. It selects the centered lift

$$
\widetilde a_{\rm src}=
\begin{cases}
a_{\rm src}, & a_{\rm src}\le\lfloor Q_{\rm src}/2\rfloor,\\
a_{\rm src}-Q_{\rm src}, & a_{\rm src}>\lfloor Q_{\rm src}/2\rfloor,
\end{cases}
$$

and extends it to the selected raise basis $B_{\rm raise}$:

$$
\left(\operatorname{ModRaise}_{Q_{\rm src}\rightarrow Q_{B_{\rm raise}}}
  (a_{\rm src})\right)_{q_i}
=\widetilde a_{\rm src}\bmod q_i,
\qquad i\in B_{\rm raise}.
$$

The application must establish that the intended integer coefficient lies in $[-\lfloor Q_{\rm src}/2\rfloor,\lfloor Q_{\rm src}/2\rfloor]$, so the source residues identify it without aliasing. FHElium's current full-slot bootstrap is the special case $Q_{\rm src}=q_b$ before raising to its selected raise basis.

### Bootstrap and linear-transform equations

Let $a$ be a coefficient-coordinate ring vector. Under a normalized convention, let $\mathcal C(a)$ be its cyclotomic slot-coordinate representation and let $\mathcal C^{-1}$ consume that representation as the corresponding SlotsToCoeffs map. Full-slot algorithms may obtain paired real, imaginary, or conjugate branches from those slot coordinates. Ideally,

$$
\mathcal C^{-1}(\mathcal C(a))=a.
$$

Concrete algorithms may distribute a known normalization factor between these two linear maps. Let $\operatorname{MR}$ be centered modulus raising and let $\operatorname{Red}$ act slotwise on $\mathcal C(\operatorname{MR}(a))$ to remove the encoded modulus multiple. The ideal bootstrap composition is

$$
\operatorname{Bootstrap}(a)
\approx
\mathcal C^{-1}\!\left(
  \operatorname{Red}\!\left(\mathcal C(\operatorname{MR}(a))\right)
\right).
$$

For period $H>0$, define the translation-invariant nearest-integer map $\operatorname{NInt}_{+}$ by $\operatorname{NInt}_{+}(k+\tfrac12)=k+1$ for every integer $k$. The resulting centered modular-reduction map is

$$
\mu_H(\theta)=
\theta-H\operatorname{NInt}_{+}\!\left(\frac{\theta}{H}\right),
\qquad
\mu_H(\theta)\in[-H/2,H/2).
$$

The opposite one-sided tie convention produces $(-H/2,H/2]$ instead. Polynomial or trigonometric approximations to $\mu_H$ are evaluated homomorphically on a bounded input interval. A common normalized local approximation for period two is

$$
\rho(\theta)=\frac{\sin(\pi\theta)}{\pi},
\qquad
\theta=2n+\epsilon
\Longrightarrow
\rho(\theta)\approx\epsilon
$$

for integer $n$ and sufficiently small $\epsilon$. The selected approximation, normalization, interval, and error analysis are separate bootstrap design choices.

For a cyclic-diagonal linear map, let $\lambda_r$ be the diagonal vector associated with rotation offset $r$, let $v$ be the input slot vector, and let $\odot$ denote slotwise multiplication:

$$
L(v)=\sum_r \lambda_r\mathbin{\odot}\operatorname{Rot}_r(v).
$$

BSGS writes the rotation offset as $r=h+\beta$, where $h$ is a giant-step offset and $\beta$ is a baby-step offset, and uses the identity

$$
\operatorname{Rot}_h\!\left(
  \operatorname{Rot}_\beta(v)\mathbin{\odot}
  \operatorname{Rot}_{-h}(\lambda_{h+\beta})
\right)
=
\operatorname{Rot}_{h+\beta}(v)\mathbin{\odot}\lambda_{h+\beta}.
$$

Direct and BSGS schedules therefore implement the same linear map while using different rotation grouping and intermediate accumulation orders. See [Composable CKKS bootstrapping](ckks/composable-bootstrapping.md) for the full normalization, basis, scale, key, and error model.

## Distributed terminology

FHElium's distributed model is **Single Program, Multiple Data (SPMD)**: each process runs the same worker function over process-local data and a local device, with application-defined ownership and collective ordering. A **process group** is an ordered set of participating processes; **world size** is the number of processes in that group.

A **collective** is a communication operation that every participating process enters in compatible order. **Descriptor/payload separation** exchanges typed value metadata first so a receiver can validate and allocate before transferring dense tensor payloads.

### Mathematical relationships among process-local values

| Relationship or operation | Definition |
| --- | --- |
| Data parallelism | Processes evaluate independent requests or samples. Outputs remain distinct. |
| Gather | Transport that preserves independent process-local objects in a list; it performs no CKKS arithmetic. |
| Additive partial | One process-local ciphertext representing a summand of a shared logical result. |
| Additive-term parallelism | Processes own disjoint summands and combine compatible ciphertext partials by modular addition. Rotation/diagonal offsets are a common case. |
| Typed ciphertext reduction | A collective that combines additive partials through modulus-aware engine addition. |
| Limb parallelism | Processes own disjoint RNS rows of one logical value. Row-local work is possible only where the operation permits partial layouts. |
| Reconstruction | Structural concatenation of disjoint RNS rows into the complete active-row layout. |

These three operations must remain distinct:

```text
independent objects  -> gather into a list
additive partials    -> reduce with CKKS modular addition
disjoint RNS rows    -> reconstruct by ordered concatenation
```

See [Communication semantics](distributed/communication-semantics.md) for the collective selection model.


## Execution, storage, and lifecycle terms

| Term | Definition |
| --- | --- |
| `TensorResident` | Protocol for a FHElium value whose declared Tensor fields move together, with device/byte inspection and functional `.to(...)`. |
| Value signature | Device-independent description of a nested Tensor/value structure and stored state used to validate reusable copies and graph inputs. External key relations remain properties of the concrete values. |
| `ReusableValueBuffer` | Fixed-address storage for one value-tree signature on one target device, used for eager streaming or CUDA Graph input staging. |
| `DoubleBuffer` | A ring of `ReusableValueBuffer`s, two by default, filled in turn on a transfer stream while the current stream reads the others. |
| `CopyHandle` | Handle for one reusable-buffer copy. It retains source storage and exposes event-based completion and stream-wait operations. |
| Eager execution | Immediate operation dispatch using the supplied values and execution resources. |
| CUDA Graph | Captured fixed GPU schedule replayed with stable addresses. A compiled specialization captures each Graph segment of its schedule; `CudaGraphProgram` captures a deterministic process-local callable with fixed value signatures. |
| Exec schedule | The linked form of a compiled function: buffers with storage classes and static layouts, host registers, and instructions for operator calls, kernel launches, views, copies, collectives, calls, branches, and loops. |
| Runner | The native executor of an exec schedule, available from Python and C++. |
| Graph segment | A maximal run of capture-safe instructions at the top level of an exec schedule, captured and replayed as one CUDA Graph. |
| Shared arena | One device buffer per CUDA device that holds the temporaries of every compiled function on that device at planned offsets. |
| Output region | Runner-owned storage at fixed addresses that holds Graph results; a result the caller still references moves to fresh storage before the region is written again. |
| Compiled execution memory | Device memory of the shared arena and the CUDA Graph pool, reported by `compiled_execution_bytes(device)` and counted in Residency budgets. |
| Borrowed output | Output backed by storage retained and reused by a manual CUDA Graph program. A later replay may overwrite it; an owned copy is required for retention. |
| Compiled artifact | A file written by `fhelium.compile.export` with the planned schedules, kernel images, constants, table recipes, and embedded materials of a compiled callable's specializations. It is loaded with caller keys in Python or C++. |
| Value store | A local repository, `fhelium.store.ValueStore`, of values under logical names with immutable generations. |

**Residency** is process-local management of logical FHElium values and their concrete storage locations. Reusable buffers and CUDA Graph programs retain ownership of their fixed storage.

| Residency term | Definition |
| --- | --- |
| Materialization | A ready managed value at one local location, such as pageable CPU, pinned CPU, or an indexed CUDA device. |
| Residency budget | Optional caller-supplied strict admission limit for managed charges and reservations at one location. Unbudgeted locations still retain current and peak accounting. |
| Residency request | Declarative handle/location postconditions and headroom requirements: what must be true. |
| Residency policy | Pure deterministic ordering and configured fallback choices used to evaluate a request. |
| Residency decision | Manager-issued, state-versioned plan plus policy evidence: why the selected actions are valid for the observed state. |
| Residency plan | Immutable ordered low-level intermediate representation (IR) of `ensure`, `move`, `drop`, and `discard` actions plus scoped memory reservations: how placement changes. |
| Lease | Short-lived protection for active evaluator reads. It remains effective until all consumers, including asynchronous CUDA readers, complete. |
| Hold | Longer-lived retention protection for an idle materialization; active evaluator access uses a lease. |

`ResidencyManager` owns live values, accounting, transitions, and lifetimes. `ResidencyController` derives inspectable decisions against manager state. See [Residency lifetimes](execution/residency-lifetimes.md).

## Compiler, implementation, and build terms

| Term | Definition |
| --- | --- |
| Captured module | The MLIR module that capture records for one call: an `@entry` function of `fhelium_ckks` operations on the call's Ciphertext arguments, held by a `CapturedFunction` with its material bindings. |
| Material | A value a compiled function reads without receiving it as a Ciphertext argument, such as an evaluation key, a public Tensor, a fixed plaintext, or a process group. A `fhelium_ckks.material` operation names it by symbol. |
| Preparation function | The function `@entry_prepare` that preparation outlining moves the ciphertext-independent operations into; its results are the prepared materials `prepared_<i>`. |
| Specialization | The compiled form of one call signature: its captured module, prepared materials, linked function, planned schedule, and material guard. The call signature, made of argument types, layouts, CKKS state, Python scalar values, and Torch modes, selects its reuse; Tensor contents may change. |
| Material guard | The locations of a specialization's materials in the call arguments, the source function, and the Engine's key inventory, checked on each call to rebind replaced materials. |
| Compile | Capture, the MLIR pass pipeline, Backend lowering and linking, and callable specialization. |
| Compiled callable | The result of `@fc.compile`: a `CompiledCallable` whose call prepares a missing specialization before executing it and reuses the resident schedule afterwards. |
| Compile cache | The on-disk store of specializations under `$FHELIUM_CACHE_DIR/mlir`, found by a trace key of the captured module or a source key of the Python source, that lets a new process skip lowering and linking, and with a source key also capture. |
| Pass / pipeline | A pass is an MLIR pass, native or written in Python, that transforms the captured module. A pipeline is a caller-selected ordered sequence of passes run in one MLIR PassManager. |
| Backend | `OperationBackend` owns an operation registry keyed by MLIR operation name and the device resources from which tables are built. Compile links each lowered operation to a Backend fragment; Eager dispatches each operation to the same implementations. Implementations invoke native operators or generate kernels for fused regions. |
| Native operator stack | PyTorch dispatcher schemas, C++ registrations/bindings, CPU/CUDA implementations, and generated Python interfaces loaded by FHElium. |
| Dispatcher schema | Backend-neutral `torch.ops` contract for arguments, returns, mutation, and aliasing. CPU and CUDA registrations implement the same schema where supported. |
| Generated wrapper | Mechanical typed Python interface generated from registered native schemas; handwritten API/orchestration documentation defines the mathematical semantics. |
| ABI | Application binary interface among CPython, the exact PyTorch build and CUDA variant, the local CUDA toolkit, the C++ ABI, target GPU architectures, and FHElium native binaries. FHElium records the additional compatibility identity absent from ordinary wheel tags in its native manifest. |

The word **backend** needs a qualifier when ambiguity is possible: NTT backend policy selects an NTT implementation; a process-group communication backend such as NCCL or Gloo transports distributed data; a Python build backend drives package construction; and the compile Backend links a lowered module to its implementations. These are independent choices.

See [Compile pipeline](compile-pipeline.md), [Compiled execution](execution/compiled-execution.md), and [Compiler IR](compiler-ir.md).

## Distinctions to retain

The model distinguishes the following pairs and groups:

- default scale $\Delta_0$ and per-value actual scale $\Delta(v)$;
- the Q basis of a value and the level of that basis;
- Q/QP modulus basis and the Q basis;
- semantic `modulus_basis` and the internal `include_p` implementation selector;
- plaintext representation, polynomial domain, and residue representation;
- inverse NTT and CRT reconstruction;
- `rotation_step` and `galois_element`;
- local `digit_index` and stable `key_digit_index`;
- process rank, device index, tensor `ndim`, slot index, and limb index;
- gather, additive ciphertext reduction, and limb reconstruction;
- hold and lease;
- target, provider, NTT backend, communication backend, compiler backend, and Python build backend.

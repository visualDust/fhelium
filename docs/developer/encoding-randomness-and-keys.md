# Encoding, randomness, and key construction

The CKKS codec maps ordered complex slots to scaled integer coefficients and reconstructs slots after decryption. Cryptographic data provision constructs secret, public, and evaluation keys, while execution consumes their Tensor payloads and live randomness. These mechanisms are implemented by the libfhelium functions of `fhelium/ckks_operations.h`, called from `backend/ckks/codec/` and `backend/ckks/crypto/`, with randomness from `backend/random/`.

## How does the embedding become integer data?

For ring dimension $N$, a dense message has a final slot axis of length at most $N/2$ and arbitrary leading batch axes. `fhelium::ckks::encode` pads the slot axis to $N/2$. Permutation tables order slot $i$ at the root $\zeta^{5^i}$, $\zeta=e^{i\pi/N}$, and embed the slots into conjugate-symmetric length-$N$ data $z$.

Encoding computes real coefficients using the supplied permutation and twister tables:

$$
a_j=\operatorname{Re}\left(\operatorname{FFT}_{\mathrm{forward\ norm}}(z)_j e^{-\pi i j/N}\right).
$$

Encoding stochastically quantizes $\Delta a_j$ using the device's random-stream seed Tensor as its rounding-state operand. For $|x|=k+f$ with integer $k$ and $0\le f<1$, the implementation adds one to $k$ when a 32-bit random word is below $\lfloor 2^{32}f\rfloor$, then restores the sign of $x$; values with $|x|\ge 2^{52}$ are already integers in binary64 and are kept. Coefficient $j$ reads key-stream word $j$ of the current nonce, and the caller advances the nonce on the device after each call. The rounded coefficients are stored as integer-valued float64, which represents every integer below $2^{53}$ and, at larger magnitudes, keeps the 53 leading bits of $\Delta a_j$. Encoding at level $d$ requires $\max_j|\Delta a_j| < Q_d/2$ for the product $Q_d$ of the level's Q primes, so that the residues of the rounded coefficients determine them; Eager dispatch supplies this bound to `fhelium::ckks::encode`, which compares it with the largest magnitude on the host.

`fhelium::ckks::decode` multiplies by the inverse twister, applies the corresponding inverse FFT, restores slot order, and divides the resulting values by the actual scale $\Delta$. The codec's use of Torch FFT with `norm="forward"` is part of the implemented normalization; changing it requires compensating the embedding equations.

`_embedding.py` caches the permutation and twister tables, `_implementation.py` registers the encode, decode and integer-to-RNS operations, and `_periodic.py` registers compact periodic plaintext preparation. The permutation, twister, and rounding-state arrays are ordinary material operands.

## How do coefficients enter and leave the residue basis?

Integer-to-RNS conversion (`fhelium::rns::lift_integer_coefficients`) reduces each int32, int64 or integer-valued float64 coefficient into the ordered supplied prime rows in one elementwise kernel: row $j$ receives $x+q_j$ when $-q_j\le x<q_j$ and $x \bmod q_j$ otherwise, a standard residue in $[0,2q_j)$ in both cases. A float64 coefficient is read from its bit pattern as $x=\pm\mu 2^e$ with a 53-bit integer $\mu$. For $|x|<2^{63}$ the kernel forms the equal int64 value, so the residues match those of int64 input; for larger $x$ it computes $\pm\mu\,(2^e \bmod q_j) \bmod q_j$ in $[0,q_j)$ with integer multiplication and square-and-multiply for $2^e \bmod q_j$. The selection is made per element on the device, so encoding, encryption and scalar arithmetic do not read coefficient bounds back to the host. After decryption, `fhelium::ckks::decrypt` reconstructs the centered coefficient class modulo the full active Q product using mixed-radix data and half-product comparison. Multiple prime rows cannot generally be replaced by reading one convenient residue.

`Engine.scaled_basis_conversion(residues, ratio, source_prime_ids=..., target_prime_ids=...)` maps the residues of an integer $x$ on a source basis $A$, read as its centered representative modulo $Q_A$, to the residues of $\lfloor rx\rceil$ on a target basis $B$ for a rational ratio $r$. With a magnitude bound $|x|<2^m$, it selects catalog primes $C$ outside $B$ whose product $D$ reaches $2^{m+64}$ (all of them when the catalog has fewer), extends $x$ to $B\cup C$ with the centered basis extension of modulus raising, multiplies every row by $K=\lfloor rD\rceil$, and divides by $D$ with the nearest-rounding rational rescale. The quotient depends only on the residues of $Kx$ modulo the product of $B\cup C$, because that product divided by $D$ is a multiple of every target prime. The result $y$ satisfies $|y-rx|\le\frac12+2^m/(2D)$, so it equals $\lfloor rx\rceil$ except where $rx$ lies within $2^m/(2D)$ of a half-integer. All steps run on the device of the residues; a catalog whose primes outside $B$ have product below $2^m$ is rejected.

The mathematical message must remain within the intended centered range modulo Q; otherwise modular wrap changes the recovered value. FFT approximation, stochastic quantization, encryption noise, key switching, and rescale contribute different errors. Decode with the ciphertext's actual scale rather than an assumed prime width or configuration default.

The [compressed plaintext article](compressed-plaintext-internals.md) explains encoded-axis layouts, which are distinct from visible slot repetition. The [RNS article](rns-and-ntt.md) defines row ordering and representation transitions.

## Which random streams are used?

`fhelium.backend.random.stream.RandomStream` holds one device's int64 seed Tensor of shape `[5]`: four ChaCha20 key words and the nonce. Its samplers call the libfhelium `fhelium_random_ops` operators, which read a stateless coordinate-addressed key stream: sample $i$ of a call uses words $i \cdot w$ through $i \cdot w + w - 1$ of the stream selected by the current nonce, and the stream then increments the nonce in place on the device. Residue outputs take a `[parameter, limb]` RNS parameter table and return `[*batch, limb, coefficient]` residues modulo every row; without the table, samplers return centered int64 coefficients. The stream is bound as the `ckks-random-stream` Backend resource; compiled schedules read its seed Tensor from the device resources and advance it as Eager does.

Secret-key generation samples ternary coefficients with nonzero probability 2/3, or a fixed-weight support from the smallest 127-bit labels when a Hamming weight is supplied. Public-key generation samples Gaussian error and then uniform residues. A key-switching key first takes its seed rows from the stream block at the current nonce, expands them to the uniform component of every digit (`SeedSpec` in `fhelium/ckks_keys.h`), and samples one Gaussian error per digit. Encryption samples $e_0$, the zero-mean ZO(0.5) mask $v$, and $e_1$ in this order: $e_0$ is added to the residues of the lifted plaintext, $v$ is sampled directly as residues, and $e_1$ is added to the second component in place. Encoding consumes the same stream through stochastic rounding. Each call advances the nonce once.

`Engine.sample_polynomial(distribution, basis=..., domain=...)` exposes these samplers for algorithms built on FHElium: ternary, discrete Gaussian and uniform polynomials on the level-zero Q or QP rows or on any list of prime IDs, returned as coefficient/standard or NTT/Montgomery residues and drawn from the device stream. A Gaussian of standard deviation $\sigma$ is sampled as $e=\sum_{k<K}4^k y_k$ with independent table samples $y_k$ of deviation $\sigma_c$, $\sigma^2=\sigma_c^2\sum_k 16^k$, accumulated modulo every row by Horner's rule (`fhelium/eager/_sampling.py`). The component deviation satisfies $\sigma_c\ge 4\eta_\epsilon(\mathbb{Z})$ for $\epsilon=2^{-128}$ when $K>1$, the condition of Peikert's convolution theorem (CRYPTO 2010, Theorem 3.1) under which each accumulation stays statistically close to a discrete Gaussian. The table size stays below about 450 rows for any $\sigma$, and $\sigma$ is not limited by 64-bit integers or binary64; decryption flooding uses this sampler. The `uniform_integer` distribution with `bits=b` draws coefficients uniform on $[-2^b,2^b)$ from $\lceil(b+1)/32\rceil$ keystream words per coefficient, also accumulated by Horner's rule modulo every row, so $b$ is not limited by 64-bit integers.

Use fixed seeds and nonces for reproducible experiments. Cryptographic use requires suitable seed entropy and unique nonces for independent streams under the same key. Reusing a seed/nonce or restoring the same stream state can repeat samples. CKKS security estimates depend on ring dimension, modulus chain, secret distribution, and error parameters.

## What relation does each key represent?

libfhelium constructs every key (`fhelium/ckks_keys.h`): `create_secret_key`, `prepare_secret_key`, `create_public_key`, `create_key_switch_key`, `create_relinearization_key`, `create_galois_key` for rotation and conjugation keys, and `convert_secret_key` for the change of RNS basis that encapsulation keys use. Each function samples its components at consecutive nonces of the stream without modifying it, and the caller advances the stream by the number of sampled components. The default digit partition comes from `key_digit_sizes` (`fhelium/ckks_parameters.h`), which groups consecutive Q primes while their product stays below $P$. `KeyGenerationResource` groups the device's RNS/NTT contexts and random stream and provides the named tables of these functions. The key-switching functions return a `KeySwitchKey` that holds the key data, its seed rows, and its `SeedSpec`; `expand_key_switch_key` and `compact_key_switch_key` return the other storage form of a seeded key. `CkksKeyGenerator` checks key states, selects the key rows and digits, calls the native function, and returns the public key value classes; `KeySwitchKey.expand` and `KeySwitchKey.compact` in `fhelium.values` call the native `expand_key_switch_key` and `compact_key_switch_key`.

| Value | Relation or purpose | Stored Tensor axes |
| --- | --- | --- |
| Secret key | Ternary polynomial $s$ | `[limb, ntt_index]` |
| Public key | $k_0+k_1s=e$ modulo the selected basis | `[key_component=2, limb, ntt_index]` |
| Hybrid key-switch key | Digit relation from $s_{\rm src}$ to $s_{\rm dst}$ | `[key_digit, key_component=2, QP_limb, ntt_index]` |
| Relinearization key | Switch the $s^2$ term to $s$ | Hybrid key-switch layout |
| Rotation/conjugation key | Switch the automorphed secret relation to the target secret | Hybrid key-switch layout with operation identity |

Secret and public key payloads are constructed on the first chain basis in NTT/Montgomery representation. A hybrid key-switch key stores the source basis $B$ selected by `source_basis`, its auxiliary P rows and the corresponding digit planes. The default P is `parameters.key_layout(B).auxiliary_ids`; `p_prime_ids` selects another ordered auxiliary basis of pool primes outside $B$. For digit $d$, the embedded source rows satisfy

$$
k_{d,0}+k_{d,1}s_{\mathrm{dst}}=P s_{\mathrm{src}}+e_d,
$$

where $P$ is the auxiliary-basis product. The source term is present only in the digit's embedded Q rows. Digit selection on a smaller Q basis preserves the stable key-digit mapping.

## How does encryption use the public key?

For encoded message polynomial $m$, ZO(0.5) mask $v$, and sampled errors $e_0,e_1$, encryption constructs

$$
c_0=vk_0+m+e_0,\qquad c_1=vk_1+e_1.
$$

The mask follows Section 3.4 of [Cheon, Kim, Kim, and Song, *Homomorphic Encryption for Arithmetic of Approximate Numbers*](https://yongsoosong.github.io/files/papers/HEAAN.pdf) (ePrint 2016/421): ZO($\rho$) assigns probability $\rho/2$ to each of $-1$ and $+1$, and $1-\rho$ to zero; encryption selects $\rho=0.5$. The shared RNG helper draws uniform integers $u\in\{0,1,2,3\}$ and maps them to $0,+1,-1,0$, respectively, using the difference of the two bits. The power-of-two bound is unbiased, giving probabilities $1/4,1/2,1/4$ for $-1,0,+1$ while preserving Tensor device, integral dtype, and channel layout. Backend and Legacy encryption use the same helper and retain the existing stream/nonce mechanism. Correcting the former binary mask changes encryption samples even with the same fixed seed and nonce.

Writing the public-key error as $e_{\mathrm{pk}}=k_0+k_1s$, decryption yields $m+ve_{\mathrm{pk}}+e_0+e_1s$. Conditional on a fixed public key, the zero-mean mask removes the contribution $\mathbb{E}[v]e_{\mathrm{pk}}$ caused by the former nonzero mask mean. The remaining noise and the encoding error determine slot precision; individual slots need not have equal errors.

`crypto/_encryption.py` performs the supplied NTT transitions and modular products. It consumes public-key and parameter/table Tensors plus a bound sampler handle. Coefficient output performs the inverse transition and standard-residue addition; NTT output retains the selected NTT/Montgomery arithmetic form.

Secret-key encryption, `engine.encrypt(plaintext, secret_key=s, seed=...)`, forms the Q-basis ciphertext

$$
c_0=-as+m+e,\qquad c_1=a
$$

on the plaintext's level rows, where $a$ is the seed expansion that key generation uses for $k_{d,1}$ (batch entry $b$ reads seed row $b$) and $e$ is the stream error. The seed is drawn from the device stream when omitted. The default NTT/Montgomery output records the seed rows on the ciphertext, which serialization stores in place of $c_1$; the security of this form rests on ChaCha12 as for seeded keys.

`crypto/_decryption.py` evaluates $c_0+c_1s$ or $c_0+c_1s+c_2s^2$, converts the phase to coefficient/standard RNS, and reconstructs centered Q coefficients. Slot decoding then applies the inverse scale and embedding. With `flooding`, `Engine.decrypt` first adds a Gaussian of deviation `flooding.sigma` to $c_0$ in the ciphertext's domain, so the phase carries the flooding noise before reconstruction.

## How is data provision connected to execution?

Engine factories select device services and invoke key construction. Existing keys can be supplied to Eager operations or installed in the Engine. Compiled functions read the keys that their source supplies as materials, located again on each call; capture, linking, and loading never create an absent evaluation key.

Extend codecs beside their table and embedding owners, and extend key constructions beside the relevant secret relation. Preserve sample distributions, scale and row conventions, and the declared Tensor ABI. Value files are unencrypted, and secret keys are written only with `allow_secret=True`; exported artifacts embed the plaintexts and public Tensors a function reads ([Compiled artifact format](compiled-artifact-format.md)).

# Key lifecycle

Keys are typed values carrying Tensor payloads, arithmetic metadata and operation specialization. An application creates or loads these values, retains the keys needed by its consumers, places them on execution devices and supplies them to evaluation. Their lifetime follows the references held by the application, prepared computations and executables.

## Key families and secret relations

| Key | Mathematical role | Stored specialization |
| --- | --- | --- |
| `SecretKey` | Decryption and derivation of key material | Secret polynomial and arithmetic state |
| `PublicKey` | Public-key encryption | Q rows and arithmetic state |
| `RelinearizationKey` | Switch the multiplication dependency from $s^2$ to $s$ | Hybrid digit supports and QP rows |
| `RotationKey` | Switch an automorphism-transformed secret back to $s$ | Normalized signed rotation step, hybrid digit supports and QP rows |
| `ConjugationKey` | Switch the conjugation-transformed secret back to $s$ | Hybrid digit supports and QP rows |
| `KeySwitchKey` | Switch a source secret dependency to a destination dependency | Hybrid digit supports and QP rows |

A generic key switch maps the ciphertext phase

$$
c_0+c_1s_{\mathrm{src}}
\longmapsto
c'_0+c'_1s_{\mathrm{dst}},
$$

up to key-switch error. The application maintains these source and destination relations and the mathematical parameter context in which the keys were generated. Matching Tensor layouts, prime indices or rotation steps establishes structural suitability for an operation; it cannot establish the secret relation. [Terminology and mathematical model](../terminology-and-mathematical-model.md#ciphertext-phase-and-key-relations) defines the corresponding phase equations.

## Shared evaluation-key inventory

`EvaluationKeySet` is an inventory of ordinary `RotationKey`, `RelinearizationKey`, `ConjugationKey` and `EncapsulationKey` objects. Construction accepts an iterable of these values. Several consumers can share one inventory, and one rotation step can have several stored layouts or device copies. Public and secret keys remain with the encryption, decryption and key-generation owners.

`add` and `update` retain supplied object references and deduplicate by object identity. Distinct key objects remain distinct entries even when their operation role or payload shape agrees. `remove` and `clear` release only the inventory's references. A prepared computation or another application reference can keep the same key and its Tensor storage alive afterward.

Inventory membership describes available material. A consumer selects from that material using its required operation, normalized rotation step, Q basis, auxiliary primes, physical key rows, ring dimension, residue dtype and device. The consumer's Q basis determines the rows it needs; the inventory stores the key's actual coverage and layout. A key can therefore serve several bases without being entered once per basis.

A `RotationKeySet` represents a selected step-to-key mapping. It is useful for a group of operations that has already chosen one key per step. The shared `EvaluationKeySet` can retain several such alternatives until the consumer chooses a suitable group.

With complete execution facts, rotation selection prefers fewer primitive key-switch applications, then fewer active digit applications, then fewer bytes across the distinct selected key payloads. Insertion order breaks ties. Single-role selection prefers fewer active digits, then smaller stored payloads and insertion order. These rules give deterministic reference selection; they do not predict measured latency. With incomplete facts, selection requires a unique candidate consistent with the known requirements.

## Engine key set

Every Engine holds one `EvaluationKeySet`, `engine.keys`: the set passed as `Engine(keys=...)`, or an empty set the Engine created. Several Engines can share one set. Ciphertext operators and keyless Engine operations select their relinearization, rotation and conjugation keys from it by role, normalized rotation step, the Q rows of the input, ring dimension, dtype and device, using the ranking of the next section. When no key matches, the Engine copies a key of the same role and step from another device if `allow_automatic_key_replication` is set, otherwise generates one from its secret key if `allow_automatic_key_generation` is set (the default), and adds the result to the set; with neither, the operation raises `KeyError`. `engine.rotate_by_step` then composes a rotation from the steps the set holds when they decompose its step. A key is validated against the Engine's configuration once, when it first enters use. Installing another secret key clears a set that the Engine created and stops selection of the keys generated under the previous secret from an application-owned set.

The secret and public keys are held separately, as `engine.secret_key` and `engine.public_key`. An Engine without a secret key evaluates with the keys of its set and cannot generate or decrypt.

## Coverage, digit supports and group compatibility

A key-switch Tensor has axes `[digit, key component, limb, coefficient]`. `prime_ids` gives its ordered physical QP rows, while `digit_prime_ids` gives the mathematical Q support associated with each stored digit plane. Both describe the existing payload.

The key's stored basis consists of its source Q rows followed by a disjoint auxiliary P basis. P is part of the key layout and can differ between inventory members. A prime outside the source Q basis can belong to that key's P basis. The physical row order follows the stored Q and P sequences, so the concatenated IDs need not be globally increasing. Changing the auxiliary basis requires new key material. Restriction to a smaller Q basis uses an interval of the stored Q rows and retains the original P rows and digit planes.

Key creation takes the source Q basis of its consumers: `create_relinearization_key`, `create_rotation_key`, `create_conjugation_key` and `create_key_switch_key` accept `source_basis=` (default `chain[-1]`), and `declare_key` declares a key of the same layout without key data. The default layout of a source basis $B$ is `parameters.key_layout(B)`, a `KeyLayout` with `source_ids` $=B$, `auxiliary_ids` (the primes of $P$) and `digit_prime_ids` (consecutive runs of $B$); `digit_prime_ids=` and `p_prime_ids=` select another layout. `EvaluationKeyRequirements` lists, per role and rotation step, the source bases at which a computation consumes a key, and `engine.create_keys(requirements)` creates one key per role and step whose layout covers those bases.

When an existing key serves a smaller Q basis, execution intersects each stored digit support with that basis and retains the original plane index for every nonempty intersection. Creating a fresh key for a smaller source basis can instead choose a new partition and store fewer digit planes and rows. These choices produce different key material and different key-switch noise.

Hoisted rotations share the decomposition, basis extension and NTT of one source component. Their selected keys must agree on the effective digit partition and the physical layout needed by that shared preparation. Selecting individually usable keys for each step is insufficient when the resulting group cannot share those operands. The same requirement applies to the final key switches accumulated into one shared quotient. Independent rotations and the earlier switches of composed paths can consume different stored layouts.

A normalized signed step lies in $[-S/2,S/2)$ for $S$ slots. Direct rotation keys reduce sequential key switches, while a smaller signed-power basis composes the same requested rotation from several keyed operations. The schedule determines both the required steps and which keys must form compatible groups. [Composable CKKS bootstrapping](composable-bootstrapping.md) gives one consumer of this model.

## Provisioning and preparation

Provisioning creates or loads the material required by a consumer schedule. Engine factories create individual key values; a consumer's provisioning helper can reuse compatible inventory members and generate missing groups. Its storage decision must account for all of that consumer's uses, because one larger key can be shared across stages while several smaller keys require separate allocations.

```mermaid
flowchart LR
    SOURCE[Create or load typed keys]
    POOL[Application-owned shared inventory]
    SELECT[Consumer material discovery]
    BOUND[Selected key references and numerical materials]
    EXEC[Prepared Eager or Compile execution]
    SOURCE --> POOL --> SELECT --> BOUND --> EXEC
```

Preparation selects existing keys and records those choices in ordinary material dictionaries. A prepared computation retains the selected key references and its numerical materials. Subsequent additions or removals in the inventory do not change those bindings. In-place changes to a selected Tensor remain visible to execution; changing its layout or placement requires new preparation for the resulting execution contract.

A compiled function reads each evaluation key as a `fhelium_ckks.material` whose type records the key's role and its actual prime and digit layout. Capture records the key objects that the source passes and the keys that the Engine selects from `engine.keys` for keyless operations and Ciphertext operators. On later calls, a key object of the same layout that replaced the captured one at its located position, in the call arguments, the source function, or `engine.keys`, is bound in its place; a key of another layout prepares a new specialization. A *declared key*, returned by `Engine.declare_key`, has the role, prime rows, and digit partition that key generation would produce and no key data; preparation and export compile against it, and calls bind generated keys of that layout. An exported artifact records each key by role and layout, and the loading process binds keys of those layouts. Key generation is a provisioning action performed before these stages. [Compiler IR](../compiler-ir.md) describes materials and [Compile pipeline](../compile-pipeline.md) describes material location.

Key-taking Eager operations such as `rotate_with_key` use the key value they receive; keyless operations and Ciphertext operators select from `engine.keys` as described in [Engine key set](#engine-key-set).

## Seeded key format and resident state

A key-switching key generated by FHElium consists of the component $k_{d,0}$ of every digit $d$, one seed row per digit and a seed specification. The uniform component $k_{d,1}$ is the deterministic expansion of the seed row: ChaCha12 blocks keyed by the seed, with a block counter formed from the coefficient segment and sampling attempt, the stored row $r$ and the digit $d$, are mapped to residues by Lemire's rejection method. Every residue is uniform on $[0,q_r)$ and is the stored NTT-domain Montgomery residue itself. The seed specification records the generator, its round count and the moduli of the stored rows, so a key can be expanded without further context. Keys imported from another system without a seed hold both components.

A key with a seed is resident in one of two states. An expanded key holds $k_{d,0}$ and $k_{d,1}$, and key switches read both. A compact key holds $k_{d,0}$ and the seed, and key switches generate $k_{d,1}$ while forming the digit products. Both states give bitwise identical results. The compact state halves key memory and adds generation work to every key switch: measured on an RTX PRO 6000 Blackwell Max-Q (300 W), a 13-tier bootstrap is about 6% slower and Eager key switches are 13–16% slower, while on an RTX A6000 the bootstrap latency is unchanged. `key.expand()` returns the key with $k_{d,1}$ generated on its device, and `key.compact()` returns it without $k_{d,1}$; both share the seed rows and leave the original key unchanged.

An Engine created with `expand_keys=True` (the default) generates expanded keys and, when `engine.keys` holds a compact key, selects its expansion, generated once and kept while the compact key is alive. With `expand_keys=False` it generates and keeps compact keys. A compact key passed directly to an operation executes on the generating path. Compiled programs record whether each key is expanded in its key type state; a key in the other state requires a new specialization.

Security of a seeded key rests on the RLWE assumption with $k_{d,1}$ replaced by ChaCha12 output, that is, on ChaCha12 being a pseudorandom function, and on the quality of the Engine random stream that supplies the seeds.

The caller may supply the seed. `create_public_key`, `create_key_switch_key`, `create_relinearization_key`, `create_rotation_key` and `create_conjugation_key` accept `uniform_seed`, an int64 `[5]` Tensor $(w_0,\ldots,w_3,\mathrm{id})$; digit $d$ uses seed row $(w_0,\ldots,w_3,\mathrm{id},d)$, and a public key uses row 0. Keys generated under different secrets from one seed therefore share their uniform components, which `Engine.expand_seed(seed, prime_ids=..., count=...)` reproduces without any secret. The key-switching functions also accept the uniform components directly as `uniform_component_by_key_digit`, and `create_public_key` as `uniform_component`; such keys carry no seed and are stored in full. A public key with a seed is stored as $k_0$ and its seed row.

## Placement, persistence and lifetime

The application decides which process owns, replicates, broadcasts, stages or evicts each key. An inventory may contain keys on several devices; selection uses the consuming device. Individual key copies can be created with `key.to(device)`. Primitive Eager execution rejects a key on another device by default, while `allow_automatic_key_replication=True` enables Engine-managed replicas. Copy lifetime and device trust remain application responsibilities.

Residency management governs physical materializations and their active lifetimes. The shared inventory governs references to available key values. Clearing an inventory neither evicts a key retained by another owner nor erases device memory. [Residency lifetimes](../execution/residency-lifetimes.md) defines the corresponding storage mechanisms.

Key persistence saves the actual payload, ordered prime rows, digit supports and operation specialization. A key with a seed is saved as $k_{d,0}$, the seed rows and the seed specification in either resident state and loads compact. Loading restores those facts; the application restores the associated parameter context and secret relations before use. Typed secret-key serialization requires an opt-in, and storage encryption and access control belong to the deployment. [Persistence and artifacts](../execution/serialization-and-artifacts.md) defines the value format and artifact lifecycle.

Steady-state evaluator measurements exclude key creation, loading, movement and material preparation unless their timing scope includes those actions. Report retained key bytes together with temporary execution storage and any device replicas; counting rotation steps alone does not describe the memory cost.

## Related concepts

- [Distributed SPMD model](../distributed/spmd-model.md)
- [Ownership and runtime responsibilities](../architecture/ownership-and-responsibilities.md)

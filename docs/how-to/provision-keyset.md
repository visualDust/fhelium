# Manage evaluation keys

Every Engine selects relinearization, rotation and conjugation keys from one container, `engine.keys`, an `EvaluationKeySet`. This page covers how keys enter that set, how operations select from it, and how consumers such as prepared algorithms, compiled functions and loaded artifacts bind keys. [Example 02](../tutorial/key-materials.md) runs the main steps.

## 1. Keys of an Engine

| Key | Used by | Held in |
| --- | --- | --- |
| `SecretKey` | decryption, key generation | `engine.secret_key` |
| `PublicKey` | public-key encryption | `engine.public_key` |
| `RelinearizationKey` | relinearization of a three-component product | `engine.keys` |
| `RotationKey(s)` | rotation by normalized step $s$ | `engine.keys` |
| `ConjugationKey` | conjugation | `engine.keys` |
| `KeySwitchKey` | change of secret relation | passed to `engine.switch_key` |

An operation that needs an evaluation key selects one from `engine.keys` by role, rotation step, the Q rows of its input, ring dimension, dtype and device. When no key matches:

1. with `allow_automatic_key_replication=True`, a key of the same role and step on another device is copied to the operation's device;
2. otherwise, with `allow_automatic_key_generation=True` (the default), a key is generated from `engine.secret_key`, which is itself generated on the operation's device when the Engine has none;
3. otherwise the operation raises `KeyError` naming the role, step, rows and device and listing the rotation steps the set holds. `engine.rotate_by_step` and `rotate_many_by_steps` instead compose a rotation from the steps the set holds when they decompose its step.

A replicated or generated key is added to `engine.keys`, and the logger `fhelium.keys` records it at `INFO`. Each key is validated against the Engine's configuration once, when an operation first uses it.

```python
y = (x * x).roll(3)              # adds a relinearization key and RotationKey(3)
print(sorted(engine.keys.rotation_steps()))
```

`engine.relinearization_key`, `engine.rotation_key(step, device=...)` and `engine.conjugation_key` return the key that an operation on the highest-level chain basis on that device selects, adding one under the same rules. Key-taking operations such as `engine.rotate_with_key(x, key)` and `engine.relinearize(x, key)` use the key they receive and leave `engine.keys` unchanged.

## 2. Provision keys ahead of time

`EvaluationKeyRequirements` maps each role a computation uses (relinearization, conjugation and each rotation step) to the Q bases of the ciphertexts whose key switches use it. A compiled function reports the requirements of a call without running it, and `engine.create_keys` generates one key per role for a Q basis that covers all its uses:

```python
from fhelium import compile as fc

layer = fc.compile(model)
requirements = layer.required_keys(x)
keys = engine.create_keys(requirements, device="cuda:0")
engine.keys.update(keys)
```

`required_keys` captures the source for the arguments' signature and runs the call's pass pipeline and lowering without executing anything; the requirements are read from the key switches of the lowered program, including those inside bootstrapping, so a custom pipeline changes them accordingly. The next compilation of the same signature reuses that lowering when the installed keys have the layouts `create_keys` generated. The arguments only need the state and layout of real inputs. Requirements can also be written directly, `EvaluationKeyRequirements(rotations={1: frozenset({chain[-1]}), 2: frozenset({chain[-4]})}, relinearization=frozenset({chain[-1], chain[-2]}))` with `chain = engine.parameters.chain`, or obtained from algorithm plans such as `plan.key_requirements(strategy)` of a bootstrap, and `|` unites the requirements of several computations.

A key generated for source basis $B$ stores the Q rows of $B$ and covers every Q basis whose rows $B$ contains. `create_keys` generates each key for the level-0 chain basis, no later on the chain than the role's first use, that contains the rows of all its use bases; on a chain that drops primes from one end, this is the first use basis. `create_keys(requirements, basis=engine.parameters.chain[-1])` generates every key with the full-basis layout, which covers all chain bases, and `create_rotation_key(step, secret_key, source_basis=..., digit_prime_ids=...)` selects other layouts. Compilation checks that each key bound to a program covers every basis on which the program uses it, and Eager key switches apply the same rule; a key that does not raises `ValueError` naming the role or step, the Q basis and the key's layout.

Deployment with supplied keys installs the application's evaluation keys before compilation and sets `allow_automatic_key_generation=False`. Compile then keeps the layout of the key that the Engine actually selects, including an implicit key selected for ciphertext operators; it may change only the basis conversion within the operation's numerical contract. `required_keys().layouts` does not request replacement layouts for these supplied keys. A missing key must be provisioned by the application.

Planning before key generation keeps `allow_automatic_key_generation=True` while calling `compiled.required_keys(x)`. The returned `layouts` describe the implicit keys selected by the compilation pipeline, and `engine.create_keys(requirements, secret_key, device=...)` creates the corresponding data. Install those keys in `engine.keys` before execution, or let a direct compiled call generate missing layouts through the frontend.

## 3. Share keys and deploy without the secret key

`Engine(parameters, keys=keys)` uses an application-owned set instead of creating an empty one. Several Engines can share one set, and keys added through any of them are visible to all. A server that evaluates but never decrypts holds the evaluation keys and no secret key:

```python
server = Engine(parameters, keys=keys, allow_automatic_key_generation=False)
x = server.attach(received)      # a deserialized or transferred ciphertext
y = (x * x).roll(1)
```

`attach` validates a ciphertext against the Engine's configuration and binds it, so its operators run on this Engine. Values that an Engine produces are bound to it already, and an operator that combines values of two Engines raises. A bound value keeps its Engine, and with it the Engine's keys and tables, allocated for as long as the value is alive. Serialization, call signatures and compile cache keys exclude the binding.

Keys of several parties can share their uniform components through a common seed: `engine.create_public_key(secret, uniform_seed=seed)` and the `create_*_key` methods with `uniform_seed=seed` give every party the same $k_1$, which `engine.expand_seed(seed, prime_ids=key.prime_ids)` reproduces without a secret key.

`engine.set_secret_key(key)` installs a secret key and removes the public key. When the Engine created its own `keys`, that set is cleared, because its generated keys belong to the previous secret; an application-owned set keeps its entries, and the Engine stops selecting the keys it generated under the previous secret.

## 4. Query the set

```python
keys.rotation_steps()                      # normalized steps with at least one key
keys.rotation(5, device="cuda:0")          # a matching RotationKey or None
keys.rotation_keys, keys.relinearization_keys, keys.conjugation_keys
```

`keys.rotation(step, q_prime_ids=..., ring_dimension=..., dtype=..., device=...)` returns the key an operation with those facts selects; with facts omitted it returns a key only when one candidate matches. `select_rotations(steps, ...)` selects a group for several steps.

## 5. Multiple layouts per step

The set can hold several keys for one role and step, for example a key for the highest-level chain basis and a smaller key generated for a later chain basis, or copies on different devices:

```python
keys.add(
    engine.create_rotation_key(
        1, secret_key, source_basis=engine.parameters.chain[-4], device="cuda:0"
    )
)
```

Selection considers keys whose rows cover the operation's active Q basis on its device. Among those, rotation groups prefer fewer primitive rotations and then fewer active digits, single keys prefer fewer active digits, and both then prefer smaller payloads and insertion order. A rotation on `chain[-4]` therefore selects the `chain[-4]` key above, and a rotation on `chain[-1]` selects the `chain[-1]` key. Selections are cached per set version, so adding or removing a key takes effect at the next operation. Sections 7 and 8 describe basis-specific and alternative auxiliary layouts in detail.

## 6. Choose rotation coverage

Derive rotation steps from the actual packing and evaluator schedule, normalize them with the Engine's slot convention, and verify the directions against a cleartext reference. Padding, negative rotations and baby-step/giant-step decomposition can change the required steps even when matrix dimensions agree.

| Strategy | Stored material | Online work |
| --- | --- | --- |
| Direct keys | One compatible key for every required step | One keyed operation per requested rotation |
| Signed-power basis | A smaller set of signed-power keys | Composed rotations for other steps |
| Signed powers with direct baby steps | A basis plus the selected BSGS baby steps | Composed giants and directly hoistable babies |

Measure end-to-end latency, retained key bytes and temporary execution memory together. Shared baby decomposition requires a compatible group of direct keys. The presence of every step somewhere in an inventory does not guarantee that those entries form such a group.

## 7. Provision a bootstrap

An `EvaluationKeySet` retains references to rotation, relinearization, conjugation and encapsulation keys and deduplicates by object identity: `add` and `update` keep one entry per object, while distinct keys for the same step coexist. Keep all members within the secret relation and parameter context intended by the consumers; structural selection does not establish those cryptographic relations.

A `fhelium.bootstrap` plan provisions its keys into a set:

```python
from fhelium import bootstrap

plan = bootstrap.plan(engine, intermediate_weight=48)
bootstrap.create_evaluation_keys(
    engine,
    plan,
    secret_key,
    into=engine.keys,
    rotation_key_strategy="all_required",
)
```

The helper returns the set it filled, reuses compatible existing groups, and creates missing rotation, relinearization and conjugation material through Engine factories. Its layout choice accounts for additional storage across the composition's consumers, including shared steps and reuse across stages. When requested direct babies need new material, the helper completes a common layout for their hoisted execution. A complete mixed inventory is reused without generation and executes those babies independently; setting `hoist_baby_rotations=False` also permits independent layouts when filling gaps. Repeating provisioning can reuse material already present. A plan with `Encapsulated` raising also adds its low and return keys, which use the intermediate-secret relation and auxiliary bases.

Inspect `plan.key_steps(strategy)` and `plan.key_requirements(strategy)` to see the requested rotation strategy and capability roles. These queries describe the standalone basis and contain no generated key data. The default `all_required` strategy requires direct keys for its logical rotations, and the baby-step strategy requires direct baby keys. Signed-power requests can reuse more direct paths already present in the set. Generate or load the needed keys before `prepare`, capture or linking.

## 8. Select basis-specific layouts when they reduce total storage

A primitive factory can create a key for a chosen source basis:

```python
basis = engine.parameters.chain[-4]
narrow_key = engine.create_rotation_key(
    8, secret_key, source_basis=basis, device=secret_key.device
)
engine.keys.add(narrow_key)
print(narrow_key.prime_ids, narrow_key.digit_prime_ids)
```

For `source_basis=basis`, the fresh key uses `engine.parameters.key_layout(basis)`: `source_ids`, the source basis; `auxiliary_ids`, an auxiliary basis minimizing row work; and `digit_prime_ids`, and a balanced consecutive digit partition whose products are below the auxiliary product. A supplied `p_prime_ids` basis uses a greedy partition unless the caller supplies the digit partition. `digit_prime_ids=` permits a caller-selected partition in either scope. An existing broader key instead keeps its stored digit planes when used on a smaller basis: execution intersects each stored support with active Q and uses the original plane indices.

The key-switch, rotation, relinearization and conjugation factories also accept `p_prime_ids=`. The selected ids must be distinct pool primes outside the key's source basis. For example, a key generated for $B_3$ can use the chain primes outside $B_3$ together with the spare primes:

```python
parameters = engine.parameters
auxiliary_ids = tuple(
    i for i in range(len(parameters.primes)) if i not in parameters.chain[-4]
)
alternative = engine.create_rotation_key(
    8,
    secret_key,
    source_basis=parameters.chain[-4],
    p_prime_ids=auxiliary_ids,
    device=secret_key.device,
)
engine.keys.add(alternative)
```

This generates new key material with Q rows followed by the selected P order. Supplying auxiliary ids also makes the default digit partition use that auxiliary product; omitting `p_prime_ids` retains the auxiliary basis of `key_layout`. A larger P can reduce the digit count while increasing quotient and transform work. Compare the complete consuming operation and shared inventory before choosing an alternative.

The set can retain both keys for step 8. Selection reads the actual digit supports, QP rows, ring dimension, dtype and device required by the consumer. The consumer's Q basis selects the rows it needs; it is not a lookup identity of the set. Members of a hoisted group share the stored QP row order and digit supports required by its common decomposition.

A basis-specific key can reduce one operation's key payload and digit work, but a separate key for every chain basis can increase the total retained inventory. Compare the additional bytes needed for the entire workload before generating alternatives. A shared broader key can be preferable when several consumers reuse it.

## 9. Keep keys compact when memory is short

Generated keys are expanded by default: each digit holds both components, and key switches read them. Compact keys hold the first component and a seed and generate the uniform component during each key switch, which halves key memory and lengthens key switches (about 6% for a 13-tier bootstrap and 13–16% for Eager key switches on an RTX PRO 6000 Blackwell Max-Q Workstation Edition at 300 W; unchanged bootstrap latency on an RTX A6000 at 300 W). Create the Engine with `expand_keys=False` to generate and keep compact keys:

```python
engine = Engine(parameters, expand_keys=False)
rotation_key = engine.create_rotation_key(8, secret_key)
assert not rotation_key.is_expanded
```

`compact()` returns a key without the uniform component, and `expand()` returns one with the uniform component generated on the key's device. Both leave the original key unchanged, so compiled programs and CUDA Graphs bound to it stay valid:

```python
large_key = large_key.compact()   # requires a generated key with a seed
large_key = large_key.expand()    # before latency-sensitive use
```

The memory of the uniform component is released once no reference to the expanded key remains, including references held by an inventory, an Engine or a compiled function. A loaded key with a seed is compact. An Engine with `expand_keys=True` whose `keys` hold it selects its expansion, generated once and kept while the compact key is alive; a loaded key passed directly to a key-taking operation runs on the generating path. Compiled programs specialize on the resident state, so select the state before compiling the consumer that uses the keys.

## 10. Bind prepared consumers

Prepare a bootstrap from `engine.keys`, or from another set passed as `keys=`:

```python
prepared = bootstrap.prepare(engine, plan, ciphertext)
refreshed = prepared(ciphertext)
```

Material discovery records the selected keys in ordinary dictionaries beside encoded diagonals and constants. The prepared callable retains those selected references. Adding a new candidate to the set, removing one member or clearing the set leaves this callable's bindings unchanged. Prepare again when the consumer should use a different selection. In-place writes to a bound key Tensor remain visible and must preserve the prepared layout and synchronization requirements.

To release only the set's references:

```python
engine.keys.remove(compact_key)
engine.keys.clear()
```

Existing prepared users can still retain those keys. Close prepared callables after their Graph users and release other owners before expecting their live allocations to disappear.

Key-taking Eager operations such as `engine.rotate_with_key(x, key)` remain available when the key choice is already known. A compiled function's capture selects keys from `engine.keys` under the Engine's replication and generation settings; linking and loaded artifacts generate no keys.

## 11. Bind keys to compiled and loaded functions

A compiled function reads its keys from its source: keys passed as arguments, keys reachable from its closure, globals, defaults, or bound instance, and the keys that its Engine selects for Ciphertext operators and keyless operations from `engine.keys`. Each key becomes a material of the specialization, located again on every call. Replacing a key with another key object of the same role and layout, for example after rotating a key owner, rebinds it on the next call; a key of another layout prepares a new specialization. The persistent cache records key layouts, not key data, so a new process with its own keys of the same layouts reuses a cached specialization.

A key layout can be declared before the key exists:

```python
from fhelium.values import RelinearizationKey, RotationKey

declared = engine.declare_key(RotationKey, rotation_step=1)
relin = engine.declare_key(RelinearizationKey, source_basis=engine.parameters.chain[-1])
```

`declare_key(role, *, rotation_step=None, source_basis=None, digit_prime_ids=None, p_prime_ids=None)` accepts `RotationKey`, `RelinearizationKey`, and `ConjugationKey` and returns a key whose prime rows and digit partition are those that the matching `create_*_key` call produces for the same arguments, with its data on the `meta` device; it needs no secret key. `compiled.prepare(...)` and `fc.export(...)` compile without running the function and accept declared keys wherever the function reads keys. After `prepare` with declared keys, a call with generated keys of the same role and layout on the execution device reuses that specialization and binds the generated keys; a call that would run on the declared keys raises `ValueError`.

An artifact written by `fc.export` stores the role and layout of every key it reads, declared or generated, and no key data. `fc.load(path, keys=...)` binds them:

```python
loaded = fc.load("layer.fhelium", keys=[rotation_key, relinearization_key])
```

- A sequence of key objects is matched to the recorded keys by role, prime rows, digit supports, and representation; one supplied key binds every recorded symbol it matches.
- A mapping binds keys by artifact material symbol; values whose key is not a recorded symbol are matched as above.
- A compact key is expanded once on its device when the artifact records expanded keys, and the loaded function holds the expanded rows; an expanded key is bound by sharing its storage. Export requires the example calls to read declared or expanded keys.
- A recorded key without a match raises `ValueError` with the message `No supplied key matches artifact keys ...`, listing the unmatched symbols and roles.

Provision the artifact's keys with the layouts used at export: generate them from the same configuration and the layout arguments given to `declare_key` or key generation, or load the saved key values.

## 12. Assign devices, ranks and residency

For every worker, record its local operations, permitted secret material, required key values, host storage and CUDA residency windows. Typical allocations include:

- shared evaluation material for independent data-parallel workers;
- owned rotation offsets plus common keys for offset-parallel workers;
- a client or root owner retaining secrets while evaluator workers receive evaluation keys;
- reconstruction on an owner rank for limb-parallel complete-row stages.

An inventory can contain device-local alternatives. Place a key with `key.to(device)` or generate it on the target device before preparing its consumer. Engine-managed lazy replicas require `allow_automatic_key_replication=True`; account for the retained source and replicas independently.

Use the existing Residency facilities for pageable host holds, fixed-capacity pinned/CUDA windows, active leases and prefetch. Inventory membership retains key objects, while Residency controls physical materializations. A collective can create temporary peer copies even when only one rank ultimately retains a key, so include distribution peaks in capacity planning.

## 13. Verify specialist key relations

Generate a generic key switch from the intended source and destination secrets, record that relation in application metadata, and verify under the destination secret:

```python
source_secret = engine.create_secret_key()
destination_secret = engine.create_secret_key()
source_public = engine.create_public_key(source_secret)
source = engine.encrypt_message(message, source_public)
source_to_destination = engine.create_key_switch_key(
    source_secret, destination_secret
)
switched = engine.switch_key(source, source_to_destination)
decoded = engine.decrypt_message(switched, destination_secret)
```

Reversing the two secrets creates a different relation. Tensor layout does not establish its direction or parameter provenance.

Conjugation uses the corresponding automorphism key:

```python
conjugation_key = engine.create_conjugation_key(source_secret)
conjugated = engine.conjugate(source, conjugation_key)
```

Compare the decoded result with `message.conj()` under the selected packing convention. Provision these values before evaluation and retain their source relation with the application's inventory records.

## 14. Persist values and report key cost

Save individual key values with `fh.save_value` or a `ValueStore`. Stored metadata preserves the actual prime rows, digit supports and operation specialization. After loading, reconstruct the application's inventory and restore its parameter and secret-relation associations. Saving a key leaves its live placement unchanged.

To send keys or ciphertexts over a connection, encode them as bytes and check the receiver's parameters on load:

```python
payload = fh.dumps(key, parameters=client)            # records client.parameter_digest
key = fh.loads(payload, parameters=server, device="cuda:0")
```

`loads` raises `ParameterDigestMismatchError` when the payload was produced under other parameters. A client can also encrypt under its secret key with `engine.encrypt(plaintext, secret_key=secret)`; the ciphertext is transmitted as $c_0$ and a seed, about half the size of a public-key encryption, and arrives as an ordinary ciphertext.

Before writing sensitive material, verify the destination's access controls, encryption and deletion policy. Typed secret serialization requires an opt-in. Sensitivity labels classify stored data; the storage system supplies confidentiality and access control. Keep key payloads out of logs and benchmark metadata.

Report the direct-key count, rotation decomposition strategy, actual retained bytes, aggregate and maximum per-rank storage, host/CUDA placement, temporary peaks and whether generation or movement is timed. Several layouts for one step contribute separate payloads, while shared references to one Tensor do not create another allocation.

## Verify the outcome

Run the evaluator with its provisioned material and verify the required numerical accuracy under the intended secret relation. Confirm that preparation selects compatible groups on the consuming device and that repeated execution uses those bound keys. Keep key creation, loading and movement outside a steady-state timing interval unless the reported workload includes them.

## Related documentation

- [Key lifecycle](../concepts/ckks/key-lifecycle.md)
- [Key-materials tutorial](../tutorial/key-materials.md)
- [Residency lifetimes](../concepts/execution/residency-lifetimes.md)
- [Choose a multi-GPU partition](choose-multi-gpu-partition.md)
- [Deploy a compiled callable](deploy-compiled-callable.md)

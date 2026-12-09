# Evaluation keys

**Example source:** [`examples/02_eager_key_materials.py`](https://github.com/VisualDust/fhelium/blob/main/examples/02_eager_key_materials.py)

Example 02 lets a client Engine generate keys on demand, provisions a fixed set ahead of time, and evaluates on a server Engine that holds no secret key. [Manage evaluation keys](../how-to/provision-keyset.md) describes every step in detail.

```bash
python examples/02_eager_key_materials.py --device cuda:0 --rotations=1,2,4
```

## 1. Generate keys on demand

```python
client = Engine(parameters)
x = client.encrypt_message(message)
y = (x * x).roll(3)
```

The product needs a relinearization key and the roll a rotation key for step 3. Neither is in `client.keys`, so the Engine generates both from its secret key, which encryption created on the message's device, and adds them to `client.keys`. The example prints the set afterwards.

## 2. Provision a fixed set

```python
keys = client.create_keys(
    EvaluationKeyRequirements(
        rotations={step: frozenset({client.parameters.chain[-1]}) for step in (1, 2, 4)},
        relinearization=frozenset({client.parameters.chain[-1]}),
    ),
    device=device,
)
keys.add(
    client.create_rotation_key(
        1, client.secret_key, source_basis=client.parameters.chain[level], device=device
    )
)
```

The requirements map each role to the Q bases on which it is used, here the highest-level chain basis, and `create_keys` generates each key for a Q basis that contains the rows of all its use bases, here the highest-level chain basis. The second rotation key for step 1 is generated for a later chain basis and stores fewer rows. A compiled function reports the requirements of a call, with the bases of its key switches, through `compiled.required_keys(...)`.

## 3. Evaluate without the secret key

```python
server = Engine(client.parameters, keys=keys, allow_automatic_key_generation=False)
source = server.attach(client.encrypt_message(message, basis=client.parameters.chain[level]))
rotated = source.roll(1)
```

The server shares the provisioned set and generates nothing. `attach` binds the received ciphertext to the server, so its operators run there. The rotation on the later basis selects the smaller key for step 1. `server.rotation_key(5)` asks for the key of a step the set lacks and raises `KeyError` naming the step and the steps the set holds; `source.roll(5)` raises the same error.

## 4. Inspect key sizes

Evaluation keys hold several decomposition digits over the Q and P rows, so one key is usually much larger than a ciphertext. The example prints the role, step, QP rows, digit count, device and bytes of every key; plan capacity with these sizes for the actual parameter set.

::: details Source
<<< @/../examples/02_eager_key_materials.py
:::

## Related concepts and guides

- [Manage evaluation keys](../how-to/provision-keyset.md)
- [Key lifecycle](../concepts/ckks/key-lifecycle.md)
- [Persistence and artifacts](../concepts/execution/serialization-and-artifacts.md)

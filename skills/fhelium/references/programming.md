# Programming reference

## Parameters and devices

```python
import torch
import fhelium as fh
from fhelium.eager import Engine

parameters = fh.CkksParameters.parse(fh.Preset.slots8192_scale40_levels7)
engine = Engine(parameters, allow_automatic_key_generation=False)
device = torch.device("cpu")
sk = engine.create_secret_key(device=device)
pk = engine.create_public_key(sk, device=device)
```

Preset names are `slots{n}-scale{bits}-levels{L}`, with an optional `-boot{k}` suffix. For example, `fh.Preset.slots32768_scale40_levels29_boot13` has string value `slots32768-scale40-levels29-boot13`. Iterate `fh.Preset` to inspect the supported choices. Built-in presets use primes below `2^30` and int32 residues; `engine.dtype` reports the selected residue dtype.

The Engine owns parameters and resources; operations run on their operands' devices. Tensor messages retain their device unless `device=` is supplied, and factories follow PyTorch's default device. `value.to(device)` moves a value. `parameters.chain[level]` gives the basis with that many rescale transitions remaining; `engine.levels_remaining(value)` reports its level.

## Keys

```python
relin = engine.create_relinearization_key(sk, device=device)
rotation = engine.create_rotation_key(1, sk, device=device)
keys = fh.EvaluationKeySet([relin, rotation])
engine.keys.update(keys)
x = engine.encrypt_message(torch.ones(engine.num_slots), pk, device=device)
```

Operators and keyless methods select from `engine.keys`. An Engine with automatic generation enabled can create missing keys from its secret key; deployment uses `allow_automatic_key_generation=False` and supplies the required inventory. `compiled.required_keys(*args)` returns requirements that `engine.create_keys(requirements, sk, device=...)` can provision. Bootstrap key creation uses `bootstrap.create_evaluation_keys`.

A key's source prime basis, digits, auxiliary primes, role, and rotation step describe its supported layout. Default creation uses the configuration's top basis; derived layouts can reduce application-key cost. `engine.declare_key` creates a layout without numerical data for preparation/export. Calling an evaluator requires actual key data. Keys on other devices can be moved or replicated with the Engine's replication option.

## Value transitions

| Operation | Required state | Result |
| --- | --- | --- |
| `encrypt_message(m, pk, basis=B, scale=s)` | Message and key on the selected device | Coefficient-domain ciphertext on `B`, actual scale `s` (defaults from the chain) |
| Domain conversion | Supported value representation | Changes coefficient/NTT domain while retaining message scale and basis |
| `add(a,b)` / `subtract(a,b)` | Matching basis, scale, domain, and components | Same state |
| `multiply(a,b)` | NTT operands on the same basis | Three components for two-component inputs, scale `a.scale*b.scale` |
| `relinearize(c,key)` | Product components and compatible key | Two components; `rescale=True` also advances to the next basis |
| `multiply_plaintext(c,p)` | Prepared plaintext on the consuming basis | Product scale; rescale remains a separate operation |
| `rescale(c)` | A next chain basis | Level decreases by one; actual scale divides by dropped-prime product over restored-prime product |
| `mod_switch(c,basis)` | Supported target basis | Drops modulus capacity; subset transitions retain scale, restored-prime transitions follow the target scale policy |
| Rotation | A key/path for the step | Slot permutation with the same basis and scale |

Operators manage relinearization, delayed rescale, and alignment for common expressions. Direct methods expose each operation; inspect `value.prime_ids`, `value.scale`, and its domain when combining branches. `reinterpret_at_scale` changes the represented message by changing the scale label, so its use belongs in the mathematical normalization.

## Prepared linear and polynomial algorithms

```python
from fhelium.algorithms import linear, polynomial

transform = linear.LinearTransform({0: diagonal}, engine.num_slots)
linear_materials = linear.prepare(engine, x, transform, keys=engine.keys)
y = linear.apply(engine, x, prepared=linear_materials)

p = polynomial.chebyshev_fit(lambda u: u * u, 2)
plan = polynomial.plan(p)
print(plan.consumed_levels(p))
poly_materials = polynomial.prepare(engine, y, p, plan, keys=engine.keys)
z = polynomial.evaluate(engine, y, prepared=poly_materials)
```

Preparation evaluates the plan once to record its encoded constants and selected keys for the input state. Subsequent prepared calls reuse them. The fitted Chebyshev coordinate is normalized to `[-1,1]`; when fitting with `domain=(a,b)`, provide `(2*x-a-b)/(b-a)` to evaluation. [Nonlinear design](../design/nonlinear.md) explains interval and degree choices.

Periodic diagonal messages can be encoded directly with `engine.prepare_compressed_plaintext(period_values, basis=x.prime_ids, scale=plaintext_scale, device=x.device)`. Full-slot messages use `engine.encode` and the appropriate multiplication/addition preparation method. `linear.prepare` chooses compressed storage when it finds a shorter power-of-two period.

## Bootstrap

```python
from fhelium import bootstrap

engine = Engine(fh.Preset.slots32768_scale40_levels29_boot13,
                allow_automatic_key_generation=False)
sk = engine.create_secret_key(device=device)
plan = bootstrap.plan(engine)
keys = bootstrap.create_evaluation_keys(engine, plan, sk)
# sample is encrypted at plan.source_basis and the plan's input scale.
prepared = bootstrap.prepare(engine, plan, sample, keys=keys)
fresh = bootstrap.bootstrap(engine, sample, prepared=prepared)
```

The plan exposes `source_basis`, `output_basis`, `refresh_window`, and required keys. `slots=period` selects a periodic-message bootstrap; the plaintext message must have that period. [Level design](../design/levels.md) connects these calls to the application schedule.

## Batching and persistence

Leading batch axes evaluate independent ciphertexts together when their state and layout match. `fhelium.distributed` partitions work across GPUs and supplies encrypted collectives. `fh.save_value` / `fh.load_value` persist values, while `fhelium.store.ValueStore` gives named storage. `engine.attach(ciphertext)` associates loaded values with an Engine for operator syntax. See the [API map](api-map.md) for related entry points.

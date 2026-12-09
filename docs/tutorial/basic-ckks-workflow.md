# Basic CKKS workflow

**Example source:** [`examples/01_eager_basics.py`](https://github.com/VisualDust/fhelium/blob/main/examples/01_eager_basics.py)

Example 01 evaluates one function on Tensors and on Ciphertexts and compares the results, then writes a product and a rotation as individual Engine operations.

```bash
python examples/01_eager_basics.py --device cuda:0
```

## 1. Create an Engine

```python
import fhelium as fh
from fhelium.eager import Engine

engine = Engine(fh.Preset.slots32768_scale40_levels34)
```

An Engine owns a CKKS configuration and the resources it creates for each device: tables, random streams and keys. Operations run on the device of their operands. Calls that create values from Tensors keep the Tensor's device, and calls that create values from Python lists or scalars, or create keys without `device=`, use PyTorch's default device.

## 2. Evaluate one function on Tensors and Ciphertexts

```python
from fhelium.testing import compare

x = torch.randn(engine.num_slots, dtype=torch.complex128, device="cuda:0") * 0.01
y = torch.randn(engine.num_slots, dtype=torch.complex128, device="cuda:0") * 0.01
w = torch.randn(engine.num_slots, dtype=torch.complex128, device="cuda:0") * 0.01

def model(a, b):
    return ((a * b + w) * 0.5).roll(1) - a.sum()

print(compare(model, x, y, engine=engine))
```

`compare` encrypts `x` and `y`, runs `model` on the ciphertexts and on the Tensors, decrypts the encrypted result and reports its maximum error and precision bits. On ciphertexts, the operators decide where relinearization, rescaling and scale alignment happen: `a * b` leaves its product pending, `+ w` encodes `w` at the product's scale after the pending steps, and `roll` and `sum` select rotation keys from `engine.keys`, generating the missing ones from the Engine's secret key. The rules are defined in [Ciphertext operators](../concepts/ckks/ciphertext-operators.md).

## 3. Write the CKKS steps as Engine operations

```python
ct_x = engine.encrypt_message(x)
ct_y = engine.encrypt_message(y)
product = engine.relinearize(
    engine.multiply(
        engine.coefficient_domain_to_ntt_domain(ct_x),
        engine.coefficient_domain_to_ntt_domain(ct_y),
    ),
    rescale=True,
)
rotated = engine.rotate_with_key(product, engine.rotation_key(1, device="cuda:0"))
```

Each Engine method runs the step it names. `multiply` requires NTT-domain operands and returns three components at scale $\Delta^2$; `relinearize(..., rescale=True)` returns two components at level 1 with actual scale $\Delta^2/\rho_0$, where $\rho_0$ is the rescale ratio of level 0. `rotate_with_key` uses the key it receives. The returned [`Ciphertext`](../api/fhelium/values/ciphertext.md#ciphertext) values carry level, scale, prime IDs, polynomial domain, modulus basis and residue representation alongside one dense Tensor, and operators apply to them as to any other ciphertext.

## 4. Decrypt and measure the error

```python
error = (engine.decrypt_message(product) - x * y).abs().max()
```

CKKS is approximate. The error depends on scale, level, input range and the operations applied.

::: details Source

<<< @/../examples/01_eager_basics.py

:::

## Related concepts and guides

- [Ciphertext operators](../concepts/ckks/ciphertext-operators.md)
- [Write computations with Ciphertext operators](../how-to/use-ciphertext-operators.md)
- [Evaluator operation transitions](../concepts/ckks/evaluator-operation-transitions.md)
- [Manage evaluation keys](../how-to/provision-keyset.md)
- [Choose a preset and modulus chain](../how-to/choose-preset-and-level.md)

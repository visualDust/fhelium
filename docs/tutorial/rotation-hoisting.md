# Rotation hoisting

**Example source:** [`examples/05_eager_rotation_hoisting.py`](https://github.com/VisualDust/fhelium/blob/main/examples/05_eager_rotation_hoisting.py)

This example benchmarks caller-selected independent rotations against one caller-selected hoisted group over the same source and direct keys. Rotation hoisting shares decomposition and preparation derived from one ciphertext; it is a scheduling choice rather than an implementation selected invisibly by a backend.

## Rotation API

The method name identifies both cardinality and how the operation selects key material:

| Method | Rotation selector | Key ownership | Result |
| --- | --- | --- | --- |
| `rotate_by_step` | One signed step | Engine inventory | One ciphertext |
| `rotate_with_key` | One self-described key | Caller | One ciphertext |
| `rotate_many_by_steps` | Ordered signed steps | Engine inventory | Ordered ciphertexts |
| `rotate_many_with_keys` | Ordered self-described keys | Caller | Ordered ciphertexts |

The step-based methods select keys from `engine.keys`, generate direct keys when allowed, or compose a path from the keys the set holds. The key-based methods use the supplied key objects and leave `engine.keys` unchanged.

Both sequence methods accept `use_hoisting`. `True` forms one scheduled group from the direct keys in the supplied sequence. `False` executes those direct rotations independently. Eager execution preserves the caller's offsets and order; it does not search surrounding operations or regroup them.

## Run the benchmark

```bash
python examples/05_eager_rotation_hoisting.py \
  --preset slots32768-scale40-levels34 \
  --counts 4,8,16 \
  --warmup 5 \
  --runs 20
```

Start with fewer runs when checking a new environment:

```bash
python examples/05_eager_rotation_hoisting.py \
  --preset slots8192-scale40-levels7 \
  --counts 2,4 \
  --warmup 1 \
  --runs 3
```

## 1. Provision every direct key before timing

```python
for rotation_step in rotation_steps_all:
    _ = engine.rotation_key(rotation_step)
```

Lazy key creation must not appear in a rotation timing. The benchmark creates the public key and all requested rotation keys before warmup.

## 2. Compare equivalent outputs

Independent path:

```python
[
    engine.rotate_by_step(ciphertext, rotation_step)
    for rotation_step in rotation_steps
]
```

Grouped path:

```python
engine.rotate_many_by_steps(
    ciphertext,
    rotation_steps,
    use_hoisting=True,
)
```

Both request the same set of rotated ciphertexts. The sequence-form API gives the caller a way to select one hoisted group containing all direct requested steps. Passing `use_hoisting=False` selects independent execution through the same Eager API.

## Compile-time scheduling

Captured functions represent independent rotations as `fhelium_ckks.rotate` operations. Before lowering, `fc.compile` runs `fhelium-hoist-rotations`, which groups the nonzero rotations of one coefficient-domain, standard-residue ciphertext whose keys share one prime and digit layout and whose key-switch options agree into `fhelium_ckks.rotate_many` operations with `use_hoisting`. Result $i$ of such an operation equals the rotation by its step $i$ with key $i$, and the rotations of a group share one key-switch decomposition of the source:

$$
y_i = F(c_0, P(c_1), k_i;\phi_i)
\quad\longrightarrow\quad
h=P(c_1),\qquad y_i=F(c_0,h,k_i;\phi_i).
$$

Here $P$ decomposes and extends the source component into the key-switch digits, and $F$ completes each rotation using its key $k_i$ and rotation attributes $\phi_i$. A group is placed before the first use of any of its results, and the operand-free definitions of its keys move ahead of it, so other operations may appear between the original rotations.

The group size follows the pass options. With `max-group-size=0`, the default, the pass selects the size at which doubling it saves less than 5% of the per-rotation ring-row traffic: with $L$ active Q rows, $D$ active digits, and $K$ key rows, the shared part moves $F = L + 5DK$ rows and each rotation $r = 3DK + 4K + 6L$. With `memory-limit`, the size is the largest at which the live ciphertext bytes of the function, with every group placed and its ModUp and accumulator workspace, stay within the limit. `fc.compile` sets `memory-limit` to 90% of the free and reserved CUDA memory of the execution device. Grouping extends the lifetimes of the group's results until their uses.

Shared preparation can change key-switch rounding and encryption noise relative to independent rotations. The decoded rotation and value state are preserved; ciphertext residues need not be identical across those schedules. Numerical comparisons between schedules therefore use the decoded-error criterion, while comparisons of the same schedule can additionally check residues modulo Q.

## 3. What can be shared

A rotation applies a Galois automorphism and a key switch. When many rotations use the same source ciphertext, decomposition and extension work derived from that source can be prepared once and reused across direct rotation keys.

Conceptually:

```mermaid
flowchart LR
    subgraph independent["Independent"]
        x1["x"] --> prepare1["prepare(x)"] --> apply1["apply(k1)"]
        x2["x"] --> prepare2["prepare(x)"] --> apply2["apply(k2)"]
        x3["x"] --> prepare3["prepare(x)"] --> apply3["apply(k3)"]
    end
    subgraph hoisted["Hoisted"]
        xh["x"] --> prepared["prepared = prepare(x)"]
        prepared --> applyh1["apply(prepared, k1)"]
        prepared --> applyh2["apply(prepared, k2)"]
        prepared --> applyh3["apply(prepared, k3)"]
    end
```

The result still contains one ciphertext per requested step. Hoisting reduces repeated preparation; it does not remove the per-key automorphism/key-switch work or output memory. The selected groups therefore remain visible as `rotate_many` operations of the compiled function.

## 4. Benchmark without launch-order bias

The example alternates which path runs first on each measured iteration:

```python
if run_idx % 2 == 0:
    independent()
    hoisted()
else:
    hoisted()
    independent()
```

It also synchronizes CUDA around each timing interval, performs warmup, and reports mean and median. This reduces bias from asynchronous launches, one-time kernel setup, and temperature drift.

## 5. Interpret the result

The benchmark reports:

- one-by-one mean and median;
- grouped mean and median;
- speedup ratio;
- percentage mean-time saving.

Hoisting tends to become more valuable as the number of rotations from one source increases. Actual benefit depends on active RNS rows, decomposition shape, backend, GPU, key residency, and whether the surrounding algorithm can consume all produced rotations.

::: details Source
<<< @/../examples/05_eager_rotation_hoisting.py
:::

## Related concepts and guides

- [Evaluator operation transitions](../concepts/ckks/evaluator-operation-transitions.md)
- [CKKS workload cost model](../concepts/performance/cost-model.md)
- [Benchmark methodology](/benchmarks/methodology)

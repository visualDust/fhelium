# Compiled ciphertext all-reduce

**Example source:** [`examples/23_distributed_collective_ir.py`](https://github.com/VisualDust/fhelium/blob/main/examples/23_distributed_collective_ir.py)

Example 23 compiles a rank-local partial sum that ends in a ciphertext all-reduce. Rank $r$ of world size $W$ sums the rotations of one shared ciphertext by its steps $r, r + W, r + 2W, \ldots$ below $S$, then calls `dist.all_reduce_ciphertext`. Inside `fc.compile`, the all-reduce is captured as `fhelium_dist.all_reduce_add_ciphertext`, so the compiled schedule contains the rank-local arithmetic and the collective. Every rank obtains

\[
\sum_{s<S} \mathrm{roll}(x, s).
\]

## Run

```bash
python examples/23_distributed_collective_ir.py
torchrun --standalone --nproc-per-node=2 examples/23_distributed_collective_ir.py
```

`--size` sets the number of rotations $S$ (default 4), which must be at least the world size. A single process runs with world size 1 and computes every rotation locally. Under `torchrun`, each rank uses its local GPU.

## Key provisioning

```python
secret_key = engine.create_secret_key(device=device) if rank == 0 else None
steps = range(rank, args.size, world_size)
keys = {}
for step in range(1, args.size):
    key = dist.broadcast_key(
        engine.create_rotation_key(step, secret_key, device=device) if secret_key is not None else None,
        src=0,
    )
    if step in steps:
        keys[step] = key
x = dist.broadcast_ciphertext(encrypted, src=0)
```

Rank 0 holds the secret key. It creates each rotation key and broadcasts it, and only the rank whose steps include that rotation keeps it. Rank 0 also encrypts the input with its public key and broadcasts the ciphertext. The other ranks never hold the secret key, and only rank 0 decrypts the result.

## The function

```python
steps = range(rank, args.size, world_size)

def partial_sum(x):
    terms = [engine.rotate_with_key(x, keys[step]) if step else x.clone() for step in steps]
    total = terms[0]
    for term in terms[1:]:
        total = engine.add(total, term)
    dist.all_reduce_ciphertext(total, engine=engine)
    return total
```

Each rank holds rotation keys for its own nonzero steps only. The Eager all-reduce sums the component residues modulo the active Q primes and updates `total` in place, so step 0 contributes a copy of `x` rather than `x` itself.

## Captured function

With world size 1, rank 0 owns all four steps. The captured function, with types abbreviated, is:

```text
%0  = fhelium_ckks.copy %arg0
%1  = fhelium_ckks.material "rotation_key_1" : !fhelium_ckks.key<role = "rotation", ...>
%2  = fhelium_ckks.rotate %arg0, %1 {step = 1}
...
%9  = fhelium_ckks.add %8, %6
%10 = fhelium_ckks.material "group" : !fhelium_dist.group
%11 = fhelium_dist.all_reduce_add_ciphertext %9, %10
return %11
```

The process group is a material of type `!fhelium_dist.group`, bound to the group the source passes to the collective. The all-reduce result replaces `total`, as the Eager collective updates its argument, so the function returns the reduced ciphertext. With two ranks, rank 0 captures the steps 0 and 2 and rank 1 the steps 1 and 3; the two modules differ in their local arithmetic and contain the same collective, which is the condition for the ranks' compiled calls to match.

## Output

Rank 0 prints its captured function, then the world size, the number of rotations, the maximum absolute error of the decrypted compiled result against the clear sum, and its maximum difference to the decrypted Eager result. For $S = 4$:

| Launch | World size | Max abs error | Max difference to Eager |
| --- | --- | --- | --- |
| One process, CUDA | 1 | 1.154e-08 | 5.427e-09 |
| `torchrun --nproc-per-node=2`, one GPU per rank | 2 | 1.189e-08 | 3.310e-09 |
| Three processes, CPU | 3 | 1.264e-08 | 0 |

The compiled result differs from Eager where a rank owns more than one nonzero step: `fhelium-hoist-rotations` groups that rank's rotations of `x` into one `rotate_many`, which shares key-switching work among them and therefore rounds differently from separate rotations. With three ranks, each rank owns at most one nonzero step, and the results are equal. Modular addition is associative, so the reduced residues are independent of the order in which the collective combines the ranks' partial sums.

[Rank-local SPMD](../concepts/distributed/spmd-model.md) describes collectives in compiled functions, and [Communication semantics](../concepts/distributed/communication-semantics.md) the additive-partial model.

# Linear layers

## Represent the operation in its chosen layout

A diagonal map computes `y = sum_k d_k * roll(x, k)`, where `d_k` is a public slot vector. A matrix spanning several ciphertexts becomes `y_o = sum_i sum_k d[o,i,k] * roll(x_i,k)`. Convolution, pooling, masks, bias, normalization factors, and layout permutations can often be expressed in these same maps. Fold inference BatchNorm into the preceding weights and bias, and fold fixed activation units into adjacent maps to avoid separate plaintext multiplications.

`linear.LinearTransform(diagonals, slots)` describes one map. `linear.plan(transform)` chooses BSGS; `linear.DirectPlan` is useful for a small sparse offset set. The high-level algorithms supply preparation and level/scale handling. A workload with several shared input/output groups may benefit from constructing its block maps with the grouped Engine operations.

## Choose direct or baby-step/giant-step evaluation

For BSGS write each offset as `k=g*b+j`. Rotate the input for each baby step `j`, multiply by diagonals counter-rotated by `g*b`, accumulate one sum per giant group, then rotate that sum by `g*b`. For `D` dense cyclic diagonals, the rotation count is roughly `(b-1)+(ceil(D/b)-1)` for one input and output. A near-square split reduces rotations, while a larger baby set can improve reuse across many outputs at the cost of more live temporaries.

Compute each input's baby rotations once and share them across output ciphertexts and maps that consume the same input state. The BERT linear implementation shares them across all output/giant groups and performs one grouped plaintext multiply-accumulate. `engine.rotate_many_by_steps` hoists the common key-switch work; `engine.sum_plaintext_product_groups` and `engine.sum_rotated_plaintext_product_groups` expose grouped products. `engine.sum_rotations` handles sums of rotated terms.

A rescale after the grouped sum consumes one level for a standard linear stage. Rotating giant sums after that rescale uses a smaller prime basis. Choose the schedule using ciphertext count, key switches, plaintext products, workspace, and key bytes together; fewer rotations can require more resident plaintexts or intermediates.

## Prepare reusable weights

```python
from fhelium.algorithms import linear

transform = linear.LinearTransform(diagonals, engine.num_slots)
plan = linear.plan(transform)
steps = plan.required_rotation_offsets(transform)
keys = fh.EvaluationKeySet(engine.create_rotation_key(s, sk) for s in steps)
prepared = linear.prepare(engine, example, transform, plan, keys=keys)
result = linear.apply(engine, encrypted, prepared=prepared)
```

Preparation encodes diagonals and selects keys for the example's input level, scale, shape, and device. Repeated evaluation reads those materials. It evaluates the stages once during preparation, so count that work in initialization. For multiple layers of one structure, prepare each layer's weights while sharing the compiled computation through plaintext arguments.

A diagonal with period `p<S` uses only `2*p` polynomial coefficients per prime row in `CompressedPlaintext`. Period-256 weights in 32768 slots therefore use 128 times fewer payload bytes than full-slot weights. `linear.prepare` detects power-of-two periodic diagonals; direct construction can call `engine.prepare_compressed_plaintext(period_values, basis=..., scale=...)`. Prepare at the consuming basis and actual input scale.

## Choose what to store

Pre-encoded plaintexts remove encoding from inference and can be streamed from pinned host memory. Storing quantized weights and encoding their diagonals online reduces host and transfer volume, with encoding included in the inference path. Llama 3 8B prefill illustrates the latter; its decode path illustrates pre-encoding. Int8 model storage alone does not reduce the RNS plaintext payload after encoding. See [preparation and placement](resources.md).

Fixed-point integer weights offer another construction when their quantization error and accumulation range fit the application: `engine.sum_integer_scalar_products` combines groups without encoding each scalar as a full diagonal. ST-GCN combines it with masks carrying the weight scale. Evaluate the accumulated numerical error before substituting it for a diagonal map.

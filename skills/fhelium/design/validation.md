# Validation and measurement

## Separate the three computations

Use three versions of the same application: the original plaintext model, a plaintext model with the encrypted circuit's approximations and layout operations, and the decrypted encrypted result. The first comparison measures the effect of quantization, polynomial replacements, and other model changes. The second measures CKKS and implementation error. Both plaintext paths should preserve the same weights, masks, normalization units, and client completion used in the encrypted service.

A float64 polynomial reference is useful for locating arithmetic discrepancies. Compare after packing/unpacking, linear maps, nonlinearities, refreshes, and residual joins as needed to locate the first divergence. Report maximum absolute error, relative L2 error where the reference norm is meaningful, and task metrics such as top-1 accuracy or perplexity.

## Exercise the application distribution

Calibrate approximation intervals on training or designated calibration data, and evaluate them on separate held-out samples. Sample across the intended dataset with a recorded seed and sample count. Track interval excursions and the worst-output examples; averages can conceal a single channel or normalization factor outside its approximation range.

Classification compares predicted labels with task labels for all three paths. Next-token evaluation distinguishes teacher forcing from free generation: a token mismatch changes every later generated context, while teacher forcing isolates the numerical error at a fixed context. An encrypted KV cache produced by prefill and a client-encrypted reference cache are useful but different starting conditions; report the one used.

For a masked model, include full-length and padded inputs and the public metadata that selects them. Inputs should exercise the layouts and signatures the service admits, including the points where a decode cache adds another page.

## Establish cost early

Once a complete intended path runs, take a small timing and memory sample even if its numerical result still needs work. Report measured error and qualification status next to that timing so it can guide further investment. A partial layer or prefix can inform an estimate, with its scope stated. Performance comparisons presented as accepted results use numerically qualified runs.

Synthetic inputs serve a representative performance point; real-data task accuracy is a separate run. Transformer results are commonly reported for one 128-token request, where ciphertext groups and kernel batches are internal parallelism. Report a larger request batch as its own configuration, since it changes throughput and memory.

## Define the timing interval

Separate client work, material preparation, first-call compilation, steady encrypted evaluation, and client completion. Include host-to-device transfer and online encoding when the execution path performs them per request. Use `on_miss="compile"`, or wait for background compilation and confirm the resident specialization, before measuring compiled steady execution. Warm every material-address variant that the timed loop actually uses.

For CUDA wall-clock timing, synchronize before starting and after the measured work. Report the median with run count and warmup, Graph policy and observed replay/direct behavior, peak allocated memory, and peak reserved memory in separate fields. Record the CPU thread settings.

A useful result record includes model/checkpoint, input shape, packing, preset or chain, input→output level, bootstrap recovery, actual scales, active Q and key layout scope, residue dtype, secret assumptions, output errors, accuracy sample, latency, kernel count when collected, and host/device memory. Identify the full GPU model, power limit, and SM clock.

`fhelium.testing.compare` helps with operator-level Tensor references. `fh.scope` and `compiled.stats()` connect application stages to executed work. See [performance](../references/performance.md) and [troubleshooting](../references/troubleshooting.md).

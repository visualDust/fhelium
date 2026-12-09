# Nonlinear layers

## Establish the input interval

An encrypted evaluator implements a polynomial over an interval. Choose that interval from a mathematical bound, calibration on representative training data, or a combination. Record the bound's origin and any safety factor, then measure interval excursions on held-out data. Widening the interval can require a higher degree, more levels, and more bootstraps; clipping the plaintext reference changes the target function and belongs in the application definition.

Per-channel bounds avoid making every lane pay for the largest channel. For BERT's normalized FFN input, a public bound is `R_j = sqrt(767)*||gamma*w_j||_2 + |beta·w_j+b_j|`. The implementation sorts channels by radius, uses per-lane coefficients, and selects degree tiers by ciphertext. ResNet uses 1.25 times calibrated maxima; ST-GCN uses twice each channel's training-sample maximum.

## Fit and evaluate in the right coordinate

`polynomial.chebyshev_fit(f, degree, domain=(a,b))` returns Chebyshev coefficients in `u=(2*x-a-b)/(b-a)`. `polynomial.evaluate` expects that normalized coordinate. Fold normalization into the producing linear map where practical, or implement it as part of the level schedule. A `domain` on the fitted polynomial does not perform this input transform during encrypted evaluation.

Use `plan = polynomial.plan(p)` and `plan.consumed_levels(p)` to budget the actual evaluator. Polynomial degree alone does not determine its rescale count. `polynomial.prepare(engine, like, p, plan, keys=...)` encodes constants and selects keys once; subsequent `polynomial.evaluate(engine, x, prepared=prepared)` reads them. A custom plan can carry per-lane coefficient plaintexts through the same preparation interface.

## Select a construction for the function

| Function | Construction | Decision that changes cost |
| --- | --- | --- |
| ReLU | For `u=x/R`, approximate sign by a composition `p(u)` and evaluate `x*(1+p(u))/2` | Width of the excluded transition interval near zero, stage degrees, and remaining levels |
| ReLU6 | `ReLU(x)-ReLU(x-6)` | Both shifted inputs need valid bounds; two gates can share a ciphertext batch |
| GELU or SiLU | Chebyshev approximation over the channel interval | Radius and error target; group channels into degree tiers to retain shared programs |
| Softmax | Approximate row maximum, evaluate `exp(x-m)`, reduce the denominator, multiply by its reciprocal | Cost of the maximum tournament, exponent range, denominator lower bound, and public masks |
| LayerNorm | Mean and variance reductions, inverse square root of `variance+epsilon`, affine transform | Variance interval, cancellation error, reduction layout, and normalization units |
| RMSNorm | Mean-square reduction, inverse square root, gain | Interval ratio and whether the scalar factor or the wide normalized vector is refreshed |

A composite sign can reach useful accuracy with several lower-degree stages. The ResNet ReLU uses degrees 15 and 31, consuming 5+6 levels followed by one level for the positive-part product. ST-GCN adds another degree-31 stage and uses 18 levels in total. Choose the composition against the model's activation error; copying only the degree misses the input normalization and transition interval.

For softmax, `max(a,b)=(a+b+|a-b|)/2` gives a tournament built from an absolute-value polynomial. It keeps exponent arguments near a useful interval but can dominate bootstrap count. If a model admits a cheaper public centering bound, compare its wider exponent interval and error against the tournament. An exponential may use a lower-degree approximation of `exp(x/2^r)` followed by `r` squarings. Public padding/causal masks belong in the same plaintext reference, including the denominator and value masking.

For a reciprocal, an initial approximation `r` can be refined by Newton's `r <- r*(2-D*r)`. For an inverse square root, `r <- r*(3-v*r*r)/2`. These corrections converge only for suitable initial errors and consume extra levels. Llama's implementations instead fit a small polynomial correction to a normalized residual and sometimes bootstrap the initial root or paired scalar intermediates. Preserve access to the original denominator or variance at the level the correction needs.

## Validate the approximation before attributing error

Compare ordinary activations with the plaintext polynomial network, then compare that network with decryption. Report maximum absolute error and a scale-aware metric such as relative L2 error, plus task accuracy. A high-degree fit on the wrong interval can look accurate on a grid and fail in the network. When decryption misses its tolerance, locate the failing stage, interval, normalization, or CKKS transition. See [validation](validation.md).

---
title: "BERT-base (vanilla)"
editLink: false
---

::: v-pre
# BERT-base (vanilla)

BERT-base classifies one 128-token request: the client encrypts its embedded 128×768 input, and the server evaluates the encoder, pooler and classifier to return two encrypted logits.

## Model

[textattack/bert-base-uncased-SST-2](https://huggingface.co/textattack/bert-base-uncased-SST-2) (revision `95f0f6f8`), a BERT-base sentiment classifier with 12 encoder layers, hidden width 768, 12 attention heads and a 3,072-wide FFN. Chebyshev polynomials approximate softmax, LayerNorm, GELU and the pooler's tanh; softmax uses a tournament maximum. The checkpoint reaches 92.4% plaintext accuracy on the 872 SST-2 validation sentences.

## Results

Measured with FHElium 0.70.0 on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition with a 300 W power limit and 3,090 MHz maximum SM clock. Latency is the median of six Eager samples across two processes and three Compiled samples, with one warmup per process. Each process runs a single execution mode on one synthetic 128-token request.

| | Eager | Compiled |
|---|---:|---:|
| Latency | 15.82 s | 12.31 s |
| Peak allocated memory | 30.03 GB | 29.58 GB |
| Peak reserved memory | 32.11 GB | 32.41 GB |
| Maximum absolute error | 0.0021 | 0.0029 |

Errors are the maximum absolute difference between the decrypted logits and the plaintext polynomial model across the measured requests.

| Top-1 accuracy | Encrypted (Compiled) | Plaintext |
|---|---:|---:|
| 100 sampled SST-2 validation sentences | 94.0% | 94.0% |

Sentences are sampled uniformly without replacement with NumPy `default_rng(0)`. The plaintext model uses ordinary GELU, softmax, LayerNorm and tanh; its predictions match the encrypted model on all 100 sentences.

## Threat model

The server is semi-honest.

- The client tokenizes and pads the sentence to 128 positions, performs word, position and segment embedding lookup and embedding LayerNorm, and encrypts the packed, scaled embeddings in three ciphertexts.
- The server uses plaintext model weights to evaluate all 12 encoder layers, the pooler and classifier, including polynomial nonlinearities and homomorphic bootstrapping.
- The server returns one ciphertext containing two classifier outputs per packed token position. The client decrypts it and applies argmax to the two `[CLS]` logits.
- The valid-token count and `[CLS]`, `[SEP]` and padding positions are public.
- The benchmark runs both roles in one process and uses synthetic token IDs for timing.

## CKKS configuration

The `slots32768-scale40-levels29-boot13` preset uses $N=2^{16}$ and a modulus chain whose top level is 29 and bottom level is 0. Values carry a prime basis and actual scale; `engine.levels_remaining(value)` reports the level, counting further rescale transitions rather than prime rows.

| Parameter | Value |
|---|---|
| Slots | 32,768 |
| Residues | int32 |
| Configured scale | Near $2^{40}$ |
| Main secret | Uniform ternary |
| Bootstrap | `3/38`, level 0 → level 13 |
| Encapsulated intermediate-secret weight | 48 |
| Key-switch digits (`dnum`), application levels 13–0 | 1 |

The bootstrap’s key-switch digit counts at levels 29, 28, 27, 26–25, 24–20 and 19–0 are 6, 5, 4, 3, 2 and 1, respectively.

## Packing

Implemented HALO (ICCAD'26) head-wise packing: Slot $256t+\ell$ holds token $t$ and lane $\ell$.

- Residual stream and FFN hidden layer: token-major, three ciphertexts for 768 features and twelve for 3072 (hidden channels sorted by their GELU input bound).
- $Q$, $K$, $V$ and the attention output: four ciphertexts with lane $16h+u$ holding feature $64h+16c+u$ of head $h$, produced directly by the QKV map (a within-token permutation costs nothing in the diagonals).
- Scores: eight ciphertexts; lane $16h+i$ of ciphertext $a$ at token $t$ holds query $t$, key $(t+16a+i)\bmod128$. A token-cyclic key shift is a rotation by a multiple of 256.

Linear maps are BSGS sums with 256-periodic compressed diagonals: baby rotations of every input are shared by all outputs, the plaintext multiply-accumulate (`sum_plaintext_product_groups`) runs one group per (output, giant step), and the giant rotations follow the rescale.

## Nonlinear approximations

Polynomial degree and input ranges determine the levels consumed by each nonlinear function. Model preparation uses `polynomial.prepare()` to encode scalar constants and select relinearization keys. GELU supplies its per-lane coefficients through a custom blocked plan using the same preparation interface. A GELU polynomial consuming $d$ levels starts at level $2+d$ and produces level 2, reserving the final two levels for the FFN2 projection and LN2 variance. Forward evaluation reuses these prepared polynomials and the encoded basis-alignment scalars.

| Function | Method | Assumed range | Levels consumed |
|---|---|---|---|
| row maximum | tournament $\max(a,b)=\frac{a+b}2+\frac{\lvert a-b\rvert}2$, even Chebyshev $\lvert x\rvert$ of degree 128, 3 steps across ciphertexts and 4 lane steps, refresh after each step | scores $\lvert s\rvert\le40$ | 8 per step |
| exp | degree-7 Chebyshev of $e^{x/32}$ on $[-88,12.8]$ followed by 5 squarings | $s-\max\in[-80,0]$ | 9 |
| $1/D$ | degree-127 Chebyshev, one Newton step | $D\in[0.1,256]$ | 11 |
| LayerNorm $\sigma^{-1}$ | degree-63 Chebyshev, Newton steps (1 for LN1, 2 for LN2) | variance $[2^{-6},4]$ (LN1), $[0.5,2048]$ (LN2) | 9–13 |
| GELU | per hidden channel $\ell$, Chebyshev interpolant of $\mathrm{GELU}(R_\ell x)$ on $[-1,1]$ with $R_\ell=\sqrt{767}\lVert\gamma\odot w_\ell\rVert_2+\lvert\beta\cdot w_\ell+b_\ell\rvert$; per-lane coefficients as plaintext operands; degree per hidden ciphertext 127 ($R\le34$), 255 ($R\le64$), after a refresh 511 ($R\le128$) or 1023, the largest tier among the layers | deterministic channel bound | 8 (degree 127), 11 (degree 1023) |
| tanh | degree-511 Chebyshev | deterministic pooler bound rounded up to a multiple of 8 ($[-56,56]$ for the SST-2 checkpoint) | 10 |

Padded tokens (requests shorter than 128 tokens; the token count is public) receive a score offset of −80 after the score refresh, the denominator multiplies by the key mask and $V$ rows of padded tokens are zeroed. Encoded masks are cached by token count and copied into fixed prepared buffers when selecting a new request, so Compiled execution reuses the same material addresses. The full-length and padded circuits are each prepared on first use.

## Bootstrap placement

The pretrained 12-layer model uses 228 bootstraps, with 19 per encoder layer:

| Point | Ciphertexts | Bootstraps | Reason |
|---|---|---|---|
| scores after $QK^\top$ and the lane transposition | 8 | 4 | the QKV map, $QK^\top$ and the transposition masks consume levels 4→0 |
| after each maximum step | 4, 2, 1, 1, 1, 1, 1 | 8 | the degree-128 $\lvert x\rvert$ consumes 8 of the 13 levels |
| denominator $D$ | 1 | 1 | one ciphertext; the inverse needs 11 levels |
| residual $h_1$ after the output projection | 3 | 2 | the narrowest point of the attention block (3 ciphertexts) |
| LN1 $\sigma^{-1}$ and wide GELU input (last hidden ciphertext, $R$ up to 205) | 2 | 1 | form the wide input from the unrefreshed inverse, then refresh both values together; degree 1023 needs 11 levels |
| LN2 variance and output $X$ | 1 + 3 | 3 | variance side path and the next layer's input |

The LN1 calculation produces $\sigma^{-1}/2$. For the wide GELU input $g_{11}=u_{11}\sigma^{-1}+b_{11}$, the FFN forms $g_{11}/2$ from that value and the prepared FFN1 projection before refreshing. Packing $\sigma^{-1}/2$ and $g_{11}/2$ into the real and imaginary parts of one ciphertext lets a single bootstrap recover both at level 13. The residual stream is refreshed at its 3-ciphertext width; the variance and denominator side paths each occupy one ciphertext.

## Running

### Requirements

- Python 3.12–3.13 and a CUDA-enabled FHElium installation.
- NVIDIA GPU. The measured peak reserved memory is 32.41 GB in Compiled mode and 32.11 GB in Eager mode. CUDA runtime and Graph allocations need additional space.
- Host memory. The recorded peak RSS is 8.37 GB.
- Before the first Compiled run, execute `fhelium platform calibrate` after installation.

### Weights and data

The [TextAttack checkpoint and vocabulary](https://huggingface.co/textattack/bert-base-uncased-SST-2) and [GLUE SST-2 validation data](https://huggingface.co/datasets/nyu-mll/glue) download automatically on first use to `.cache/bert_base/`; no token is required.

### Install

Run from the repository root:

```bash
pip install -e bert_base
```

### Run

```bash
python -m bert_base.run --weights pretrained --execution eager --warmup 1 --repeats 3
python -m bert_base.run --weights pretrained --execution graph --warmup 1 --repeats 3
python -m bert_base.run --execution graph --accuracy 100 --seed 0
```

Measurements use one synthetic 128-token request; accuracy uses pretrained weights and samples SST-2 validation without replacement. Results go to `results/bert_base/<execution>.json` or `results/bert_base/accuracy.json`; `--output` chooses another file. Use `--count-kernels` for an extra kernel-counting forward, `--sentence` for one validation sentence, or `FHELIUM_GALLERY_CACHE` for another cache root.
:::

---
title: "Llama 3 8B (vanilla)"
editLink: false
---

::: v-pre
# Llama 3 8B (vanilla)

Llama 3 8B evaluates encrypted 128-token prefill and single-token decoding, returning two complex-packed vocabulary ciphertexts and one hidden-state mean-square ciphertext for client completion of 128,256 next-token logits. A client selects the next token from decrypted logits and sends its encrypted embedding; the server keeps the KV cache encrypted.

## Model

[meta-llama/Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) (revision `8cde5ca8`): 32 decoder layers, hidden width 4,096, 32 query heads, eight KV heads of dimension 128 and a 14,336-wide SwiGLU FFN. Chebyshev approximations implement RMSNorm, softmax and SiLU.

Linear weights use symmetric int8 quantization by output channel: $s_j=\max_i |W_{ij}|/127$ and $q_{ij}=\operatorname{round}(W_{ij}/s_j)$. Embeddings and RMSNorm gains remain floating point. On the measured request, the int8 model's logits differ from the original model by relative L2 0.0533, with the same top-1 token.

## Results

Results use FHElium 0.70.0.

### Prefill

Measured on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition at 300 W, with a maximum SM clock of 3,090 MHz. Each mode runs in its own process with one warmup; the table reports the timed request count and median latency. The performance request is one synthetic 128-token prompt. Compiled executes the prepared programs directly.

| | Eager | Compiled |
|---|---:|---:|
| Timed requests | 1 | 1 |
| Latency | 245.69 s | 132.81 s |
| Peak allocated memory | 27.72 GB | 44.42 GB |
| Peak reserved memory | 30.06 GB | 46.59 GB |
| Maximum absolute logit error | 0.09208 | 0.07943 |
| Maximum relative L2 logit error | 0.008557 | 0.009254 |
| Top-1 token matches reference | yes | yes |

Errors compare decrypted logits with the int8 model evaluated in float64 and report the maximum across the timed requests.

| Top-1 accuracy | Encrypted (Compiled) | Plaintext |
|---|---:|---:|
| Next-token top-1 on 1,016 WikiText-2 test positions | 46.36% | 46.26% |

The evaluation uses eight uniformly sampled WikiText-2-raw-v1 test passages (seed 0), each formed from public BOS and 127 consecutive test tokens. The plaintext comparison uses the same int8 weights with ordinary RMSNorm, softmax and SiLU; the maximum absolute logit error over the evaluated positions is 0.7069.

### Decode

Each mode and context runs in a separate process with one warmup; latency is the median of the timed requests. The table reports the timed request count. The 128-token measurements retain the encrypted prefill cache; the 512-token measurements use a client-encrypted reference cache for a natural-text prefix and teacher forcing. Errors and token matches include the continuation steps reported in the table against the int8 model evaluated in float64.

| | Eager, 128-token context | Compiled, 128-token context | Eager, 512-token context | Compiled, 512-token context |
|---|---:|---:|---:|---:|
| Timed requests | 1 | 1 | 1 | 1 |
| Latency per token | 30.25 s/token | 25.63 s/token | 35.99 s/token | 30.25 s/token |
| Peak allocated memory | 33.77 GB | 32.73 GB | 39.56 GB | 39.05 GB |
| Peak reserved memory | 52.91 GB | 54.27 GB | 59.64 GB | 61.98 GB |
| Maximum absolute logit error | 0.1176 | 0.09813 | 0.1168 | 0.1335 |
| Maximum relative L2 logit error | 0.01519 | 0.01127 | 0.01203 | 0.0146 |
| Matched tokens | 2/3 | 1/1 | 3/3 | 3/3 |

## Threat model

The server is semi-honest. The client tokenizes the prompt, looks up embeddings, applies the packing scales, and sends 16 ciphertexts for a 128-token prompt. The token count and initial BOS position are public.

The server evaluates the decoder with plaintext weights and returns two complex-packed vocabulary ciphertexts plus one mean-square ciphertext; the client restores the slot layout, concatenates each vocabulary ciphertext's real then imaginary slots, and retains the first 128,256 logits. The mean-square ciphertext contains all 128 token means for prefill (the client reads slot $256\cdot127$) or repeats the decode mean at hidden-feature slots (the client reads slot 0), and the client completes $z/\sqrt{ms+\epsilon}$.

For each decode step, the client looks up the selected token's embedding and sends one encrypted hidden vector. The KV cache stays encrypted on the server.

The benchmark runs both roles locally. Timing uses synthetic 128-token prompts; the 512-token decode benchmark starts from KV values computed by the plaintext reference and then encrypted.

## CKKS configuration

The `slots32768-scale40-levels29-boot13` preset uses $N=2^{16}$ and bootstrap input at level 0. A level counts the rescale transitions remaining along the modulus chain, independently of its number of active primes.

| Parameter | Value |
|---|---|
| Slots | 32,768 |
| Residues | int32 |
| Configured scale | Near $2^{40}$ |
| Main secret | Uniform ternary |
| Bootstrap | `3/38`, level 0→13 |
| Encapsulated intermediate-secret weight | 48 |
| Key-switch digits (`dnum`), application levels 13–0 | 1 |

The bootstrap’s key-switch digit counts at levels 29, 28, 27, 26–25, 24–20 and 19–0 are 6, 5, 4, 3, 2 and 1, respectively.

## Prefill packing

Prefill implements HALO (ICCAD'26) head-wise packing. With $L=8$ lanes per head and 256 lanes per token, the hidden stream occupies 16 ciphertexts, $Q$, $K$ and $V$ 16 ciphertexts each (eight complex pairs, dimensions $j$ and $j+64$ paired for RoPE), scores 16 ciphertexts and the FFN hidden layer 56.

Prefill gathers and encodes diagonal plaintexts online from int8 weight frames and per-channel scales. Encoding runs on the computation stream, while next-layer prefetch overlaps weight transfer with computation.

Int8 weights remain in pinned host memory and channel scales on the GPU. Fixed gather indices and separable row/column masks are shared by layers with the same layout. GPU gathers reconstruct period-256 complex diagonals, which enter the shared layer programs as plaintext arguments and are released after their stage. Transfer and encoding are included in inference latency.

## Decode packing

Decode uses a token-minor layout. The single decoded token's hidden vector places feature k at slot 8k; each linear map fills the 8 lanes between features with rotated copies, accumulates the BSGS products, and reduces the lanes. The FFN layout pads 14,336 features to 16,384. K/V projections retain the eight distinct KV heads and expand them with masked rotations. Gate and up share a complex projection with equal normalization. Down projections pair partial output blocks in the real and imaginary components, then split and combine them to halve the diagonal products.

Decode prepares all linear diagonals once and stores 220.12 GB of encoded plaintexts in pinned host memory. Two fixed 7.52 GB GPU buffers alternate between transfer and computation; each layer consumes views of its current buffer while the next layer is prefetched. Events prevent a buffer from being overwritten while its plaintexts are in use.

The encrypted KV cache has eight tokens per page. Token i, query head j and head coordinate k occupy page floor(i/8), slot (32k+j)8+(i mod 8). K stores real RoPE-transformed coordinates; V has the same layout. A homomorphic conversion creates these pages from prefill, and subsequent appends retain the earlier pages' layout.

## Nonlinear approximations

The client completes the final RMSNorm scaling after decryption; the server returns encrypted unnormalized logits and their hidden-state mean square.

Layer RMSNorm, softmax and SiLU use the following polynomial approximations.

| Function | Method | Assumed range |
|---|---|---|
| RMSNorm $(\overline{x^2}+\epsilon)^{-1/2}$ | degree-1023 initial value, refresh, degree-15 residual correction using the unrefreshed mean square | fixed private interval $\overline{x^2}+\epsilon\in[10^{-5},10.48576]$, ratio $2^{20}$ |
| row maximum | pairwise tournament with degree-256 absolute value and a refresh at each step | scores $\lvert s\rvert\le104$ |
| exp | degree-15 Chebyshev of $e^{x/16}$, then four squarings | $s-\max\in[-208,0]$ |
| $1/D$ | Chebyshev initial value and one Newton step using the unrefreshed denominator | prefill degree 127 on $[0.125,130]$; decode degree 255 on $[0.125,1026]$ |
| SiLU | polynomial degree chosen from the public channel radius, with an output refresh for the wider intervals | Cauchy–Schwarz bounds from the public weights |

Private residual streams use unit 1/64 and the same RMSNorm design interval across layers.

The first token is BOS. Under causal attention its hidden trajectory depends only on the weights, so the app computes it in float64 and uses a separate RMSNorm interval and stored scale for that row. BOS values remain encrypted together with private rows.

## Bootstrap placement

Decode input RMSNorm uses two bootstraps: one after the initial inverse-square-root polynomial and one on the corrected normalized vector. In the FFN, the corrected scalar factor is averaged over hidden-feature slots at level 1. Gate/up projection first consumes level 3→2 on the masked hidden input, using the scalar factor’s actual scale; multiplication by that factor consumes level 1→0, and a joint bootstrap refreshes the normalized gate and up values. This shares the second normalization refresh with the gate/up refresh. Prefill refreshes the corrected scalar factor. The residual evaluates $(wR)R$ to avoid magnifying the rounding error of the small square $R^2$. Additional refreshes occur after attention scores, the maximum tournament, denominator reduction, residual updates and wide-interval SiLU evaluation. Full-slot bootstrap raises the remaining level from 0 to 13. The measured count depends on prefill versus decode and on the public SiLU radii.

## Running

Run these commands from the repository root.

### Requirements

- GPU memory: measured peak reserved memory reaches 61.98 GB for decode and 46.59 GB for prefill across the reported 128- and 512-token configurations.
- Host memory: measured peak process RSS is 293.17 GB. Decode retains 220.12 GB of prepared plaintexts in pinned host memory; prefill encodes int8 weight frames online.
- Before the first Compiled run, execute `fhelium platform calibrate`.

### Weights and data

Accept Meta's license on the `meta-llama/Meta-Llama-3-8B` Hugging Face page. After installing the app below, log in with an account that has access and download the checkpoint and tokenizer:

```bash
hf auth login
hf download meta-llama/Meta-Llama-3-8B --revision 8cde5ca8 --include "*.safetensors" --include "*.json" --local-dir .cache/llama3_8b
```

The accuracy command downloads the WikiText-2-raw-v1 test split on first use. The 512-token decode example uses the included `llama3_8b/examples/passage.txt`.

### Install

```bash
pip install -e "llama3_8b[models]"
```

### Run

```bash
# One 128-token prefill request, measured once after one warmup.
python -m llama3_8b.run --weights pretrained --phase prefill --execution eager --warmup 1 --repeats 1
python -m llama3_8b.run --weights pretrained --phase prefill --execution compile --warmup 1 --repeats 1

# Decode with retained encrypted prefill KV.
python -m llama3_8b.run --weights pretrained --phase decode --tokens 128 --execution compile --warmup 1 --repeats 1

# Decode with a client-encrypted natural-text KV cache and teacher forcing.
python -m llama3_8b.run --weights pretrained --phase decode --tokens 512 --prompt-file llama3_8b/examples/passage.txt --teacher-forcing --execution compile --warmup 1 --repeats 1

# Eight WikiText-2 passages: 1,016 true next-token prediction positions.
python -m llama3_8b.run --weights pretrained --execution compile --accuracy 8 --seed 0
```

Results are written to `results/llama3_8b/<execution>.json`, or `accuracy.json` for accuracy; `--output` selects another path. `--accuracy N --seed S` samples N passages, each with public BOS and 127 text tokens, and compares encrypted predictions with the same int8 model using ordinary activations; `--accuracy-data` accepts a local test Parquet file. `--decode-steps` limits continuation, `--layers` selects a decoder prefix, and `FHELIUM_GALLERY_CACHE` changes the checkpoint cache root.
:::

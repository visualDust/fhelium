---
title: "Llama 3.2 1B (vanilla)"
editLink: false
---

::: v-pre
# Llama 3.2 1B (vanilla)

Llama 3.2 1B evaluates encrypted prefill and single-token decoding through all decoder layers and the vocabulary projection, returning two complex-packed vocabulary ciphertexts and one hidden-state mean-square ciphertext for client completion of 128,256 next-token logits. A client decrypts the logits, selects a token and encrypts its embedding for the next request; the server retains the KV cache as ciphertexts.

## Model

[meta-llama/Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B) (revision `4e20de36`): 16 decoder layers, hidden width 2,048, 32 query heads, eight KV heads of dimension 64 and an 8,192-wide SwiGLU FFN. Chebyshev approximations implement RMSNorm, softmax and SiLU.

Linear weights use symmetric int8 quantization by output channel: $s_j=\max_i |W_{ij}|/127$ and $q_{ij}=\operatorname{round}(W_{ij}/s_j)$. Embeddings and RMSNorm gains remain floating point. On the measured request, the int8 model's logits differ from the original model by relative L2 0.0256, with the same top-1 token.

## Results

Results use FHElium 0.70.0.

### Prefill

Measured on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition at 300 W, with a maximum SM clock of 3,090 MHz. Each mode runs in its own process with one warmup; the table reports the timed request count and median latency. The performance request is one synthetic 128-token prompt. Compiled executes the prepared programs directly.

| | Eager | Compiled |
|---|---:|---:|
| Timed requests | 1 | 1 |
| Latency | 55.21 s | 37.31 s |
| Peak allocated memory | 23.78 GB | 23.33 GB |
| Peak reserved memory | 26.11 GB | 28.63 GB |
| Maximum absolute logit error | 0.04457 | 0.02322 |
| Maximum relative L2 logit error | 0.001822 | 0.001458 |
| Top-1 token matches reference | yes | yes |

Errors compare decrypted logits with the int8 model evaluated in float64 and report the maximum across the timed requests.

| Top-1 accuracy | Encrypted (Compiled) | Plaintext |
|---|---:|---:|
| Next-token top-1 on 1,016 WikiText-2 test positions | 41.04% | 41.14% |

The evaluation uses eight uniformly sampled WikiText-2-raw-v1 test passages (seed 0), each formed from public BOS and 127 consecutive test tokens. The plaintext comparison uses the same int8 weights with ordinary RMSNorm, softmax and SiLU; the maximum absolute logit error over the evaluated positions is 0.2855.

### Decode

Each mode and context runs in a separate process with one warmup; latency is the median of the timed requests. The table reports the timed request count. The 128-token measurements retain the encrypted prefill cache; the 512-token measurements use a client-encrypted reference cache for a natural-text prefix and teacher forcing. Errors and token matches include three continuation steps against the int8 model evaluated in float64.

| | Eager, 128-token context | Compiled, 128-token context | Eager, 512-token context | Compiled, 512-token context |
|---|---:|---:|---:|---:|
| Timed requests | 1 | 1 | 1 | 1 |
| Latency per token | 12.83 s/token | 11.36 s/token | 15.40 s/token | 12.96 s/token |
| Peak allocated memory | 22.53 GB | 21.97 GB | 21.56 GB | 20.99 GB |
| Peak reserved memory | 31.34 GB | 32.95 GB | 30.71 GB | 32.33 GB |
| Maximum absolute logit error | 0.05374 | 0.04320 | 0.03727 | 0.03405 |
| Maximum relative L2 logit error | 0.004497 | 0.004374 | 0.003068 | 0.002477 |
| Matched tokens | 3/3 | 3/3 | 3/3 | 3/3 |

## Threat model

The server is semi-honest. The client tokenizes the prompt, looks up embeddings, applies the packing scales, and sends 8 ciphertexts for a 128-token prompt. The token count and initial BOS position are public.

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

Implemented HALO (ICCAD'26) head-wise packing: slot $256t+\ell$ holds token $t<128$ and lane $\ell<256$; rotations follow `torch.roll(..., shifts=k)`.

- Residual stream: token-major, 8 ciphertexts for 2048 features. FFN hidden layer: 32 ciphertexts, with channels sorted by their SiLU input bound.
- $Q$, $K$, $V$ and the attention output: head-wise, $L=8$ lanes per head and $C=8$ ciphertexts; lane $8h+u$ of ciphertext $c$ holds dimension $8c+u$ of head $h$. $K$ and $V$ repeat each KV head for its 4 query heads, which the QKV map produces directly.
- Complex pairing: every linear map emits pairs $y_1+iy_2$ through complex plaintext diagonals $d_1+id_2$, which halves plaintext products and plaintext storage. $Q$ and $K$ pair dimensions $j$ and $j+32$, so RoPE is the slot-wise product $z\,e^{i\theta_{t,j}}$, $K$ is conjugated, and $q\cdot k=\Re\sum_c z_c\bar w_c$.
- Scores: 16 ciphertexts; lane $8h+i$ of ciphertext $a$ at token $t$ holds query $t$ and key $t-8a-i$. The causal mask is folded into the transposition masks.

Linear maps use block-diagonal BSGS over within-token offsets with 256-periodic compressed diagonals and shared baby rotations. The int8 weights are dequantized and encoded into NTT plaintexts once during preparation. Prefill and decode payloads occupy 48.23 GB and 35.30 GB in one 83.53 GB pinned host arena; a decode-only run allocates 35.30 GB. Inference alternates two fixed 3.76 GB GPU buffers, prefetching the next layer while the current layer computes. The two vocabulary-projection maps use one buffer each.

## Decode packing

Decode uses a token-minor layout. The single decoded token's hidden vector places feature k at slot 16k; each linear map fills the 16 lanes between features with rotated copies, accumulates the BSGS products, and reduces the lanes. Rectangular gate/up and down maps interleave their feature blocks, reuse baby rotations, and reduce the replication lanes after BSGS accumulation. K/V projection matrices contain the eight KV heads once; masked rotations produce their four query-head replicas. Gate and up share one complex projection with equal normalization, and the down matrix restores the up scale. Real rectangular maps automatically pair partial output blocks in the real and imaginary components, then split and combine them to halve the diagonal products.

The cache uses real-coordinate pages with 16 tokens per page. For token i, query head j and head coordinate k, page floor(i/16) stores the value at slot (32k+j)16+(i mod 16). K contains its RoPE-transformed coordinates, and V uses the same layout. The prefill cache is converted homomorphically once. Appending a token writes into the current page, or adds a new page when it is full; earlier pages retain their layout.

## Nonlinear approximations

The client completes the final RMSNorm scaling after decryption; the server returns encrypted unnormalized logits and their hidden-state mean square.

Layer RMSNorm, softmax and SiLU use the following polynomial approximations.

| Function | Method | Assumed range |
|---|---|---|
| RMSNorm $(\overline{x^2}+\epsilon)^{-1/2}$ | per-token interval $[\ell_t, 2^{14}\ell_t]$; degree-127 Chebyshev initial value, one paired scalar refresh of the scaled initial value and residual $\zeta=3(4(wR)R-1)$, degree-15 correction $g(\zeta)$ | private rows $\ell_t=2^{-13}+\epsilon$; BOS centred on its known mean square |
| row maximum | tournament $\max(a,b)=\frac{a+b}2+\frac{\lvert a-b\rvert}2$ with an even degree-256 $\lvert x\rvert$, refresh after each step | scores $\lvert s\rvert\le48$ |
| exp | degree-15 Chebyshev of $e^{x/16}$, then 4 squarings | $s-\max\in[-96,0]$ |
| $1/D$ | Chebyshev initial value and one Newton step on the unrefreshed $D$; degree 127 for prefill and 255 for decode | prefill $D\in[0.125,130]$; decode $D\in[0.125,1026]$ |
| SiLU | degree selected from the public channel radius; degree 1023 for the largest channel intervals, with a normalized output refresh | covers the Cauchy–Schwarz channel bounds |

The RMS implementation selects its polynomial degree and refresh route from the interval ratio. Ratios up to $2^{14}$ use the single paired scalar refresh; wider intervals refresh the initial root before correction and refresh the final normalized decode vector. Model constants reside in `model.py`.

Private residual streams use unit 1/64, RMSNorm uses the stated fixed interval, and the SiLU radius covers the public weight bound.

The first token is BOS. Under causal attention its hidden trajectory depends only on the weights, so the app computes it in float64 and uses a separate RMSNorm interval and stored scale for that row. BOS values remain encrypted together with private rows.

## Bootstrap placement

The fixed-range int8 prefill circuit performs 752 complex-message bootstraps: 47 per decoder layer. The placements below include the additional refresh after the wider-interval SiLU output.

| Point | Ciphertexts before pairing | Bootstraps | Reason |
|---|---|---|---|
| RMSNorm 1 factor and residual $\zeta$ | 2 | 1 | refresh the paired scalar values before correction |
| scores after $QK^\top$ and the transposition | 16 | 8 | the QKV map, RoPE, $QK^\top$ and the masks consume levels 4→0 |
| after each maximum step | 8, 4, 2, 1, then 1 for each of 3 lane steps | 11 | the degree-256 $\lvert x\rvert$ consumes 9 levels |
| denominator $D$ | 1 | 1 | the inverse needs 11 levels |
| residual after the output projection, RMSNorm 2 paired scalars | 8 + 2 | 5 | the residual stream at its narrowest width |
| gate inputs to SiLU | 32 | 16 | prepare the polynomial evaluation |
| wider-interval SiLU output | selected output | 1 | restore levels before the gate/up product |
| residual after the down projection | 8 | 4 | next layer's input |

## Running

Run these commands from the repository root.

### Requirements

- GPU memory: measured peak reserved memory reaches 32.95 GB for decode and 28.63 GB for prefill across the reported 128- and 512-token configurations.
- Host memory: measured peak process RSS is 98.24 GB, including the 83.53 GB pinned plaintext arena and the plaintext reference.
- Before the first Compiled run, execute `fhelium platform calibrate`.

### Weights and data

Accept Meta's license on the `meta-llama/Llama-3.2-1B` Hugging Face page. After installing the app below, log in with an account that has access and download the checkpoint and tokenizer:

```bash
hf auth login
hf download meta-llama/Llama-3.2-1B --revision 4e20de36 --include "*.safetensors" --include "*.json" --local-dir .cache/llama32_1b
```

The accuracy command downloads the WikiText-2-raw-v1 test split on first use. The 512-token decode example uses the included `llama32_1b/examples/passage.txt`.

### Install

```bash
pip install -e "llama32_1b[models]"
```

### Run

```bash
# One 128-token prefill request, measured once after one warmup.
python -m llama32_1b.run --weights pretrained --phase prefill --execution eager --warmup 1 --repeats 1
python -m llama32_1b.run --weights pretrained --phase prefill --execution compile --warmup 1 --repeats 1

# Decode with retained encrypted prefill KV.
python -m llama32_1b.run --weights pretrained --phase decode --tokens 128 --execution compile --warmup 1 --repeats 1

# Decode with a client-encrypted natural-text KV cache and teacher forcing.
python -m llama32_1b.run --weights pretrained --phase decode --tokens 512 --prompt-file llama32_1b/examples/passage.txt --teacher-forcing --execution compile --warmup 1 --repeats 1

# Eight WikiText-2 passages: 1,016 true next-token prediction positions.
python -m llama32_1b.run --weights pretrained --execution compile --accuracy 8 --seed 0
```

Results are written to `results/llama32_1b/<execution>.json`, or `accuracy.json` for accuracy; `--output` selects another path. `--accuracy N --seed S` samples N passages, each with public BOS and 127 text tokens, and compares encrypted predictions with the same int8 model using ordinary activations; `--accuracy-data` accepts a local test Parquet file. `--decode-steps` limits continuation, `--layers` selects a decoder prefix, and `FHELIUM_GALLERY_CACHE` changes the checkpoint cache root.
:::

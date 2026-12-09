---
title: "ST-GCN (vanilla)"
editLink: false
---

::: v-pre
# ST-GCN (vanilla)

ST-GCN classifies one encrypted NTU RGB+D skeleton sequence containing 300 frames, 25 joints and two persons. The server evaluates all ten spatial-temporal blocks and returns 60 action logits packed into one ciphertext.

## Model

This application implements **Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition** (Yan, Xiong and Lin, AAAI 2018), using the authors' [yysijie/st-gcn repository](https://github.com/yysijie/st-gcn) and its official NTU RGB+D cross-view checkpoint, `st_gcn.ntu-xview.pt`, from the [model folder linked by the authors](https://drive.google.com/drive/folders/1IYKoSrjeI3yYJ9bO0_z_eDo92i7ob_aF). The pretrained weight tensors are preserved; batch normalization and activation normalization factors are folded into the encrypted linear maps.

The network retains the original spatial adjacency partitions, learned edge importance, input batch normalization, residual connections, nine-tap temporal convolutions and 60-class classifier. Its block widths are 64, 64, 64, 64, 128, 128, 128, 256, 256 and 256. Blocks 5 and 8 use temporal stride two, producing 150 and 75 frames, and learned residual projections. The first block has no residual. Composite sign polynomials replace the 20 ReLUs.

Evaluation uses the authors' [preprocessed NTU RGB+D archive](https://drive.google.com/file/d/103NOL9YYZSW1hLoWmYnv5Fs8mK-Ij7qb/view), preserving the original camera-space coordinates and 300-frame preprocessing. The authors report 88.8% top-1 accuracy for this checkpoint on the complete cross-view test set.

## Results

Measured with FHElium 0.70.0 on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition at 300 W, with a maximum SM clock of 3090 MHz. Each execution mode runs in its own process; latency is one measured request after one warmup. The input is the real NTU cross-view sequence `S011C001P019R001A005` (class index 4). Compiled uses CUDA Graph replay.

| | Eager | Compiled |
|---|---:|---:|
| Latency | 32.97 s | 29.99 s |
| Peak allocated memory | 24.28 GB | 26.74 GB |
| Peak reserved memory | 25.43 GB | 27.46 GB |
| Maximum absolute error | 0.07351 | 0.04315 |

Errors compare decrypted logits with the plaintext polynomial model. On this sequence, the polynomial and original ReLU logits differ by at most 0.1571; all three models predict class index 4.

| Top-1 accuracy | Encrypted (Compiled) | Plaintext |
|---|---:|---:|
| 50 sampled NTU X-View validation sequences | 86.0% | 84.0% |

The same 50 sequences are sampled uniformly without replacement from the 18,932 cross-view test sequences using NumPy `default_rng(20261208)`. Plaintext uses the original checkpoint with ordinary ReLU in float64; encrypted evaluation uses CUDA Graph replay and is separate from latency measurement.

Across these 50 encrypted requests, all logits are finite. The maximum absolute logit error against the plaintext polynomial model is 0.29136; the median per-request maximum error is 0.05062.

## Threat model

The server is semi-honest.

- **Client:** start with the preprocessed camera-space skeleton, permute frames and joints, and pack its three coordinate channels into two ciphertexts. Send both ciphertexts to the server. The fixed 300-frame, 25-joint, two-person input shape is public.
- **Server:** keep the model weights in plaintext and evaluate input batch normalization, all ten graph-temporal blocks, polynomial ReLUs, bootstrapping, global average pooling and the classifier on ciphertexts.
- **Client:** receive one ciphertext, decrypt its real slots 0 through 59 as the class logits, and select the action with `argmax`.

The benchmark runs both roles and the plaintext references in one local process; latency measures the encrypted forward pass.

## CKKS configuration

The application constructs a 35-level chain with 19 application levels and the 16 transitions used by the bootstrap. Ciphertexts carry their prime basis and actual scale. `CkksParameters` supplies the default `ModulusChain`. Level $\ell$ is the number of remaining rescales along this chain; rescaling decreases the level, and level zero is the chain bottom.

| Parameter | Value |
|---|---|
| Ring dimension | 65,536 |
| Complex slots | 32,768 |
| Residues | int32 |
| Application scales | Near $2^{30}$; level 1 uses $2^{39.970707}$ |
| Bootstrap input scale | $2^{30}$ |
| Bootstrap output scale | $2^{29.967486}$ |
| Classifier output scale | $2^{36}$ |
| Main secret | Uniform ternary |
| Bootstrap profile | Real-message `3/38` |
| Bootstrap level transition | 0→19 |
| Recovered application levels | 19 |
| Encapsulated intermediate-secret weight | 48 |
| Active Q at level 0 | $786433\cdot2752513$, or 40.977282 bits |
| Active Q at level 19 | 22 primes, or 630.581057 bits |
| Total prime-pool bit length | 1,747 bits, within the configured 128-bit uniform-ternary bound |

Evaluation keys use the parameter set's source-basis auxiliary-prime selection. The bootstrap covers all 32,768 slots, which contain different feature channels.

## Packing

The packing was designed for this app by the coding agent. Feature ciphertexts hold 2, 4 and 8 channels at 300, 150 and 75 frames, respectively. Each channel uses a plane of 16,384, 8,192 or 4,096 slots. A plane contains two persons with 25 joints each, so 30,000 of the 32,768 slots carry features at every stage. The three input coordinate channels occupy two ciphertexts.

For channel lane $\ell$, frame $f$, person $m$ and joint $v$, the slot is $\ell P+50\pi_b(f)+25m+p(v)$, where $P$ is the channel-plane size and $p$ embeds each skeleton edge at joint offset ±1 or ±2. The frame permutation is $\pi_b(f)=\lfloor f/2^b\rfloor+75\operatorname{reverse}_b(f\bmod2^b)$, with $b=2,1,0$ as the temporal resolution decreases. The identity $\pi_b(2f)=\pi_{b-1}(f)$ places stride-two outputs into half of each source plane. Temporal convolution masks combine this compaction with channel reassignment into the newly available planes, using one rescale.

Channel mixing partitions each weight matrix by its source and destination channel lanes. Hoisted rotations align source slots, plaintext masks aggregate the graph or temporal offsets, and `Engine.sum_integer_scalar_products` combines ciphertext groups with fixed-point weights. The weight scale is folded into the masks. Batch normalization, residual projections and per-channel activation ranges are folded into these maps. Pooling reduces each channel plane before the classifier combines its channel groups. The classifier folds activation ranges and the pooling divisor into its fixed weights and quantizes them during preparation. It combines all eight channel lanes before a shared slot-selection plaintext and one rescale; six rotate-and-add stages pack the 60 logits into slots 0 through 59 of one ciphertext. The classifier bias is prepared in the same slots.

## Nonlinear approximations

For each channel, a calibrated bound $R_c$ defines $u=z/R_c$. ReLU is approximated by $R_c\,u\,h(u)$, where $h$ is a three-stage composite sign approximation with degrees 15, 31 and 31 and fitting separation $\epsilon=1/256$. The final stage includes the affine conversion from sign to the positive-part gate. `sign.json` stores the Chebyshev coefficients, generated by the same near-minimax construction used in the CNN gallery.

Bounds in `ranges.json` are twice the maximum absolute pre-ReLU activation of each channel over 1,024 official cross-view training samples selected without replacement using NumPy `default_rng(1)`. The source and rule are recorded in `reference.py` and the range file. `--ranges` accepts replacement calibration data. The normalization factors are incorporated into adjacent linear maps, leaving the pretrained parameters unchanged.

## Bootstrap placement

Every graph convolution and every temporal convolution with its residual consumes one level, from level 1 to level 0. Each activation follows this schedule:

| Operation | Level transition |
|---|---|
| Bootstrap | 0→19 |
| Degree-15 sign stage | 19→14 |
| Degree-31 sign stage | 14→8 |
| Final degree-31 sign stage | 8→2 |
| Positive-part product | 2→1 |

The network has 20 activation sites containing 704 ciphertexts in total and performs 704 individual bootstraps. Block outputs occupy 32 ciphertexts; the first activation in each channel-expanding block occupies 64. The classifier produces logits at level 0. Each activation reuses the scalar bootstrap and polynomial programs while processing its ciphertext batch sequentially to bound workspace memory.

## Running

### Requirements

- Python 3.12 or 3.13 and a CUDA-enabled FHElium installation.
- GPU memory: 27.46 GB measured peak reserved in Compiled mode, versus 25.43 GB in Eager.
- Host memory: 9.79 GB measured peak RSS in Compiled validation, versus 2.15 GB in Eager.
- Platform calibration: after installation, run `fhelium platform calibrate` on the target machine before the first Compiled request.

### Weights and data

The official `st_gcn.ntu-xview.pt` checkpoint is downloaded automatically on first use from the [authors' model folder](https://drive.google.com/drive/folders/1IYKoSrjeI3yYJ9bO0_z_eDo92i7ob_aF). It is cached at `.cache/stgcn_ntu/st_gcn.ntu-xview.pt`. Set `FHELIUM_GALLERY_CACHE` to choose a different cache root.

Use the [authors' preprocessed NTU RGB+D archive](https://drive.google.com/file/d/103NOL9YYZSW1hLoWmYnv5Fs8mK-Ij7qb/view). NTU RGB+D requires an approved academic research request and acceptance of [ROSE Lab's release agreement](https://rose1.ntu.edu.sg/dataset/actionRecognition/). The public archive download needs no access token. Run these commands from the gallery repository root to extract the cross-view validation data and labels:

```bash
mkdir -p data
curl -L --fail 'https://drive.usercontent.google.com/download?id=103NOL9YYZSW1hLoWmYnv5Fs8mK-Ij7qb&export=download&confirm=t' -o data/st-gcn-processed-data.zip
unzip data/st-gcn-processed-data.zip 'data/NTU-RGB-D/xview/val_data.npy' 'data/NTU-RGB-D/xview/val_label.pkl'
```

### Install

From the gallery repository root:

```bash
pip install -e stgcn_ntu
```

### Run

Measure one sequence in Eager mode and with Compiled CUDA Graph replay:

```bash
python -m stgcn_ntu.run --data data/NTU-RGB-D/xview/val_data.npy --sample 0 --execution eager --warmup 1 --repeats 1
python -m stgcn_ntu.run --data data/NTU-RGB-D/xview/val_data.npy --sample 0 --execution graph --warmup 1 --repeats 1
```

Reproduce the paired plaintext and encrypted accuracy evaluation:

```bash
python -m stgcn_ntu.run --data data/NTU-RGB-D/xview/val_data.npy --labels data/NTU-RGB-D/xview/val_label.pkl --accuracy 50 --seed 20261208 --execution graph
```

Timing records are written to `results/stgcn_ntu/<execution>.json`; accuracy records go to `results/stgcn_ntu/accuracy-<execution>.json`. Use `--output` to choose a result file, `--device` to select a GPU, and `--sample` to choose the timed sequence. `--warmup` and `--repeats` control timing, while `--accuracy` and `--seed` control the paired validation sample.
:::

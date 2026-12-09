---
title: "ResNet-20 (vanilla)"
editLink: false
---

::: v-pre
# ResNet-20 (vanilla)

ResNet-20 classifies one 32×32 CIFAR-10 image: the server evaluates the encrypted image through the complete network and returns ten encrypted logits.

## Model

ResNet-20 for CIFAR-10 from [chenyaofo/pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models) (`cifar10_resnet20`). It has a convolutional stem, nine residual blocks with 16, 32 and 64 channels, global average pooling and a classifier. Batch normalization is folded into the convolutions, and composite sign polynomials replace ReLU. On the 10,000-image CIFAR-10 test set, the polynomial model reaches 92.48% top-1 accuracy; the original ReLU model reaches 92.60%.

## Results

Measured with FHElium 0.70.0 on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition at 300 W. Each mode runs in its own process after one warmup. Eager latency is one measured request; Compiled latency is the median of three requests.

| | Eager | Compiled |
|---|---:|---:|
| Latency | 593.0 ms | 532.8 ms |
| Peak allocated memory | 9.70 GB | 9.75 GB |
| Peak reserved memory | 10.09 GB | 10.05 GB |
| Maximum absolute error on the timed image | 0.000488 | 0.000652 |

Errors compare decrypted logits with the plaintext polynomial model over the timed repeats.

| Top-1 accuracy | Encrypted (Compiled) | Plaintext |
|---|---:|---:|
| 1,000 sampled CIFAR-10 test images | 92.3% | 92.2% |

Images are sampled uniformly without replacement from the 10,000-image test set with seed 20261208. The plaintext model is the pretrained network with ordinary ReLU.

## Threat model

The server is semi-honest.

- The client normalizes a 32×32 RGB image, packs its channels, and sends one ciphertext.
- The server holds plaintext model weights and evaluates the complete network on ciphertexts, including polynomial ReLUs, 19 bootstraps, pooling, and the classifier.
- The server returns one ciphertext containing ten logits. The client decrypts them and takes argmax.

The benchmark runs client and server roles in one process and times the encrypted forward pass.

## CKKS configuration

The parameter set uses $N=2^{16}$ and a chain of 29 rescale transitions. Its thirteen application levels use scales near $2^{35}$; the sixteen bootstrap rescale ratios are retained from `slots32768-scale40-levels29-boot13`. Its bases are $B_\ell=\mathrm{chain}[\ell]$, where level $\ell$ counts the remaining rescale transitions. Level 0 is the chain bottom and level 29 the top. Ciphertexts carry their prime basis and actual scale.

| Parameter | Value |
|---|---|
| Slots | 32,768 |
| Residues | int32 |
| Application scale | $2^{34.78}$–$2^{35.20}$ |
| Level-0 scale | $2^{35}$ |
| Level-0 modulus | Approximately $2^{44.57}$, two Q primes |
| Q rows at level 13 | 17 |
| Q rows at level 1 | 3 |
| Main secret | Uniform ternary |
| Bootstrap | `3/38`, 0→13 remaining levels |
| Encapsulated intermediate-secret weight | 48 |
| Key-switch digits (`dnum`), application levels 13–0 | 1 |

The bootstrap’s key-switch digit counts at levels 28–29, 27, 25–26, 20–24 and 0–19 are 5, 4, 3, 2 and 1, respectively. Auxiliary primes are selected from pool primes outside the source and next bases; application key layouts use one digit. The prime pool has 1,677 bits in total.

## Packing

Implemented the unbatched version of Fenc2 (ISCA'26) packing: one ciphertext holds each activation in a multiplexed CHW layout on a 32×32 physical plane. Channel gaps are 1, 2 and 4 in the three stages; their slot periods are 16384, 8192 and 4096. The input image has period 4096. Stride-two convolutions change the channel gap while preserving the physical plane.

Convolutions use generalized plaintext diagonals with baby-step/giant-step rotations. Pooling reduces spatial positions, and the classifier writes the ten logits to slots 0–9. Repeated blocks share compiled programs and pass their weights as arguments.

## Nonlinear approximations

Each ReLU uses degree-15 and degree-31 sign polynomials followed by a ciphertext product. The input bound is 1.25 times the corresponding training-set maximum.

| Stage | Remaining levels | Levels consumed |
|---|---|---|
| Degree-15 sign polynomial | 13→8 | 5 |
| Degree-31 sign polynomial | 8→2 | 6 |
| Positive-part product | 2→1 | 1 |

## Bootstrap placement

The network performs 19 sparse-slot refreshes, one before each ReLU. Each refresh maps $B_0$ to $B_{13}$, recovering 13 rescale levels.

- First convolution: 1→0 remaining levels; refresh: 0→13; ReLU: 13→1.
- Second convolution: 1→0 remaining levels; the shortcut is projected or modulus-switched to $B_0$ before addition, followed by the same refresh and ReLU sequence.
- Sparse bootstrap periods are 16,384, 8,192 and 4,096 slots in the three stages.

## Running

### Requirements

- CUDA GPU. Measured peak reserved memory is 10.05 GB (10.00 GB in Eager and 10.05 GB in Compiled).
- Host memory: recorded main-process peak RSS is 3.06 GB.
- Before the first Compiled run, calibrate the target GPU with `fhelium platform calibrate --devices 0`.

### Weights and data

The pretrained `cifar10_resnet20` checkpoint from [pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models) and the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) download automatically on first use. They are stored in `.cache/resnet20_cifar10/`. No access token is required.

### Install

From the repository root:

```bash
pip install -e resnet20_cifar10
```

### Run

```bash
python -m resnet20_cifar10.run --weights pretrained --execution eager --warmup 1 --repeats 1
python -m resnet20_cifar10.run --weights pretrained --execution graph --warmup 1 --repeats 3
python -m resnet20_cifar10.run --weights pretrained --execution graph --accuracy 1000 --seed 20261208
```

JSON results are written to `results/resnet20_cifar10/<execution>.json`; use `--output` to choose another path. `--image` selects the timing input, while `--accuracy N --seed S` samples N images from the full test set and reports encrypted and ordinary-ReLU plaintext accuracy. Use `--device` to select the GPU, `--count-kernels` to count one extra forward, and `FHELIUM_GALLERY_CACHE` to change the cache root.
:::

---
title: "MobileNetV2 (vanilla)"
editLink: false
---

::: v-pre
# MobileNetV2 (vanilla)

MobileNetV2 classifies one 224×224 ImageNet image: the client encrypts a space-to-depth representation, and the server evaluates the complete network to return 1,000 encrypted logits.

## Model

MobileNetV2 (width multiplier 1.0) with the torchvision weights [`MobileNet_V2_Weights.IMAGENET1K_V1`](https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html). It has a convolutional stem, 17 inverted-residual blocks, a final 1×1 convolution, global average pooling and a classifier. Batch normalization is folded, and a polynomial replaces each ReLU6. On the first 1,000 images of the validation shard, the checkpoint reaches 72.3% top-1 accuracy and the polynomial model 68.1%.

## Results

Measured with FHElium 0.70.0 on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition at 300 W. Each mode runs in its own process; latency is one measured request after one warmup.

| | Eager | Compiled |
|---|---:|---:|
| Latency | 12.17 s | 11.64 s |
| Peak allocated memory | 28.27 GB | 31.97 GB |
| Peak reserved memory | 98.67 GB | 58.77 GB |
| Maximum absolute error on the timed image | 0.005226 | 0.004753 |

Errors compare decrypted logits with the plaintext polynomial model.

| Top-1 accuracy | Encrypted (Compiled) | Plaintext |
|---|---:|---:|
| 100 sampled ImageNet validation images | 70.0% | 75.0% |

Images are sampled uniformly without replacement from the complete 50,000-image validation set with seed 20261208. The plaintext model uses the same pretrained weights with ordinary ReLU6.

## Threat model

The server is semi-honest.

- The client resizes and center-crops an RGB image to 224×224, normalizes it, and performs the 2×2 space-to-depth rearrangement. It packs the resulting 12×112×112 tensor into six ciphertexts and sends them to the server.
- The server holds plaintext model weights and evaluates the complete network on ciphertexts, including polynomial ReLU6, 277 bootstraps, pooling, and the classifier.
- The server returns one ciphertext containing 1,000 logits. The client decrypts them and takes argmax.

The benchmark runs client and server roles in one process and times the encrypted forward pass.

## CKKS configuration

The `slots32768-scale40-levels29-boot13` preset uses $N=2^{16}$ and a chain of 29 rescale transitions. Its bases are $B_\ell=\mathrm{chain}[\ell]$, where level $\ell$ counts the remaining rescale transitions. Level 0 is the chain bottom and level 29 the top. Ciphertexts carry their prime basis and actual scale.

| Parameter | Value |
|---|---|
| Slots | 32,768 |
| Residues | int32 |
| Configured scale | Near $2^{40}$ |
| Main secret | Uniform ternary |
| Bootstrap | `3/38`, 0→13 remaining levels |
| Encapsulated intermediate-secret weight | 48 |
| Key-switch digits (`dnum`), application levels 13–0 | 1 |

The bootstrap’s key-switch digit counts at levels 29, 28, 27, 25–26, 20–24 and 0–19 are 6, 5, 4, 3, 2 and 1, respectively.

## Packing

Implemented the unbatched version of Fenc2 (ISCA'26) packing. The 2×2 space-to-depth input (12 channels at 112×112) turns the stride-2 stem into a stride-1 3×3 convolution. Every activation uses a multiplexed CHW layout on a 112×112 physical plane with two planes per ciphertext (period 32768): gap $g=112/H$ (1, 2, 4, 8, 16 at 112, 56, 28, 14, 7) and $2g^2$ channels per ciphertext. The 96×112×112 expansion of block 1 occupies 48 ciphertexts. Depthwise convolutions are maps with 9 offsets per ciphertext (a stride-2 depthwise convolution writes the gap-doubled layout); pointwise convolutions are block maps over all input/output ciphertext pairs.

Convolution maps stream prepared plaintexts from pinned host memory and execute directly from compiled programs. Activation and bootstrap programs use CUDA Graph replay.

## Nonlinear approximations

$\mathrm{ReLU6}(z)=\mathrm{ReLU}(z)-\mathrm{ReLU}(z-6)$. The producing convolution emits $u=z/R$ with the design-time bound $R=1.25\max(\lvert z\rvert,\lvert z-6\rvert)$ over the training shards, and the two ReLUs of all ciphertexts of a layer are evaluated as one batch with a composite sign polynomial. Every ReLU6 uses sign stages of degrees (15, 31), $\epsilon=1/64$, 12 rescale levels, except the one after the last convolution, which uses (15, 15), $\epsilon=0.026$, 11 rescale levels, leaving two levels for the gather and the classifier.

Bounds use 13,074 training images from the ImageNet shards `train-00000`, `train-00100` and `train-00200`.

## Bootstrap placement

Each image uses 277 real-message refreshes: 249 before expansion/depthwise ReLU6 operations and 28 on block outputs. The block-output refreshes act on narrow tensors of 1–8 ciphertexts.

In remaining rescale levels, the repeating sequence is refresh (0→13), ReLU6 (13→1), depthwise convolution (1→0), refresh, ReLU6, projection and residual addition (0), then a block-output refresh before the next expansion.

## Running

### Requirements

- CUDA GPU. Measured peak reserved memory is 98.67 GB in Eager and 58.77 GB in Compiled.
- Host memory: recorded main-process peak RSS is 71.26 GB. Convolution plaintexts are streamed from pinned host memory.
- Before the first Compiled run, calibrate the target GPU with `fhelium platform calibrate --devices 0`.

### Weights and data

The torchvision `IMAGENET1K_V1` checkpoint downloads automatically on first use to `.cache/mobilenetv2_imagenet/mobilenet_v2-b0353104.pth`.

ImageNet comes from [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k). Accept the repository's access conditions and use a Hugging Face token authorized for the dataset. After installing the app, authenticate and download the fourteen validation shards:

```bash
hf auth login
hf download ILSVRC/imagenet-1k --repo-type dataset --include "data/validation-*.parquet" --local-dir .cache/mobilenetv2_imagenet/imagenet
```

The app reads Parquet files from `.cache/mobilenetv2_imagenet/imagenet/data/`; set `FHELIUM_GALLERY_IMAGENET` to use another directory. Missing shards can also be read on demand with the same authentication. Sampling uses original image bytes from all 50,000 validation images.

### Install

From the repository root:

```bash
pip install -e "mobilenetv2_imagenet[vision]"
```

### Run

```bash
python -m mobilenetv2_imagenet.run --weights pretrained --execution eager --warmup 1 --repeats 1
python -m mobilenetv2_imagenet.run --weights pretrained --execution graph --warmup 1 --repeats 1
python -m mobilenetv2_imagenet.run --weights pretrained --execution graph --accuracy 100 --seed 20261208
```

JSON results are written to `results/mobilenetv2_imagenet/<execution>.json`; use `--output` to choose another path. `--image` selects the timing input, while `--accuracy N --seed S` samples N validation images and reports encrypted and ordinary-ReLU6 plaintext accuracy. Use `--device` to select the GPU, `--count-kernels` to count one extra forward, and `FHELIUM_GALLERY_CACHE` to change the cache root.
:::

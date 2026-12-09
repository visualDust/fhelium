# Application studies

These applications illustrate different solutions to the same design decisions. Their source and READMEs contain the runnable configurations and measurements; choose the relevant mechanism before copying a whole configuration.

## BERT-base

[BERT source](https://github.com/550W-HOST/fhelium-vanilla-apps/tree/main/bert_base) classifies a 128-token embedded request with 12 encoder layers. Its residual stream uses three ciphertexts for width 768 and its FFN twelve for width 3072, with 256 feature lanes per token. HALO (ICCAD'26) head-wise packing is produced directly by QKV diagonals. BSGS shares baby rotations across output groups and uses period-256 compressed plaintexts.

The main decisions concern softmax's maximum tournament, deterministic GELU channel bounds, and refresh placement on narrow residual/scalar paths. GELU channels are sorted into degree tiers, with the largest tier for each ciphertext shared across layers so the layers reuse attention and FFN programs. Token masks use fixed material buffers to reuse CUDA Graphs. This is a useful example when designing head layouts, per-lane polynomial coefficients, or a small classification output.

## Llama 3.2 1B

[Llama 3.2 source](https://github.com/550W-HOST/fhelium-vanilla-apps/tree/main/llama32_1b) covers 16-layer prefill and single-token decode with an encrypted KV cache. The width-2048 prefill residual uses eight ciphertexts; decode places hidden feature `k` at slot `16*k` and uses spare lanes during matrix multiplication. Complex pairing combines linear outputs and gives RoPE a slot-wise complex multiplication. The vocabulary head returns two complex-packed ciphertexts plus mean square for client completion of the final normalization.

The app pre-encodes linear maps, keeps them in pinned host memory, and alternates fixed GPU buffers. Its RMSNorm uses interval-dependent inverse-square-root approximation and a paired scalar refresh; SiLU degree follows channel bounds. Read this example for the interaction between replicated decode packing, cache pages, complex arithmetic, and streamed prepared weights.

## Llama 3 8B

[Llama 3 source](https://github.com/550W-HOST/fhelium-vanilla-apps/tree/main/llama3_8b) extends the same service to 32 layers and hidden width 4096. Prefill uses sixteen residual ciphertexts; single-token decode uses stride-8 hidden coordinates and eight-token KV pages. Its width-14336 FFN is padded to 16384 for decode, with rectangular maps combining partial output blocks.

The larger material footprint motivates different preparation choices by phase. Prefill transfers int8 weights and reconstructs period-256 diagonals online, including encoding in inference latency; decode stores prepared plaintexts on the host and alternates fixed GPU buffers. The wider RMSNorm interval also changes its initial polynomial and refresh route. This case shows why a larger model can require a different storage and numerical plan even when its layers share the same algebra.

## ResNet-20 on CIFAR-10

[ResNet source](https://github.com/550W-HOST/fhelium-vanilla-apps/tree/main/resnet20_cifar10) evaluates a 32×32 image through the complete network in one activation ciphertext. Fenc2 (ISCA'26) multiplexed packing keeps a 32×32 physical plane while channel gaps increase with stride. Its periodic messages permit sparse-slot bootstrap at periods 16384, 8192, and 4096. BatchNorm, activation normalization, and layout changes are folded into diagonal convolution maps.

The repeating level schedule is convolution `1→0`, refresh `0→13`, and composite-sign ReLU `13→1`. Application scales near `2^35` are derived while retaining the bootstrap segment. This compact case is useful for understanding how convolution layout, calibrated ReLU bounds, and a custom application scale work together.

## MobileNetV2 on ImageNet

[MobileNetV2 source](https://github.com/550W-HOST/fhelium-vanilla-apps/tree/main/mobilenetv2_imagenet) starts with a client-side 2×2 space-to-depth rearrangement and six input ciphertexts. Multiplexed planes accommodate changing spatial resolution, while the wide early expansion reaches 48 ciphertexts. Depthwise maps use spatial offsets; pointwise maps mix ciphertext groups. Prepared convolution plaintexts stream from host memory, with direct compiled maps and Graph-replayed activation/bootstrap programs.

ReLU6 is two shifted composite-sign ReLUs evaluated as a batch. The final activation uses a shorter composition to leave levels for gather and classification. Block-output refreshes act on narrow tensors before the next expansion. This example highlights that a small plaintext model can have a large encrypted activation/material footprint, and that approximation error and encrypted arithmetic error need separate evaluation.

## ST-GCN on NTU RGB+D

[ST-GCN source](https://github.com/550W-HOST/fhelium-vanilla-apps/tree/main/stgcn_ntu) maps 300 frames, 25 joints, two persons, and three coordinates into two input ciphertexts. Joint ordering gives graph edges short offsets; a frame permutation makes stride-two temporal outputs compact into half the plane. Feature ciphertexts hold two, four, then eight channels as frame count decreases. Temporal masks combine downsampling and channel reassignment, while fixed-point channel products use `sum_integer_scalar_products`.

Per-channel calibration bounds feed a three-stage sign approximation of degrees 15, 31, and 31. The resulting 18-level ReLU motivates a custom chain with 19 recovered application levels, roughly `2^30` application scale, and a `0→19` bootstrap. Reused scalar bootstrap/polynomial programs process ciphertext batches sequentially to bound workspace. This case is useful for structured non-image data, downsampling-aware packing, and trading scale and recovered levels against refresh cost.

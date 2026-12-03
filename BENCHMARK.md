# Benchmarks

Current, reproducible benchmark results for the inference engine. This file keeps
the **current prefill attention setup** and direct comparisons that matter for it.
Older milestones, ablations, and historical runs remain in
[`HISTORY_BENCHMARK.md`](HISTORY_BENCHMARK.md) and the
[InferenceEngineLogs benchmark archive](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/).

## Current scope

- **Default prefill path**: `flash` (fused GQA FlashAttention; WMMA FP16 path with `--attention-format f16` on supported shapes).
- **New opt-in prefill path**: `flash-v2` (query-tiled FlashAttention-2-style FP16 causal prefill for V100, head dim 64/128).
- **Direct prefill alternatives compared here**: CUTLASS FMHA and split-KV prefill (as measured in the same isolated benchmark).
- **Decode attention**: Flash-style online-softmax decode with auto/baseline/split-kv; FP16 D=64 uses the optimized v2 decode kernel and adaptive split-KV scheduling.
- **Not in this file**: older custom-vs-cuBLAS prefill milestones, earlier split-KV decode bring-up, and earlier FlashAttention/CUTLASS bring-up logs. See [`HISTORY_BENCHMARK.md`](HISTORY_BENCHMARK.md).

## Measurement protocol

- Report per-case and per-prompt results; do not substitute suite averages.
- Use identical tokens/weights for A/B comparisons and synchronize before timing.
- Isolated attention uses median of 3 timed iterations over 5 alternating-order samples.
- Full-model context A/B uses `--bench-prefill --bench-repeat 3 --max-tokens 1`; value reported is median synchronized prefill.
- Prompt suite uses `--max-tokens 48` with `--decode-attention baseline`; compare token IDs/logits and record divergences.
- Record hardware, driver/CUDA, model/config, command, and raw log path.

## Query-tiled FlashAttention-2 prefill (2026-12-03)

`--prefill-attention flash-v2` selects an in-repo FlashAttention-2-style FP16
causal prefill kernel for V100. Each CTA packs 64 `(query position, query
head)` rows; four warps own 16 rows each. Q and the FP32 output accumulator
stay in registers across the key loop, 32-key K/V tiles are staged in separate
shared buffers, and the online softmax is warp-local with XOR shuffles and two
block barriers per tile. There is no block-wide softmax barrier and no
shared-memory output round trip. The kernel is instantiated for head dimensions
64 and 128; other dimensions fall back to the fused GQA kernel. It requires
`--attention-format f16`; `flash-vs-v2` and `v2-vs-cutlass` provide A/B output;
`all` includes the new path. The existing `flash` path remains the default.

The isolated benchmark calls the public
`AttentionKernel::forward_prefill_f16` path, so it includes Q/output FP16 casts,
output allocation, launch, and synchronization. Each sample is the median of
3 timed iterations; 5 alternating-order samples are taken per backend. The
full-model tables use `--bench-prefill --bench-repeat 3 --max-tokens 1` and
report the median synchronized prefill. The prompt tables use
`--max-tokens 48` with `--decode-attention baseline`. All runs used a Tesla
V100-SXM2-32GB GPU 1, CUDA 12.4, driver 550.144.03, and FP16 attention/cache.

### Isolated attention benchmark

Milliseconds per single attention layer. `Flash/V2` is fused GQA Flash divided
by the new kernel. The last column is FlashV2's maximum absolute output
difference from Flash.

| Head shape | Context | Flash | FlashV2 | Flash/V2 | Split-KV | CUTLASS FMHA | V2 max diff vs Flash |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5B (14/2, D=64) | 512 | 0.4324 | 0.1407 | 3.07x | 0.8562 | 0.0937 | 1.526e-5 |
| 0.5B (14/2, D=64) | 1,024 | 1.2209 | 0.2457 | 4.97x | 3.5010 | 0.2114 | 1.526e-5 |
| 0.5B (14/2, D=64) | 2,048 | 3.7952 | 0.6619 | 5.73x | 12.4754 | 0.5577 | 1.526e-5 |
| 0.5B (14/2, D=64) | 4,096 | 12.9099 | 1.8897 | 6.83x | 47.3656 | 1.9728 | 1.526e-5 |
| 0.5B (14/2, D=64) | 8,192 | 48.8000 | 6.1851 | 7.89x | 193.3682 | 7.1415 | 1.526e-5 |
| 1.5B/3B (12/2, D=128) | 512 | 0.4547 | 0.2019 | 2.25x | 0.8472 | 0.1262 | 3.815e-6 |
| 1.5B/3B (12/2, D=128) | 1,024 | 1.2036 | 0.5205 | 2.31x | 3.1477 | 0.3075 | 3.815e-6 |
| 1.5B/3B (12/2, D=128) | 2,048 | 4.0599 | 1.2400 | 3.27x | 12.1797 | 1.0310 | 3.815e-6 |
| 1.5B/3B (12/2, D=128) | 4,096 | 14.8432 | 3.3114 | 4.48x | 47.2428 | 3.6856 | 3.815e-6 |
| 1.5B/3B (12/2, D=128) | 8,192 | 56.7578 | 11.0599 | 5.13x | 185.9948 | 17.0546 | 3.815e-6 |
| 7B (28/4, D=128) | 512 | 0.7210 | 0.4502 | 1.60x | 1.9275 | 0.2410 | 1.526e-5 |
| 7B (28/4, D=128) | 1,024 | 2.2402 | 0.9290 | 2.41x | 7.1215 | 0.6603 | 1.526e-5 |
| 7B (28/4, D=128) | 2,048 | 7.8384 | 2.4241 | 3.23x | 27.9143 | 2.3576 | 1.526e-5 |
| 7B (28/4, D=128) | 4,096 | 29.0394 | 7.2366 | 4.01x | 108.5192 | 9.0467 | 1.526e-5 |
| 7B (28/4, D=128) | 8,192 | 111.6031 | 24.6870 | 4.52x | 427.2061 | 39.2633 | 1.526e-5 |
| 14B (40/8, D=128) | 512 | 1.3023 | 0.6324 | 2.06x | 2.8152 | 0.4508 | 6.104e-5 |
| 14B (40/8, D=128) | 1,024 | 4.0771 | 1.3016 | 3.13x | 10.1529 | 0.9086 | 6.104e-5 |
| 14B (40/8, D=128) | 2,048 | 14.9074 | 3.3614 | 4.43x | 39.6537 | 3.2458 | 6.104e-5 |
| 14B (40/8, D=128) | 4,096 | 56.7386 | 10.2247 | 5.55x | 155.3477 | 13.0546 | 6.104e-5 |
| 14B (40/8, D=128) | 8,192 | 221.4072 | 34.8935 | 6.35x | 614.0424 | 57.0065 | 6.104e-5 |

FlashV2 is 1.60–7.89x faster than the existing fused GQA kernel. Split-KV is
0.25–0.54x of Flash and is not competitive for prefill. CUTLASS FMHA is faster
through 2K because its one-CTA-per-32-query-token grid has more parallelism at
short contexts; FlashV2 is faster at 4K and 8K, where its 64-row CTA and K/V
reuse win. The largest output difference from Flash is 6.104e-5.

### Full-model context benchmark

End-to-end GEMM-plus-attention prefill, not isolated attention. The three
contexts around 2K cross the KV-cache growth boundary. All generated token IDs
matched and all logits were finite.

| Model / weights / linear | Context | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B / F32 / custom | 2,047 | 426.80ms | 355.17ms | 1.20x | 1.348e-2 | identical (1/1) |
| Qwen2.5-0.5B / F32 / custom | 2,048 | 426.59ms | 355.83ms | 1.20x | 2.072e-2 | identical (1/1) |
| Qwen2.5-0.5B / F32 / custom | 2,049 | 428.53ms | 359.79ms | 1.19x | 2.432e-2 | identical (1/1) |
| Qwen2.5-0.5B / F32 / custom | 4,096 | 946.14ms | 681.59ms | 1.39x | 1.561e-2 | identical (1/1) |
| Qwen2.5-0.5B / F32 / custom | 8,192 | 2.45s | 1.42s | 1.72x | 2.233e-2 | identical (1/1) |
| Qwen2.5-1.5B / FP16 / custom | 1,024 | 666.41ms | 646.72ms | 1.03x | 8.874e-3 | identical (1/1) |
| Qwen2.5-1.5B / FP16 / custom | 2,048 | 1.31s | 1.23s | 1.06x | 8.961e-3 | identical (1/1) |
| Qwen2.5-1.5B / FP16 / custom | 4,096 | 2.72s | 2.40s | 1.13x | 1.495e-2 | identical (1/1) |
| Qwen2.5-1.5B / FP16 / custom | 8,192 | 6.03s | 4.74s | 1.27x | 1.025e-2 | identical (1/1) |
| Qwen2.5-1.5B / FP16 / cuBLAS | 1,024 | 97.05ms | 77.59ms | 1.25x | 1.782e-2 | identical (1/1) |
| Qwen2.5-1.5B / FP16 / cuBLAS | 4,096 | 628.57ms | 307.19ms | 2.05x | 1.554e-2 | identical (1/1) |
| Qwen2.5-1.5B / FP16 / cuBLAS | 8,192 | 2.01s | 724.95ms | 2.77x | 1.070e-2 | identical (1/1) |
| Qwen2.5-3B / FP16 / cuBLAS | 1,024 | 156.25ms | 132.01ms | 1.18x | 3.331e-2 | identical (1/1) |
| Qwen2.5-3B / FP16 / cuBLAS | 4,096 | 938.81ms | 556.94ms | 1.69x | 1.820e-1 | identical (1/1) |
| Qwen2.5-3B / FP16 / cuBLAS | 8,192 | 2.83s | 1.29s | 2.19x | 1.773e-2 | identical (1/1) |
| Qwen2.5-7B / FP16 / cuBLAS | 1,024 | 272.39ms | 234.58ms | 1.16x | 3.540e-2 | identical (1/1) |
| Qwen2.5-7B / FP16 / cuBLAS | 4,096 | 1.59s | 999.57ms | 1.60x | 2.721e-2 | identical (1/1) |
| Qwen2.5-7B / FP16 / cuBLAS | 8,192 | 4.72s | 2.27s | 2.08x | 1.430e-2 | identical (1/1) |
| Qwen2.5-14B / INT8 / custom | 1,024 | 6.09s | 5.95s | 1.02x | 1.511e-2 | identical (1/1) |
| Qwen2.5-14B / INT8 / custom | 4,096 | 24.88s | 22.65s | 1.10x | 7.913e-2 | identical (1/1) |
| Qwen2.5-14B / INT8 / custom | 8,192 | 54.34s | 45.43s | 1.20x | 3.698e-2 | identical (1/1) |

The 3B/4,096 max logit difference of 0.182 is the largest in the table. It is
not a V2-only divergence: a direct 3B/4,096 comparison measured 0.156 between
FlashV2 and CUTLASS FMHA and 0.117 between Flash and CUTLASS, with the same
generated token in all cases. The difference is FP16 logit-level rounding
spread, not a non-finite or correctness failure.

A direct 1.5B cuBLAS FlashV2-vs-CUTLASS context run gives:

| Context | FlashV2 | CUTLASS FMHA | FlashV2/CUTLASS | Max logit diff | Token agreement |
|---:|---:|---:|---:|---:|---|
| 1,024 | 80.01ms | 72.25ms | 1.11x | 1.835e-2 | identical (1/1) |
| 4,096 | 308.89ms | 320.77ms | 0.96x | 2.637e-2 | identical (1/1) |
| 8,192 | 723.55ms | 880.71ms | 0.82x | 1.877e-2 | identical (1/1) |

The end-to-end savings also match the isolated per-layer savings times the
layer count, which checks that the isolated benchmark measures the same work
the model runs:

| Model | Layers | 8K isolated Flash / V2 | Per-layer saving | Predicted full-model saving | Observed full-model saving |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 24 | 48.80 / 6.19 ms | 42.62 ms | 1.023 s | 1.03 s |
| Qwen2.5-1.5B | 28 | 56.76 / 11.06 ms | 45.70 ms | 1.280 s | 1.29 s (custom); 1.285 s (cuBLAS) |
| Qwen2.5-3B | 36 | 56.76 / 11.06 ms | 45.70 ms | 1.645 s | 1.54 s |
| Qwen2.5-7B | 28 | 111.60 / 24.69 ms | 86.91 ms | 2.434 s | 2.45 s |
| Qwen2.5-14B | 48 | 221.41 / 34.89 ms | 186.51 ms | 8.953 s | 8.91 s |

### Full `BASE_PROMPTS.txt` suites

Every prompt ran with `--max-tokens 48` and `--decode-attention baseline`.
All logits were finite, and 107/108 token-ID comparisons were identical. The
only divergence was Qwen2.5-3B prompt 4 on cuBLAS at token 42; the same prompt
matched with custom linear, and a V2-vs-CUTLASS run on cuBLAS diverged at the
same token. The per-prompt tables below are one run per prompt, not repeated
microbenchmarks.

#### Qwen2.5-0.5B, F32 weights, custom linear

| Prompt | Input tokens | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| 1 - Tiny context | 33 | 51.55ms | 49.49ms | 1.04x | 9.918e-3 | identical (13/13) |
| 2 - Short context | 45 | 47.17ms | 47.73ms | 0.99x | 8.995e-3 | identical (35/35) |
| 3 - Medium context | 154 | 57.76ms | 57.19ms | 1.01x | 1.215e-2 | identical (36/36) |
| 4 - Long context | 321 | 77.12ms | 74.80ms | 1.03x | 1.119e-2 | identical (22/22) |
| 5 - Long context with repeated structure | 282 | 72.90ms | 71.19ms | 1.02x | 2.667e-2 | identical (33/33) |
| 6 - Multi-step arithmetic | 56 | 47.58ms | 47.68ms | 1.00x | 1.430e-2 | identical (48/48) |
| 7 - Compare totals | 73 | 51.01ms | 51.04ms | 1.00x | 1.022e-2 | identical (48/48) |
| 8 - Exact format | 73 | 50.87ms | 51.02ms | 1.00x | 1.524e-2 | identical (24/24) |
| 9 - Time extraction | 78 | 50.94ms | 50.91ms | 1.00x | 1.285e-2 | identical (37/37) |
| 10 - Approximately 1K-token context | 1006 | 190.70ms | 170.36ms | 1.12x | 2.013e-2 | identical (1/1) |
| 11 - Approximately 4K-token context | 4036 | 934.06ms | 676.33ms | 1.38x | 3.437e-2 | identical (1/1) |
| 12 - Approximately 8K-token context | 8076 | 2.40s | 1.41s | 1.71x | 8.281e-3 | identical (2/2) |

#### Qwen2.5-0.5B, FP16 weights, cuBLAS linear

| Prompt | Input tokens | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| 1 - Tiny context | 33 | 8.47ms | 8.75ms | 0.97x | 2.068e-2 | identical (13/13) |
| 2 - Short context | 45 | 8.53ms | 8.27ms | 1.03x | 3.715e-2 | identical (35/35) |
| 3 - Medium context | 154 | 11.64ms | 11.28ms | 1.03x | 1.413e-2 | identical (36/36) |
| 4 - Long context | 321 | 17.29ms | 14.39ms | 1.20x | 1.898e-2 | identical (22/22) |
| 5 - Long context with repeated structure | 282 | 16.54ms | 13.65ms | 1.21x | 2.284e-2 | identical (33/33) |
| 6 - Multi-step arithmetic | 56 | 8.25ms | 8.37ms | 0.99x | 1.871e-2 | identical (48/48) |
| 7 - Compare totals | 73 | 10.26ms | 10.34ms | 0.99x | 2.038e-2 | identical (48/48) |
| 8 - Exact format | 73 | 10.28ms | 10.45ms | 0.98x | 3.027e-2 | identical (24/24) |
| 9 - Time extraction | 78 | 10.36ms | 10.43ms | 0.99x | 1.924e-2 | identical (37/37) |
| 10 - Approximately 1K-token context | 1006 | 49.59ms | 28.76ms | 1.72x | 4.530e-2 | identical (1/1) |
| 11 - Approximately 4K-token context | 4036 | 382.96ms | 129.33ms | 2.96x | 3.391e-2 | identical (1/1) |
| 12 - Approximately 8K-token context | 8076 | 1.30s | 301.62ms | 4.31x | 1.279e-1 | identical (2/2) |

#### Qwen2.5-1.5B, FP16 weights, custom linear

| Prompt | Input tokens | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| 1 - Tiny context | 33 | 106.59ms | 107.95ms | 0.99x | 1.047e-2 | identical (13/13) |
| 2 - Short context | 45 | 108.76ms | 110.14ms | 0.99x | 1.238e-2 | identical (31/31) |
| 3 - Medium context | 154 | 155.14ms | 155.76ms | 1.00x | 1.048e-2 | identical (42/42) |
| 4 - Long context | 321 | 250.64ms | 249.35ms | 1.01x | 1.134e-2 | identical (25/25) |
| 5 - Long context with repeated structure | 282 | 223.68ms | 222.97ms | 1.00x | 1.019e-2 | identical (21/21) |
| 6 - Multi-step arithmetic | 56 | 109.49ms | 110.97ms | 0.99x | 1.617e-2 | identical (48/48) |
| 7 - Compare totals | 73 | 120.33ms | 120.36ms | 1.00x | 1.177e-2 | identical (48/48) |
| 8 - Exact format | 73 | 119.58ms | 120.32ms | 0.99x | 1.711e-2 | identical (24/24) |
| 9 - Time extraction | 78 | 119.74ms | 121.07ms | 0.99x | 8.094e-3 | identical (34/34) |
| 10 - Approximately 1K-token context | 1006 | 665.39ms | 644.64ms | 1.03x | 1.954e-2 | identical (12/12) |
| 11 - Approximately 4K-token context | 4036 | 2.69s | 2.38s | 1.13x | 2.919e-2 | identical (2/2) |
| 12 - Approximately 8K-token context | 8076 | 5.95s | 4.70s | 1.26x | 2.452e-2 | identical (48/48) |

#### Qwen2.5-1.5B, FP16 weights, cuBLAS linear

| Prompt | Input tokens | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| 1 - Tiny context | 33 | 16.10ms | 16.52ms | 0.97x | 1.494e-2 | identical (13/13) |
| 2 - Short context | 45 | 14.61ms | 15.33ms | 0.95x | 1.599e-2 | identical (31/31) |
| 3 - Medium context | 154 | 24.54ms | 24.68ms | 0.99x | 1.351e-2 | identical (42/42) |
| 4 - Long context | 321 | 34.02ms | 32.42ms | 1.05x | 1.535e-2 | identical (25/25) |
| 5 - Long context with repeated structure | 282 | 32.38ms | 30.91ms | 1.05x | 2.505e-2 | identical (21/21) |
| 6 - Multi-step arithmetic | 56 | 14.84ms | 15.79ms | 0.94x | 2.060e-2 | identical (48/48) |
| 7 - Compare totals | 73 | 17.78ms | 19.58ms | 0.91x | 1.176e-2 | identical (48/48) |
| 8 - Exact format | 73 | 17.43ms | 18.62ms | 0.94x | 2.321e-2 | identical (24/24) |
| 9 - Time extraction | 78 | 17.58ms | 18.94ms | 0.93x | 1.451e-2 | identical (34/34) |
| 10 - Approximately 1K-token context | 1006 | 96.72ms | 77.11ms | 1.25x | 1.098e-1 | identical (12/12) |
| 11 - Approximately 4K-token context | 4036 | 620.37ms | 305.42ms | 2.03x | 3.442e-2 | identical (2/2) |
| 12 - Approximately 8K-token context | 8076 | 1.96s | 722.14ms | 2.71x | 3.142e-2 | identical (48/48) |

#### Qwen2.5-3B, FP16 weights, custom linear

| Prompt | Input tokens | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| 1 - Tiny context | 33 | 190.35ms | 190.09ms | 1.00x | 2.100e-2 | identical (11/11) |
| 2 - Short context | 45 | 193.22ms | 195.17ms | 0.99x | 1.369e-2 | identical (40/40) |
| 3 - Medium context | 154 | 254.55ms | 255.69ms | 1.00x | 1.182e-2 | identical (48/48) |
| 4 - Long context | 321 | 481.89ms | 479.27ms | 1.01x | 1.439e-2 | identical (47/47) |
| 5 - Long context with repeated structure | 282 | 405.90ms | 404.63ms | 1.00x | 2.609e-2 | identical (46/46) |
| 6 - Multi-step arithmetic | 56 | 194.30ms | 196.13ms | 0.99x | 2.849e-2 | identical (48/48) |
| 7 - Compare totals | 73 | 225.06ms | 225.76ms | 1.00x | 1.886e-2 | identical (48/48) |
| 8 - Exact format | 73 | 224.76ms | 224.50ms | 1.00x | 3.596e-2 | identical (16/16) |
| 9 - Time extraction | 78 | 225.54ms | 225.79ms | 1.00x | 2.198e-2 | identical (47/47) |
| 10 - Approximately 1K-token context | 1006 | 1.35s | 1.33s | 1.02x | 1.462e-2 | identical (1/1) |
| 11 - Approximately 4K-token context | 4036 | 5.19s | 4.82s | 1.08x | 4.320e-2 | identical (1/1) |
| 12 - Approximately 8K-token context | 8076 | 11.06s | 9.57s | 1.16x | 4.137e-2 | identical (1/1) |

#### Qwen2.5-3B, FP16 weights, cuBLAS linear

| Prompt | Input tokens | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| 1 - Tiny context | 33 | 22.70ms | 24.35ms | 0.93x | 2.685e-2 | identical (11/11) |
| 2 - Short context | 45 | 23.74ms | 25.10ms | 0.95x | 2.314e-2 | identical (40/40) |
| 3 - Medium context | 154 | 39.08ms | 39.63ms | 0.99x | 2.056e-2 | identical (48/48) |
| 4 - Long context | 321 | 54.07ms | 51.45ms | 1.05x | 1.950e-2 | diverge at token 42 |
| 5 - Long context with repeated structure | 282 | 51.94ms | 50.79ms | 1.02x | 3.042e-2 | identical (46/46) |
| 6 - Multi-step arithmetic | 56 | 24.57ms | 25.32ms | 0.97x | 4.010e-2 | identical (48/48) |
| 7 - Compare totals | 73 | 30.26ms | 31.81ms | 0.95x | 1.985e-2 | identical (48/48) |
| 8 - Exact format | 73 | 30.26ms | 31.97ms | 0.95x | 6.117e-2 | identical (16/16) |
| 9 - Time extraction | 78 | 30.54ms | 32.35ms | 0.94x | 1.881e-2 | identical (47/47) |
| 10 - Approximately 1K-token context | 1006 | 154.82ms | 131.62ms | 1.18x | 4.549e-2 | identical (1/1) |
| 11 - Approximately 4K-token context | 4036 | 925.00ms | 549.97ms | 1.68x | 5.648e-2 | identical (1/1) |
| 12 - Approximately 8K-token context | 8076 | 2.76s | 1.28s | 2.16x | 5.208e-2 | identical (1/1) |

#### Qwen2.5-7B, FP16 weights, custom linear

| Prompt | Input tokens | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| 1 - Tiny context | 33 | 311.32ms | 313.49ms | 0.99x | 1.523e-2 | identical (9/9) |
| 2 - Short context | 45 | 324.71ms | 326.76ms | 0.99x | 1.636e-2 | identical (32/32) |
| 3 - Medium context | 154 | 544.05ms | 539.49ms | 1.01x | 1.695e-2 | identical (30/30) |
| 4 - Long context | 321 | 1.10s | 1.10s | 1.00x | 8.857e-3 | identical (29/29) |
| 5 - Long context with repeated structure | 282 | 956.67ms | 951.83ms | 1.01x | 4.264e-2 | identical (21/21) |
| 6 - Multi-step arithmetic | 56 | 327.57ms | 331.39ms | 0.99x | 1.709e-2 | identical (43/43) |
| 7 - Compare totals | 73 | 415.61ms | 416.75ms | 1.00x | 9.353e-3 | identical (17/17) |
| 8 - Exact format | 73 | 415.58ms | 416.79ms | 1.00x | 1.278e-2 | identical (16/16) |
| 9 - Time extraction | 78 | 416.31ms | 417.48ms | 1.00x | 1.569e-2 | identical (42/42) |
| 10 - Approximately 1K-token context | 1006 | 2.87s | 2.83s | 1.01x | 3.406e-2 | identical (1/1) |
| 11 - Approximately 4K-token context | 4036 | 11.70s | 11.10s | 1.05x | 1.504e-2 | identical (48/48) |
| 12 - Approximately 8K-token context | 8076 | 24.84s | 22.46s | 1.11x | 3.610e-2 | identical (48/48) |

#### Qwen2.5-7B, FP16 weights, cuBLAS linear

| Prompt | Input tokens | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| 1 - Tiny context | 33 | 44.70ms | 40.43ms | 1.11x | 1.836e-2 | identical (9/9) |
| 2 - Short context | 45 | 39.43ms | 40.58ms | 0.97x | 1.356e-2 | identical (32/32) |
| 3 - Medium context | 154 | 76.14ms | 75.97ms | 1.00x | 1.617e-2 | identical (30/30) |
| 4 - Long context | 321 | 97.94ms | 93.38ms | 1.05x | 4.276e-2 | identical (29/29) |
| 5 - Long context with repeated structure | 282 | 95.23ms | 92.15ms | 1.03x | 4.790e-2 | identical (21/21) |
| 6 - Multi-step arithmetic | 56 | 41.35ms | 41.45ms | 1.00x | 2.980e-2 | identical (43/43) |
| 7 - Compare totals | 73 | 55.16ms | 56.21ms | 0.98x | 2.049e-2 | identical (17/17) |
| 8 - Exact format | 73 | 55.23ms | 55.99ms | 0.99x | 1.721e-2 | identical (16/16) |
| 9 - Time extraction | 78 | 55.35ms | 56.37ms | 0.98x | 2.998e-2 | identical (42/42) |
| 10 - Approximately 1K-token context | 1006 | 268.74ms | 236.22ms | 1.14x | 4.264e-2 | identical (1/1) |
| 11 - Approximately 4K-token context | 4036 | 1.56s | 975.87ms | 1.60x | 3.134e-2 | identical (48/48) |
| 12 - Approximately 8K-token context | 8076 | 4.63s | 2.26s | 2.05x | 2.605e-2 | identical (48/48) |

#### Qwen2.5-14B, INT8 weights, custom linear

| Prompt | Input tokens | Flash | FlashV2 | Flash/V2 | Max logit diff | Token agreement |
|---|---:|---:|---:|---:|---:|---|
| 1 - Tiny context | 33 | 487.19ms | 489.11ms | 1.00x | 7.337e-3 | identical (13/13) |
| 2 - Short context | 45 | 488.91ms | 491.08ms | 1.00x | 7.391e-3 | identical (32/32) |
| 3 - Medium context | 154 | 1.09s | 1.09s | 1.00x | 1.037e-2 | identical (48/48) |
| 4 - Long context | 321 | 2.04s | 2.03s | 1.01x | 8.694e-3 | identical (48/48) |
| 5 - Long context with repeated structure | 282 | 1.90s | 1.89s | 1.01x | 7.824e-3 | identical (22/22) |
| 6 - Multi-step arithmetic | 56 | 494.34ms | 496.11ms | 1.00x | 1.503e-2 | identical (48/48) |
| 7 - Compare totals | 73 | 747.66ms | 750.97ms | 1.00x | 1.406e-2 | identical (36/36) |
| 8 - Exact format | 73 | 751.41ms | 751.11ms | 1.00x | 1.643e-2 | identical (20/20) |
| 9 - Time extraction | 78 | 750.10ms | 753.17ms | 1.00x | 6.289e-2 | identical (14/14) |
| 10 - Approximately 1K-token context | 1006 | 6.08s | 5.94s | 1.02x | 2.605e-2 | identical (1/1) |
| 11 - Approximately 4K-token context | 4036 | 24.71s | 22.54s | 1.10x | 7.152e-3 | identical (48/48) |
| 12 - Approximately 8K-token context | 8076 | 53.68s | 45.01s | 1.19x | 1.188e-1 | identical (6/6) |

### Reproduce

```bash
cargo build --release
cargo test --all-targets

# CPU-reference boundary check (requires a CUDA device)
target/release/examples/attention_prefill_edge_check 1

# Isolated attention, 1.5B/3B head shape
target/release/examples/attention_prefill_bench 1 3 12 2 128 \
  512,1024,2048,4096,8192

# Full-model context A/B
target/release/Engine --gpu 1 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --linear cublas --weight-format f16 --attention-format f16 \
  --prefill-attention flash-vs-v2 --decode-attention baseline \
  --benchmark-contexts 1024,4096,8192 --bench-prefill \
  --bench-repeat 3 --max-tokens 1

# Full prompt suite A/B
target/release/Engine --gpu 1 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --linear cublas --weight-format f16 --attention-format f16 \
  --prefill-attention flash-vs-v2 --decode-attention baseline \
  --max-tokens 48
```

Use `--prefill-attention v2-vs-cutlass` for the direct CUTLASS comparison.
The backend is opt-in and the existing `flash` path remains the default; the
measured crossover on these shapes is between 2K and 4K, and FlashV2 is the
faster choice at 4K–8K. Raw logs are in
[`benchmark-results/flash-v2-prefill-2026-12-03`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/flash-v2-prefill-2026-12-03).

## Current decode attention (2026-12-03)

FP16 decode uses Flash-style online softmax. `--decode-attention auto` selects
split-KV for `seq_len >= 2048`. The D=64 FP16 path uses an optimized 128-thread
decode kernel with register-resident FP32 output, vectorized K/V tile loads, and
fewer barriers; split-KV uses adaptive chunk sizing targeting ~80 V100 SMs.
D=128 keeps the old baseline kernel for occupancy but uses adaptive split-KV
chunking.

Isolated FP16 decode microbench, median of 5 samples x 20 iterations, Tesla
V100-SXM2-32GB GPU 1:

| Shape | Seq | Old baseline | New baseline | Old split-KV | New split-KV | New/old split-KV |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B (14/2, D=64) | 1024 | 0.1258ms | 0.1098ms | 0.1317ms | 0.0477ms | 2.76x |
| 0.5B (14/2, D=64) | 4096 | 0.4577ms | 0.3919ms | 0.1329ms | 0.0912ms | 1.46x |
| 0.5B (14/2, D=64) | 8192 | 0.8215ms | 0.7677ms | 0.1277ms | 0.1237ms | 1.03x |
| 1.5B/3B (12/2, D=128) | 1024 | 0.1057ms | 0.1241ms | 0.1112ms | 0.0503ms | 2.21x |
| 1.5B/3B (12/2, D=128) | 4096 | 0.3830ms | 0.4153ms | 0.1126ms | 0.0877ms | 1.28x |
| 1.5B/3B (12/2, D=128) | 8192 | 1.0096ms | 1.0681ms | 0.1556ms | 0.1637ms | 0.95x |
| 7B (28/4, D=128) | 1024 | 0.1063ms | 0.1050ms | 0.1129ms | 0.0550ms | 2.05x |
| 7B (28/4, D=128) | 4096 | 0.5149ms | 0.5154ms | 0.1543ms | 0.1557ms | 0.99x |
| 7B (28/4, D=128) | 8192 | 1.0148ms | 1.0149ms | 0.1693ms | 0.1692ms | 1.00x |

End-to-end full `BASE_PROMPTS.txt` (12 prompts, max 48 tokens, f16
attention/cache, `--decode-attention auto`) showed 107/108 identical token-ID
comparisons, 0 non-finite logits, and decode tok/s changes of 1.14x (0.5B FP16
cuBLAS), 1.11x (1.5B FP16 cuBLAS), ~1.00x on custom/large D=128 configs where
projection cost dominates short decode. Raw logs:
[`benchmark-results/decode-v2-2026-12-03`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/decode-v2-2026-12-03).

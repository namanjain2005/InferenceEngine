# InferenceEngine

A small CUDA inference engine in Rust for Qwen2/Qwen2.5-style causal decoder checkpoints. It runs on a single NVIDIA GPU, supports FP32/FP16/INT8 projection weights, configurable KV-cache strategies, and multiple prefill/decode attention paths for benchmarking and ablation.

## What it does

- Loads Hugging Face Qwen2/Qwen2.5 safetensors checkpoints (`model.safetensors` or sharded index).
- Runs prompt prefill and autoregressive decode on GPU.
- Keeps logits on device; a CUDA argmax selects the next token and copies only the token ID to host.
- Supports custom CUDA and cuBLAS linear backends behind the same `LinearOp` interface.
- Exposes attention backends for comparison: Flash, FlashV2, legacy one-query, split-KV, and CUTLASS FMHA.

## Requirements

- Linux/NVIDIA GPU with a working CUDA driver.
- Rust toolchain (edition 2024).
- NVCC for the build-time CUTLASS PTX compilation (`build.rs`).
- CUDA 12.4-compatible runtime/libs as configured by `cudarc`.
- CUTLASS submodule initialized.

Initialize CUTLASS after clone or pull:

```bash
git submodule update --init --recursive
```

See [`CUTLASS.md`](CUTLASS.md) for dependency/pinning details.

## Quick start

Validate a checkpoint without CUDA:

```bash
cargo run -- --check-model --model-dir models/Qwen2.5-1.5B-Instruct
```

Run the built-in prompt suite:

```bash
cargo run --release -- --gpu 1 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --max-tokens 48 --linear both
```

Run a custom prompt:

```bash
cargo run --release -- --gpu 1 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --prompt "Explain FlashAttention in one sentence." \
  --max-tokens 64
```

## Useful flags

| Flag | Purpose |
|---|---|
| `--gpu <id>` | Select GPU; auto-selects highest free VRAM when omitted. |
| `--linear custom\|cublas\|both` | Linear backend selection/A-B comparison. |
| `--weight-format f32\|f16\|i8` | Resident projection weight format. |
| `--attention-format f32\|f16` | Q/K/V and KV-cache format; FP16 enables WMMA/CUTLASS paths. |
| `--prefill gemv\|batched-gemv\|gemm` | Prefill linear path. |
| `--prefill-attention flash\|flash-v2\|flash-legacy\|split-kv\|cutlass-fmha\|flash-vs-v2\|v2-vs-cutlass\|both\|all` | Prefill attention backend/mode. |
| `--decode-attention auto\|baseline\|split-kv` | Decode attention partitioning. |
| `--bench-prefill --bench-repeat N` | Repeat/median prefill timing. |
| `--benchmark-contexts 1024,4096,8192` | Synthetic long-context prefill A/B runs (use with `--bench-prefill`). |

## FlashAttention-2 prefill

The opt-in `flash-v2` backend is a query-tiled FP16 causal prefill kernel for V100 (`sm_70` WMMA). It packs 64 query rows per CTA, keeps Q and FP32 output accumulators in registers, streams 32-key K/V tiles, and uses warp-local online softmax. It requires `--attention-format f16` and is instantiated for head dims 64 and 128.

Example:

```bash
cargo run --release -- --gpu 1 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --linear cublas --weight-format f16 --attention-format f16 \
  --prefill-attention flash-vs-v2 --decode-attention baseline \
  --bench-prefill --bench-repeat 3 --max-tokens 1 \
  --benchmark-contexts 1024,4096,8192
```

## Tests and checks

```bash
cargo test --all-targets
```

Focused examples:

```bash
cargo run --release --example attention_prefill_bench -- 1 3 12 2 128 512,1024,2048,4096,8192
cargo run --release --example attention_prefill_edge_check -- 1
```

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) - system design and code map.
- [`AGENTS.md`](AGENTS.md) - repository workflow and validation/reporting expectations.
- [`MODEL_SUPPORT.md`](MODEL_SUPPORT.md) - supported checkpoints, KV-cache strategy interface, validation.
- [`CUTLASS.md`](CUTLASS.md) - CUTLASS submodule/build notes.
- [`BENCHMARK.md`](BENCHMARK.md) - detailed benchmark tables and reproduction.
- [`HISTORY_BENCHMARK.md`](HISTORY_BENCHMARK.md) - change-by-change benchmark/evidence history.

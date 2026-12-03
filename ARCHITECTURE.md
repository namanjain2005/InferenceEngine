# Architecture

This repository is a small CUDA inference engine for Qwen2/Qwen2.5-style causal decoder checkpoints. It loads safetensors weights, runs prefill and decode on a single NVIDIA GPU, and exposes CLI modes for correctness checks and performance benchmarking.

For repository workflow, validation expectations, and benchmark reporting rules, see [`AGENTS.md`](AGENTS.md). For benchmark history and detailed measurements, see [`HISTORY_BENCHMARK.md`](HISTORY_BENCHMARK.md) and [`BENCHMARK.md`](BENCHMARK.md).

## High-level flow

1. **CLI parse and mode selection** (`src/main.rs`).
   - Parses model path, GPU, prompt/benchmark mode, linear backend, weight format, attention format, prefill attention backend, and decode attention backend.
   - `--check-model` validates config and tensor shapes without initializing CUDA.

2. **GPU selection and CUDA initialization** (`src/gpu.rs`).
   - Queries GPUs with `nvidia-smi`, auto-selects highest free VRAM unless `--gpu` is provided, then creates a CUDA context and default stream.

3. **Kernel and backend setup** (`src/kernels/`, `src/main.rs`).
   - Loads/compiles CUDA kernels and constructs runtime helpers: RMSNorm, SwiGLU, attention, vector ops, argmax, and linear backend(s).
   - Sets prefill/decode attention backend selection on `AttentionKernel`.

4. **Model load** (`src/model.rs`, `src/safetensors.rs`, `src/config.rs`).
   - Reads `config.json` into `ModelConfig`.
   - Opens `model.safetensors` or a sharded safetensors index.
   - Validates required tensor names/shapes/dtypes.
   - Uploads weights as F32/F16/symmetric row-wise INT8 according to `--weight-format`.
   - Creates a request-local KV cache through `KVCacheConfig`.

5. **Prompt execution** (`src/main.rs`, `src/model.rs`).
   - Prefill runs the full prompt through `forward_prefill`, producing logits for the last prompt position.
   - Decode runs one token at a time through `forward_token`, selecting the next token with a GPU argmax and copying only the selected token ID to host.
   - Benchmark modes can compare prefill paths, attention paths, or synthetic context lengths.

## Repository map

| Path | Purpose |
|---|---|
| `src/main.rs` | CLI, prompt/benchmark orchestration, A/B comparison output. |
| `src/config.rs` | `ModelConfig` parsing and structural validation. |
| `src/safetensors.rs` | Single-file and sharded safetensors loading, tensor metadata/reads. |
| `src/model.rs` | `ModelBackend` trait, `Qwen2Model` load/forward implementation, checkpoint validation. |
| `src/kv_cache.rs` | KV cache config, strategy/state traits, naive/F16 cache implementations. |
| `src/gpu.rs` | `nvidia-smi` discovery, GPU selection, CUDA context/stream init. |
| `src/kernels/mod.rs` | Kernel module exports and `LinearOp`/`LinearWeights` contracts. |
| `src/kernels/linear.rs` | Custom CUDA linear kernels (GEMV/GEMM paths). |
| `src/kernels/cublas_linear.rs` | cuBLAS-backed linear implementation. |
| `src/kernels/ops/kernels.rs` | Runtime-compiled CUDA kernel wrappers: norm, SwiGLU, attention, vector ops, argmax. |
| `src/kernels/layer/attention.cu` | Flash/legacy/split-KV/FlashV2 attention kernels and FP16 casts. |
| `src/kernels/layer/cutlass_attention.cu` | CUTLASS FMHA wrapper compiled by `build.rs`. |
| `build.rs` | Compiles CUTLASS FMHA to SM70 PTX with a small GQA overlay. |
| `examples/` | Focused microbenchmarks and correctness checks. |
| `BASE_PROMPTS.txt` | Built-in prompt suite used by end-to-end runs. |
| Benchmark archive | [Raw logs and summaries in InferenceEngineLogs](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/). |

## Model and checkpoint support

The engine currently targets Qwen2/Qwen2.5 causal decoder checkpoints with tied or untied embeddings, QKV bias, RoPE, RMSNorm, and SwiGLU MLP. `ModelConfig` is the shared dimension contract; `validate_qwen2_checkpoint` checks required tensor names, dtypes, and shapes before GPU execution.

`Qwen2Model` implements `ModelBackend`:

- `new_cache` creates a request-local cache.
- `forward_token` runs decode for one token and returns vocab logits.
- `forward_token_hidden` returns the final hidden state before norm/projection (used for batched decode experiments).
- `forward_prefill` runs a prompt batch, appends prompt K/V, and returns logits for the last prompt position only.

Prefill computes projections as GEMM or batched GEMV depending on the selected prefill linear mode. Single-token prefill falls back to the decode path.

## KV cache

The KV cache is abstracted behind `KVCacheConfig`, `KVCacheStrategy`, `KVCacheState`, and the stable `KVCache` facade (`src/kv_cache.rs`). Model code calls logical operations; the strategy owns physical layout and attention dispatch.

Current strategies:

- **Naive F32** (`NaiveKVCacheStrategy`, default): contiguous per-layer K/V buffers, geometric growth, FP32 storage.
- **Naive F16** (`F16KVCacheStrategy`, `--attention-format f16`): contiguous per-layer FP16 K/V buffers; used by WMMA/CUTLASS FP16 attention paths.

Important operations:

- `ensure_capacity(stream, needed, preserve)`: grow before writes; preserves already-written prefix.
- `append` / `append_prompt`: write decode token or prompt batch K/V.
- `attend_decode` / `attend_prefill`: dispatch to the selected attention implementation for the cache's dtype.

The default initial capacity is `DEFAULT_KV_CACHE_CAPACITY` (2048 tokens) and grows geometrically as needed.

## Linear backends and weight formats

`LinearOp` (`src/kernels/mod.rs`) defines the common projection interface over row-major tensors: input `[batch, K]`, weights `[N, K]`, output `[batch, N]`.

Implementations:

- **Custom CUDA** (`src/kernels/linear.rs`): hand-written GEMV/GEMM kernels.
- **cuBLAS** (`src/kernels/cublas_linear.rs`): cuBLAS GEMM/GEMV path behind the same interface.

Resident weight formats (`LinearWeights` / `--weight-format`):

- `f32`: baseline FP32 weights.
- `f16`: FP16 weights, FP32 activations/accumulation.
- `i8`: symmetric per-row INT8 weights with FP32 scales.

CLI `--linear` selects `custom`, `cublas`, or `both` for A/B comparison. Decode uses GEMV; prefill can use `gemv`, `gemm`, or `batched-gemv` depending on `--prefill`/benchmark mode.

## Attention backends

`AttentionKernel` (`src/kernels/ops/kernels.rs`) owns attention kernels and backend selection. Backends are selected by atomic mode values set from CLI flags.

### Prefill backends

| Backend | CLI | Notes |
|---|---|---|
| `Flash` | `--prefill-attention flash` | Default. FP32 path for FP32 cache; V100 WMMA FP16 fused GQA path when `--attention-format f16` and shape constraints are met. |
| `FlashV2` | `--prefill-attention flash-v2` | Opt-in query-tiled FlashAttention-2-style FP16 causal prefill for V100. Requires `--attention-format f16`; instantiated for head dims 64 and 128, otherwise falls back to fused GQA Flash. |
| `FlashLegacy` | `--prefill-attention flash-legacy` | One-query-at-a-time ablation/reference path. |
| `SplitKv` | `--prefill-attention split-kv` | K/V-split causal prefill with reduction; useful for diagnosis, not the fast prefill path. |
| `CutlassFmha` | `--prefill-attention cutlass-fmha` | CUTLASS fused multi-head attention wrapper; requires FP16 attention format. |

Comparison modes: `flash-vs-v2`, `flash-vs-split-kv`, `both` (Flash vs CUTLASS), `v2-vs-cutlass`, `all`.

### FlashV2 kernel design

Implemented in `src/kernels/layer/attention.cu` as `attention_prefill_flash_v2_gqa_f16_*`:

- **Grid/block**: 128 threads (4 warps) per CTA; grid covers 64 packed `(query position, query head)` rows per CTA over KV heads.
- **Tiling**: 32-key K/V tiles, separate shared buffers for K and V.
- **Register residency**: Q fragments and FP32 output accumulator stay in registers across the key loop.
- **Online softmax**: warp-local, XOR shuffle reductions over masks 2 and 8; two block barriers per K/V tile.
- **Output write**: uses the verified Volta `m16n16k16` accumulator lane mapping to rescale and write output directly from registers, avoiding shared-memory output staging.
- **Constraints/fallback**: FP16 attention format, head dim 64 or 128; unsupported shapes fall back to `attention_prefill_flash_gqa_f16`.

### Decode backends

| Backend | CLI | Notes |
|---|---|---|
| `Auto` | `--decode-attention auto` | Uses split-KV for contexts >= 2048, baseline otherwise. |
| `Baseline` | `--decode-attention baseline` | One CTA/query-head decode path. |
| `SplitKv` | `--decode-attention split-kv` | Splits KV cache across chunks and reduces partials. |

FP16 decode (head dim 64) uses an optimized 128-thread kernel with register-resident FP32 output, vectorized K/V tile loads, and warp-shuffle online softmax. D=128 keeps the old baseline kernel for shared-memory occupancy. Split-KV uses adaptive chunk sizing (256-1024 tokens, targeting ~80 V100 SMs) in both FP32 and FP16 paths.

## Build and runtime compilation

`build.rs` compiles `src/kernels/layer/cutlass_attention.cu` into SM70 PTX using NVCC and the vendored CUTLASS submodule. It applies a small overlay patch for the GQA batch hook case, then exports `CUTLASS_ATTENTION_PTX` for runtime loading.

Most other CUDA kernels are compiled at process startup through NVRTC via `cudarc::nvrtc` (`src/kernels/ops/kernels.rs`). Kernel sources are embedded with `include_str!`, including `src/kernels/layer/attention.cu`.

Requirements:

- NVIDIA GPU/driver compatible with CUDA 12.4 APIs used by `cudarc`.
- NVCC available for build-time CUTLASS PTX compilation.
- CUTLASS submodule present: `git submodule update --init --recursive`.

## CLI and benchmarking

Common commands:

```bash
# Checkpoint validation only (no CUDA)
cargo run -- --check-model --model-dir models/Qwen2.5-1.5B-Instruct

# Run prompt suite
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-1.5B-Instruct --max-tokens 48

# Compare Flash vs FlashV2 prefill
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-1.5B-Instruct \
  --linear cublas --weight-format f16 --attention-format f16 \
  --prefill-attention flash-vs-v2 --decode-attention baseline \
  --bench-prefill --bench-repeat 3 --max-tokens 1 \
  --benchmark-contexts 1024,4096,8192
```

Useful flags:

- `--linear custom|cublas|both`
- `--weight-format f32|f16|i8`
- `--attention-format f32|f16`
- `--prefill gemv|batched-gemv|gemm`
- `--prefill-attention flash|flash-v2|flash-legacy|split-kv|cutlass-fmha|flash-vs-v2|v2-vs-cutlass|both|all`
- `--decode-attention auto|baseline|split-kv`
- `--benchmark-contexts` with `--bench-prefill` for synthetic context sweeps
- `--request-batch-sizes` for static independent-request decode batching

## Validation and evidence

Typical checks for substantive changes:

```bash
cargo test --all-targets
cargo run --release -- --gpu <id> --model-dir <model-dir> --max-tokens 16 --linear both
```

Focused examples:

```bash
cargo run --release --example attention_prefill_bench -- 1 3 12 2 128 512,1024,2048,4096,8192
cargo run --release --example attention_prefill_edge_check -- 1
```

Performance/correctness evidence should be recorded per case (not only averages), with hardware, model/config, command, timing method, and raw logs. Major changes should be summarized in `HISTORY_BENCHMARK.md`; `BENCHMARK.md` tracks detailed prefill/backend comparisons.

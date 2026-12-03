# Prefill Benchmark: previous (`main`) vs new (`feat/gemm-prefill`) — fair protocol

For the latest full-suite run on `c923c74`, including per-prompt timings for
both backends, KV-cache growth coverage, and standalone decode-kernel checks,
see [HISTORY_BENCHMARK.md](HISTORY_BENCHMARK.md). The tables below are the
historical per-prompt comparisons from the prefill and cuBLAS milestones.

`main` is untouched and remains the baseline. The new branch keeps
`src/kernels/layer/linear.cu` + `LinearKernel::forward` unchanged (decode +
comparison baseline) and adds `src/kernels/layer/gemm.cu` +
`LinearKernel::forward_gemm` reading the **same** resident weight slices.

## Fairness protocol (revised after auditing the first round)

The first round of numbers had four upward biases, all fixed here:

1. **Throwaway logits.** The old loop baseline projected full 151936-wide
   logits per token and discarded M−1 of them (~20% of its time on short
   prompts). The loop now uses `forward_token_hidden` for all but the last
   token, i.e. exactly the work the batched paths do. Kernel speedup
   (loop→GEMM) is same-work; system speedup (`main` as-shipped→GEMM)
   is reported separately.
2. **Single-shot noise on a shared DGX.** Now `--bench-repeat 3`,
   round-robin interleaved per path, median reported.
3. **Order bias.** Warmup runs all three paths untimed before the suite;
   repeats are interleaved so drift can't favor one path.
4. **Cross-GPU `main` comparison.** `main` re-ran on the same GPU as the
   new branch per model (0.5B→GPU 6, 1.5B→GPU 7, 3B→GPU 1).
5. **Async timing.** Stream synchronized before every clock stop.

Reproduce:

```bash
./target/debug/Engine --gpu <id> --model-dir <model> --max-tokens 16 \
  --bench-prefill --bench-repeat 3   # new branch
./target/debug/Engine --gpu <id> --model-dir <model> --max-tokens 16  # main
```

Setup: Tesla V100-SXM2-32GB, f32, greedy decode. Times in ms unless noted.
Speedups in parentheses are within-run medians vs the same-work loop;
`sys` additionally divides as-shipped `main` by GEMM.

## Qwen2.5-0.5B (hidden 896, 24 layers)

| Prompt (tok) | main | loop | batched-GEMV | GEMM | bg diff | gemm diff |
|---|---|---|---|---|---|---|
| Tiny (33) | 206 | 192 | 49 (3.9x) | 46 (4.2x, sys 4.5x) | 0.00e0 | 4.96e-5 |
| Short (45) | 275 | 253 | 67 (3.8x) | 47 (5.4x, sys 5.9x) | 0.00e0 | 4.44e-5 |
| Medium (154) | 951 | 881 | 242 (3.6x) | 57 (15.4x, sys 16.6x) | 0.00e0 | 1.64e-4 |
| Long (321) | 2050 | 1890 | 512 (3.7x) | 78 (24.1x, sys 26.1x) | 0.00e0 | 3.24e-5 |
| Long-repeat (282) | 1770 | 1620 | 449 (3.6x) | 75 (21.6x, sys 23.6x) | 0.00e0 | 6.10e-5 |
| Arithmetic (56) | 332 | 337 | 85 (4.0x) | 47 (7.2x, sys 7.1x) | 0.00e0 | 4.73e-5 |
| Totals (73) | 477 | 421 | 112 (3.8x) | 50 (8.4x, sys 9.5x) | 0.00e0 | 7.25e-5 |
| Format (73) | 480 | 424 | 111 (3.8x) | 50 (8.4x, sys 9.6x) | 0.00e0 | 7.05e-5 |
| Time-extract (78) | 484 | 445 | 119 (3.7x) | 50 (8.8x, sys 9.6x) | 0.00e0 | 6.63e-5 |

Generations: 9/9 token-identical to `main`. Batched helpers bit-exact 9/9.

## Qwen2.5-1.5B (hidden 1536, 28 layers)

| Prompt (tok) | main | loop | batched-GEMV | GEMM | bg diff | gemm diff |
|---|---|---|---|---|---|---|
| Tiny (33) | 443 | 584 | 273 (2.1x) | 155 (3.8x, sys 2.8x) | 0.00e0 | 1.25e-4 |
| Short (45) | 865 | 690 | 359 (1.9x) | 151 (4.6x, sys 5.7x) | 0.00e0 | 7.15e-5 |
| Medium (154) | 3650 | 2830 | 1370 (2.1x) | 217 (13.1x, sys 16.8x) | 5.70e-3 | 8.05e-3 |
| Long (321) | 7880 | 6300 | 2760 (2.3x) | 388 (16.2x, sys 20.3x) | 3.53e-2 | 0.00e0 |
| Long-repeat (282) | 4720 | 6510 | 2800 (2.3x) | 356 (18.3x, sys 13.2x) | 0.00e0 | 0.00e0 |
| Arithmetic (56) | 892 | 923 | 496 (1.9x) | 105 (8.8x, sys 8.5x) | 0.00e0 | 8.06e-5 |
| Totals (73) | 1070 | 1610 | 907 (1.8x) | 217 (7.4x, sys 4.9x) | 0.00e0 | 7.96e-5 |
| Format (73) | 1100 | 1160 | 704 (1.6x) | 180 (6.4x, sys 6.1x) | 0.00e0 | 6.33e-1 |
| Time-extract (78) | 1200 | 1320 | 965 (1.4x) | 205 (6.5x, sys 5.9x) | 0.00e0 | 1.35e-4 |

Note: `main` (separate process, single-shot) is noisier here — e.g. prompt 5
`main` 4720 ms beats same-work loop 6510 ms despite doing strictly more
work. The loop column (same-process median-of-3) is the rigorous baseline;
`main` is reference only.

## Qwen2.5-3B (hidden 2048, 36 layers)

| Prompt (tok) | main | loop | batched-GEMV | GEMM | bg diff | gemm diff |
|---|---|---|---|---|---|---|
| Tiny (33) | 754 | 854 | 574 (1.5x) | 254 (3.4x, sys 3.0x) | 0.00e0 | 1.14e-3 |
| Short (45) | 1580 | 1700 | 1080 (1.6x) | 328 (5.2x, sys 4.8x) | 0.00e0 | 1.09e-3 |
| Medium (154) | 6200 | 5840 | 3780 (1.5x) | 464 (12.6x, sys 13.4x) | 8.14e-2 | 7.69e-3 |
| Long (321) | 12970 | 11920 | 7520 (1.6x) | 874 (13.7x, sys 14.8x) | 4.01e-2 | 0.00e0 |
| Long-repeat (282) | 9180 | 10960 | 6980 (1.6x) | 706 (15.5x, sys 13.0x) | 3.08e-2 | 1.18e-1 |
| Arithmetic (56) | 2240 | 2130 | 1360 (1.6x) | 315 (6.8x, sys 7.1x) | 0.00e0 | 8.28e-3 |
| Totals (73) | 2940 | 2780 | 1370 (2.0x) | 291 (9.6x, sys 10.1x) | 0.00e0 | 5.19e-2 |
| Format (73) | 2930 | 2780 | 1790 (1.6x) | 345 (8.1x, sys 8.5x) | 5.51e-2 | 1.86e-3 |
| Time-extract (78) | 3110 | 2960 | 1910 (1.6x) | 356 (8.3x, sys 8.7x) | 0.00e0 | 9.39e-2 |

## cuBLAS backend

`CublasLinear` implements the same `LinearOp` trait over identical
row-major layouts (standard transpose mapping, no rearrangement), plus a
small `bias_add` kernel since cuBLAS has no fused bias. Custom kernels are
untouched and selectable via `--linear custom` for fusing work.

Decode uses `cublasSgemv` directly. The row-major `[N, K]` weights are passed
as the column-major `[K, N]` matrix A, with `CUBLAS_OP_T`, `m=K`, `n=N`,
`lda=K`, giving an N-element output; a small `bias_add` kernel adds the bias.

An earlier implementation routed this through `cublasSgemm` with M=1 based on
a reported out-of-bounds write in cuBLAS 12.4's transpose GEMV path. That was
a misattribution. An isolated `cublasSgemv` harness exercising every
projection shape (896→896/128/4864, 4864→896, 896→151936, plus 1536² and
2048² square cases) is **0 errors under `compute-sanitizer --tool memcheck`**
on this CUDA/cuBLAS build, with values matching a CPU reference. The fault
that aborted the earlier whole-engine sanitizer run came from our own
`attention_decode` kernel (an out-of-bounds shared-memory read just past the
dynamic score buffer); it poisoned the context, so the *next* cuBLAS call
surfaced as `CUBLAS_STATUS_EXECUTION_FAILED`. Padding the dynamic score buffer
fixed it — the engine is now 0-error under memcheck end-to-end.

### Where cuBLAS decode time goes: the missing bias fusion

The custom GEMV kernel (`layer/linear.cu`) applies the projection bias inside
the same kernel: it reads `bias[n]` once and folds it into the output, so one
launch does matmul + bias. **cuBLAS has no fused-bias entry point**, so
`CublasLinear` has to issue a *separate* `bias_add` kernel after every
projection (`layer/bias.cu`).

On Qwen2.5-0.5B that is 7 projections/layer × 24 layers + 1 final logits =
**169 extra kernel launches per decode step**, ~2.5k extra launches over a
15-step generation. Decode is already launch-bound (hundreds of tiny kernels
per step), so this fixed cost is squarely in the critical path. It is the
*reason* the cuBLAS decode advantage shrinks on the small model:

- 0.5B (hidden 896, small projections): the extra `bias_add` launches are a
  large fraction of step time, so cuBLAS decode is a wash — the kernels
  themselves are equal (see the GEMV-vs-SGEMM microbench), the difference is
  purely the un-fused bias.
- 1.5B/3B (hidden 1536/2048, much larger projections): each projection's
  matmul is big enough to amortise the extra launch, so cuBLAS stays ~1.2x
  ahead.

Net: the cuBLAS decode path is paying for the bias fusion it cannot do
in-line. A fused-bias Epilogue for cuBLAS (or cuBLASLt with a bias epilogue)
would remove this cost; until then, the custom kernel keeps the fused-bias
advantage at small hidden sizes.

## Dual-run backend comparison (`--linear both`, default)

The library stays single-backend: `main` tokenizes each prompt once, runs
**both** backends on the identical token ids (each with a fresh KV cache),
prints each one's output + timing, then a head-to-head block. Weights are
uploaded once and read by both — no duplication. Release build, f32, greedy,
`--max-tokens 16`, all runs on one idle GPU (4). These tables use the current
direct-`cublasSgemv` decode path.

Decode is launch-overhead-bound (hundreds of small kernels per step), so it is
much noisier than prefill. The numbers below are therefore medians: 0.5B over
3 runs, 1.5B over 2 runs, 3B a single pass; prefill is stable across repeats
and reported from the same set. Tables show prefill / decode ms and the winner.

> An isolated microbenchmark (`examples/decode_bench.rs`) of `cublasSgemv`
> against the old `cublasSgemm(M=1)` fallback gives **1.00x on every decode
> projection shape** (896→896/128/4864, 4864→896, 896/1536/2048→151936, and
> 1536²) with bit-identical outputs; both reach ~850 GB/s on the large logits
> projections. So the `sgemv` switch is performance-neutral and the decode
> differences below are launch/measurement overhead, not the GEMV choice.

### Qwen2.5-0.5B

| Prompt (tok) | custom pfl | cublas pfl | pfl | custom dec | cublas dec | dec | gen |
|---|---|---|---|---|---|---|---|
| 33 | 49.6 | 11.6 | cublas 4.28x | 80.6 | 70.8 | cublas 1.14x | 13/13 |
| 45 | 46.6 | 8.9 | cublas 5.21x | 93.8 | 83.2 | cublas 1.13x | 16/16 |
| 154 | 56.9 | 18.7 | cublas 3.05x | 102.9 | 107.2 | custom 1.04x | 16/16 |
| 321 | 78.3 | 32.7 | cublas 2.39x | 112.5 | 138.9 | custom 1.23x | 16/16 |
| 282 | 73.2 | 30.0 | cublas 2.44x | 106.9 | 98.1 | cublas 1.09x | 16/16 |
| 56 | 46.7 | 9.2 | cublas 5.10x | 93.6 | 90.3 | cublas 1.04x | 16/16 |
| 73 | 50.1 | 11.9 | cublas 4.20x | 110.1 | 107.0 | cublas 1.03x | 16/16 |
| 73 | 50.1 | 11.8 | cublas 4.24x | 99.5 | 111.2 | custom 1.12x | 16/16 |
| 78 | 50.2 | 12.1 | cublas 4.16x | 111.2 | 125.1 | custom 1.13x | 16/16 |

### Qwen2.5-1.5B

| Prompt (tok) | custom pfl | cublas pfl | pfl | custom dec | cublas dec | dec | gen |
|---|---|---|---|---|---|---|---|
| 33 | 102.9 | 22.3 | cublas 4.62x | 170.4 | 148.9 | cublas 1.14x | 13/13 |
| 45 | 103.8 | 22.5 | cublas 4.61x | 197.2 | 170.5 | cublas 1.16x | 16/16 |
| 154 | 145.1 | 52.7 | cublas 2.75x | 202.3 | 171.4 | cublas 1.18x | 16/16 |
| 321 | 253.4 | 94.1 | cublas 2.69x | 210.4 | 184.7 | cublas 1.14x | 16/16 |
| 282 | 212.6 | 84.1 | cublas 2.53x | 210.0 | 184.1 | cublas 1.14x | 16/16 |
| 56 | 104.5 | 22.9 | cublas 4.56x | 196.8 | 163.7 | cublas 1.20x | 16/16 |
| 73 | 114.7 | 31.7 | cublas 3.61x | 197.8 | 165.2 | cublas 1.20x | 16/16 |
| 73 | 114.7 | 31.4 | cublas 3.65x | 197.8 | 165.3 | cublas 1.20x | 16/16 |
| 78 | 114.9 | 31.9 | cublas 3.60x | 198.1 | 166.7 | cublas 1.19x | 16/16 |

Note: the long-context rows previously hit the non-deterministic NaN logits
(either backend). That attention-softmax race is now **fixed** (see the finding
below); re-run after the fix these rows give `generated tokens: IDENTICAL
(16/16)` with 0 non-finite. The timing columns are unchanged — the race
corrupted the logits, not the timed work.

### Qwen2.5-3B

| Prompt (tok) | custom pfl | cublas pfl | pfl | custom dec | cublas dec | dec | gen |
|---|---|---|---|---|---|---|---|
| 33 | 183.6 | 41.3 | cublas 4.45x | 251.6 | 210.3 | cublas 1.20x | 11/11 |
| 45 | 184.4 | 41.8 | cublas 4.41x | 343.9 | 287.8 | cublas 1.19x | 16/16 |
| 154 | 265.5 | 100.8 | cublas 2.63x | 350.4 | 296.0 | cublas 1.18x | 16/16 |
| 321 | 484.8 | 183.3 | cublas 2.65x | 360.9 | 308.4 | cublas 1.17x | 16/16 |
| 282 | 402.6 | 150.9 | cublas 2.67x | 359.0 | 306.0 | cublas 1.17x | 16/16 |
| 56 | 184.9 | 42.4 | cublas 4.36x | 344.7 | 290.1 | cublas 1.19x | 16/16 |
| 73 | 202.8 | 58.0 | cublas 3.50x | 345.1 | 290.4 | cublas 1.19x | 16/16 |
| 73 | 202.8 | 57.8 | cublas 3.51x | 346.2 | 291.2 | cublas 1.19x | 16/16 |
| 78 | 203.2 | 58.7 | cublas 3.46x | 346.4 | 290.4 | cublas 1.19x | 16/16 |

Findings:

- **cuBLAS wins prefill decisively and decode modestly.** Prefill by ~2.4–5.2x
  (grows with prompt; the blocked GEMM kernel is the bottleneck). Decode is
  ~1.1–1.2x on 1.5B/3B and stable across repeats, but on 0.5B it is a wash
  (median-of-3: cuBLAS wins 5/9, custom 4/9, all within ±0.15x). Small-model
  decode is launch-overhead-bound, and the cuBLAS path pays one extra
  `bias_add` launch per projection because cuBLAS has no fused bias, which is
  the whole of the difference. Keep custom for the fused-kernel experiments,
  not for speed today.
- **`cublasSgemv` vs the old `sgemm(M=1)` fallback is a non-issue.** The
  isolated microbenchmark above shows 1.00x on every decode shape and
  bit-identical outputs, so neither is "faster"; the choice is neutral and the
  `sgemv` path is the more direct expression of the operation.
- **Fixed: non-deterministic NaN logits (both backends).** On 1.5B/3B long
  prompts (321/282 tok), one backend's *entire* logits vector (151936 = vocab)
  would come back non-finite, so greedy argmax fell through to token 0 = `!`
  (the `!!!…` rows). Root cause: in both attention kernels, `max_val =
  reduction[0]` is read by every thread and `reduction[]` is then reused for
  the per-thread `local_sum` **with no barrier in between**. On Volta's
  independent thread scheduling a fast thread can store `local_sum` into
  `reduction[0]` before a slower thread has read the true row maximum, so that
  thread sees a tiny `max_val`; `expf(score - max_val)` then overflows to
  `+inf`, the sum becomes `inf`, `inv_sum` becomes 0 and `inf * 0` turns the
  whole head (one 128-wide `(row, head)` block) into NaN — which then poisons
  the residual stream and the full logits vector. It hit custom or cuBLAS at
  random because both share the identical attention kernel and only their GEMM
  timing (and hence the race window) differed. `compute-sanitizer --tool
  racecheck` flagged it as a WAR hazard at `__shared__ 0x0` (read thread 1 vs
  write thread 0). Fix: a `__syncthreads()` after reading `max_val`, so every
  thread has read the maximum before `reduction[]` is overwritten. Verified by
  replaying the captured layer-0 inputs through the NVRTC-compiled kernel:
  **15/60 launches produced NaN before the barrier, 0/80 after**, and full-engine
  runs are now bit-stable instead of varying run-to-run. The comparison reporter
  keeps printing non-finite counts so a regression can't hide (`f32::max` used
  to mask NaN as a 0.0 diff).
- **Fixed: out-of-bounds shared read in decode/prefill attention.** An earlier
  whole-engine sanitizer failure was our `attention_decode` scanning a few
  elements past the dynamic `scores[]` buffer (a vectorised tail load). Both
  attention launch sites now pad that buffer by 8 floats; memcheck on the full
  engine is 0 errors and the run completes. This was a separate defect from the
  NaN race above (the OOB read is in-bounds-but-stale after padding, which does
  not by itself produce NaN).

## Reading

- Proper, same-work kernel speedup (loop→GEMM, median-of-3): **24.1x**
  (0.5B/321 tok), **18.3x** (1.5B/282 tok), **15.5x** (3B/282 tok).
  First-round headlines (29.6x/20.3x) were inflated by the four biases
  above and are superseded by these.
- batched-GEMV is flat ~1.5-4x (launch savings only, same HBM traffic).
- GEMM prefill time stays roughly flat as prompts grow (weight tile reuse
  across 32 rows); the loop scales linearly.
- Correctness: 0.5B generations 9/9 identical, batched bit-exact 9/9, GEMM
  twice bit-exact on the longest prompts. The earlier 1.5B/3B long-prompt
  run-to-run wobble (max-abs diffs up to ~0.1-0.6 on tail logits) was the
  attention-softmax race described in the "Dual-run" findings; after the fix
  those runs are bit-stable.
- Transient degeneration, now **fixed** (see "Dual-run" findings): on long
  context (seen on 1.5B/321, 1.5B/282 and 3B/282) one backend's full logits
  vector went non-finite non-deterministically, so argmax returned token 0
  (`!`). It was a WAR race in the attention softmax reduction, shared by both
  backends (not a cuBLAS defect); a `__syncthreads()` after reading the row
  maximum fixes it, and runs are now bit-stable. Timing cells measure real work
  either way and are unaffected.


## Precision-format and larger-checkpoint runs

The full all-prompt dual-backend results for F32, FP16, and INT8 weights on
Qwen2.5-1.5B/3B/7B and FP16/INT8 on 14B are recorded in
[`HISTORY_BENCHMARK.md`](HISTORY_BENCHMARK.md#precision-formats-and-larger-checkpoints-2026-10-20).
That section links the per-prompt CSV and captured run logs. These are
single-pass end-to-end timings; the historical prefill comparison tables above
remain the controlled median-of-three prefill benchmark.

For a direct same-FP16 cross-model comparison across all nine prompts on
1.5B/3B/7B/14B, see the
[FP16 comparison section](HISTORY_BENCHMARK.md#same-precision-cross-model-comparison-fp16)
and its filtered
[`fp16_comparison.csv`](benchmark-results/precision-2026-10-20/fp16_comparison.csv).

## Static independent-request GPU batches

The engine now has `--request-batch-sizes 1,2,5,8` for static request groups
drawn from `BASE_PROMPTS.txt`. Each request has a distinct prompt and its own
KV cache. The request rows are batched on GPU for decode projections, norms,
MLP, logits, and argmax, with per-request positions for mixed prompt lengths.
The current attention kernel still launches separately for each request, and
initial prompt prefill runs one request at a time; the benchmark reports those
prefill times separately from batched decode. This identifies the remaining
work before the whole transformer step is a single batched attention path.

The full FP16 results for Qwen2.5-1.5B/3B/7B/14B, on both custom and cuBLAS,
are in the [static batch section of HISTORY_BENCHMARK.md](HISTORY_BENCHMARK.md#static-independent-request-gpu-batches-2026-10-20).
That section links 64 per-case group records, 256 per-request correctness and
timing rows, 72 standalone prompt/backend rows, and four complete logs.

## Tiled FlashAttention comparison (2026-10-21)

At that revision, the new attention path streamed fixed-size K/V tiles and
applied online softmax updates, avoiding the sequence-sized shared score
buffer. The one-query implementation was not selectable then; the later V100
GQA implementation adds it back as the `flash-legacy` ablation.

The full table compares previous → new per-prompt prefill and decode timings
for both linear backends, across all 9 prompts and 4 available checkpoints:
[`per_prompt_comparison.md`](benchmark-results/flash-attention-2026-10-21/per_prompt_comparison.md).
The per-row CSV and the script that builds both reports are
[`per_prompt_comparison.csv`](benchmark-results/flash-attention-2026-10-21/per_prompt_comparison.csv)
and [`compare.py`](benchmark-results/flash-attention-2026-10-21/compare.py).
Raw full-suite logs are in
[`benchmark-results/flash-attention-2026-10-21/`](benchmark-results/flash-attention-2026-10-21/).

The table below is the 321-token long-context case, not a suite average.
Timings are milliseconds; negative deltas are faster than the previous log.

| Model | Custom prefill | Custom decode | cuBLAS prefill | cuBLAS decode | Output text |
|---|---:|---:|---:|---:|---|
| 1.5B | 251.18 → 253.21 (+0.8%) | 281.84 → 283.05 (+0.4%) | 36.77 → 36.99 (+0.6%) | 153.98 → 152.10 (-1.2%) | Identical |
| 3B | 488.56 → 488.70 (+0.0%) | 475.47 → 478.28 (+0.6%) | 61.00 → 60.30 (-1.1%) | 240.25 → 237.28 (-1.2%) | Identical |
| 7B | 1110.00 → 1110.00 (+0.0%) | 863.52 → 854.93 (-1.0%) | 106.05 → 107.99 (+1.8%) | 401.47 → 398.96 (-0.6%) | Identical |
| 14B | 2150.00 → 2150.00 (+0.0%) | 1720.00 → 1720.00 (+0.0%) | 224.88 → 231.10 (+2.8%) | 754.31 → 754.28 (-0.0%) | Identical |

Environment: Tesla V100-SXM2-32GB, CUDA 12.4, driver 550.144.03, FP16
projection weights and FP32 activations/attention. Final runs used GPU 4 for
all four models. Earlier 1.5B/3B/7B logs used GPU 1, while 14B used GPU 4.
Commands used the same flags as the previous per-prompt logs:

```bash
cargo run --release -- --gpu 4 --model-dir models/Qwen2.5-1.5B-Instruct \
  --max-tokens 16 --linear both --weight-format fp16
cargo run --release -- --gpu 4 --model-dir models/Qwen2.5-3B-Instruct \
  --max-tokens 16 --linear both --weight-format fp16
cargo run --release -- --gpu 4 --model-dir models/Qwen2.5-7B-Instruct \
  --max-tokens 16 --linear both --weight-format fp16
cargo run --release -- --gpu 4 --model-dir models/Qwen2.5-14B-Instruct \
  --max-tokens 16 --linear both --weight-format fp16
```

The comparison uses one timing pass per prompt with default GEMM prefill, as in
the historical files; it is not the median-of-three `--bench-prefill` test
above. All 72 backend/prompt outputs matched the earlier log text. Current
custom and cuBLAS token IDs matched for every prompt, with zero non-finite
logits. GPU 1 was fully occupied by other users during the final rerun; GPU 4
was initially idle, but the cluster is shared and single-pass measurements are
subject to run-to-run noise. A 257-token targeted prompt crossed the 256-key tile boundary in
prefill and continued at 258 positions in decode; it completed successfully
([log](benchmark-results/flash-attention-2026-10-21/tile-boundary-257tokens.log)).

### Extended long-context stress cases

The prompt suite now includes approximately 1K, 4K, and 8K token contexts.
Their actual token counts were 1,006, 4,036, and 8,076. The complete paired
per-model, per-backend table, including OOM and not-reached statuses, is in
[`long_context_comparison.md`](benchmark-results/flash-attention-long-context-2026-10-21/long_context_comparison.md).
Raw logs and the report generator are in the same directory.

On the shared Tesla V100-SXM2-32GB, the 1.5B, 3B, and 7B models completed all
three lengths on both the pre-FlashAttention commit and the FlashAttention
commit. At 8K, measured prefill was 10.9–14.9% lower for the custom backend
and 23.6–23.9% lower for cuBLAS; these are single-pass observations while GPU
3 had competing workloads, so they are directional rather than controlled
speedup claims. Decode changes ranged from -0.5% to +4.2% (custom) and
-2.3% to +4.2% (cuBLAS). Both 14B runs completed 1K and ran out of GPU memory
at 4K during custom prefill GEMM output allocation; 8K was not reached. The
full suite stops at that failure, so its later 14B/backend cells are explicitly
marked as not reached.

## CUTLASS FP16 causal prefill A/B (2026-10-21)

The CUTLASS FMHA path uses NVIDIA CUTLASS v3.9.2's fused multi-head-attention
example with online softmax and an SM70 configuration for V100. It is not the
FlashAttention kernel. The CUDA FlashAttention path remains selectable for A/B.
Both paths receive identical FP16 Q/K/V and an FP16 KV cache;
softmax/output accumulation is FP32. Model projections and residual-stream
activations remain unchanged. QKV projections are not fused. Decode continues
to use FlashAttention, reading the same FP16 cache in the FP16 attention mode.

The full per-prompt A/B measurements and correctness results are in
[`per_prompt_ab.csv`](benchmark-results/cutlass-prefill-2026-10-21/per_prompt_ab.csv).
The 12-prompt logs are archived for [1.5B](benchmark-results/cutlass-prefill-2026-10-21/prompt-suite-1.5B.log),
[3B](benchmark-results/cutlass-prefill-2026-10-21/prompt-suite-3B.log), and
the 7B [paired attempt](benchmark-results/cutlass-prefill-2026-10-21/prompt-suite-7B.log),
[Flash path](benchmark-results/cutlass-prefill-2026-10-21/prompt-suite-7B-custom.log),
and [CUTLASS path](benchmark-results/cutlass-prefill-2026-10-21/prompt-suite-7B-cutlass.log).
The standalone 7B runs complete all 12 prompts; the paired process hit a
shared-VRAM allocation failure at the 8K prompt while switching to CUTLASS.

For exact-context comparison, the program generated synthetic prompts at
exactly 1,024, 4,096, and 8,192 input tokens. Each path had one untimed warmup
and three timed full-model prefill runs; the CUDA stream was synchronized per
run and the median was reported. `--max-tokens 1` checks final logits without
timing decode. These are full prefill timings (linear layers plus attention),
not isolated attention-kernel timings. For 1.5B and 3B the linear backend was
cuBLAS; 7B used custom linear kernels because its cuBLAS 8K case ran out of
memory. The comparison within each row keeps that linear backend fixed. The
previous revision's FP32 FlashAttention/cache measurements are not a fair
baseline for this FP16 experiment, so no cross-revision speedup is inferred.

| Model | Tokens | Linear backend | CUDA FlashAttention prefill | CUTLASS FMHA prefill | FMHA speedup | Max logit diff | Output check |
|---|---:|---|---:|---:|---:|---:|---|
| Qwen2.5-1.5B | 1,024 | cuBLAS | 154.22 ms | 72.22 ms | 2.14x | 2.159e-2 | IDs identical (1/1) |
| Qwen2.5-1.5B | 4,096 | cuBLAS | 1,460 ms | 319.83 ms | 4.57x | 1.266e-2 | IDs identical (1/1) |
| Qwen2.5-1.5B | 8,192 | cuBLAS | 5,440 ms | 887.94 ms | 6.13x | 3.025e-2 | IDs identical (1/1) |
| Qwen2.5-3B | 1,024 | cuBLAS | 254.34 ms | 128.93 ms | 1.97x | 2.682e-2 | IDs identical (1/1) |
| Qwen2.5-3B | 4,096 | cuBLAS | 2,520 ms | 601.90 ms | 4.19x | 4.881e-2 | IDs identical (1/1) |
| Qwen2.5-3B | 8,192 | cuBLAS | 9,370 ms | 1,670 ms | 5.62x | 4.575e-2 | IDs identical (1/1) |
| Qwen2.5-7B | 1,024 | custom | 3,000 ms | 2,830 ms | 1.06x | 1.229e-2 | IDs identical (1/1) |
| Qwen2.5-7B | 4,096 | custom | 13,840 ms | 11,200 ms | 1.24x | 1.599e-2 | IDs identical (1/1) |
| Qwen2.5-7B | 8,192 | custom | 33,420 ms | 23,100 ms | 1.45x | 8.933e-3 | IDs identical (1/1) |

The speedup grows with sequence length in these runs, consistent with the
quadratic attention work becoming a larger portion of prefill. The timings do
not establish that either implementation is bandwidth-bound. Nsight Compute
was attempted, but the driver returned `ERR_NVGPUCTRPERM` and no kernels were
profiled ([log](benchmark-results/cutlass-prefill-2026-10-21/ncu-flash-1k.log)).
Kernel-level memory/compute counters are unavailable in this run. GPU 0 was a
shared Tesla V100-SXM2-32GB (CUDA 12.4, driver 550.144.03), so treat the
absolute times as observations from that run, not isolated-device guarantees.

The 7B paired `--linear both` suite hit OOM in cuBLAS while allocating its
FP16 input at 8K. In the paired custom run, FlashAttention finished that
prompt but the following CUTLASS pass hit OOM while allocating the vector-add
output. Each path completed the full 12-prompt suite when run separately; the
exact 8K synthetic A/B also completed on the custom linear backend. The 14B
FP16 checkpoint did not fit: loading failed at layer 28 while uploading the
MLP up-projection, before any prompt ran. The local 0.5B fixture is absent.

Reproduce the exact-context comparison (change model/backend according to the
table):

```bash
cargo run --release -- --gpu 0 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --weight-format fp16 --attention-format fp16 \
  --prefill-attention both --bench-prefill --bench-repeat 3 \
  --max-tokens 1 --linear cublas \
  --benchmark-contexts 1024,4096,8192
```

The 1.5B, 3B, and 7B exact-context logs are
[1.5B](benchmark-results/cutlass-prefill-2026-10-21/long-context-1.5B.log),
[3B](benchmark-results/cutlass-prefill-2026-10-21/long-context-3B.log), and
[7B custom](benchmark-results/cutlass-prefill-2026-10-21/long-context-7B-custom.log).
The 14B capacity attempt is captured
[here](benchmark-results/cutlass-prefill-2026-10-21/oom-14B.log).

## V100 fused GQA FlashAttention and CUTLASS FMHA naming (2026-10-24)

`--prefill-attention flash --attention-format f16` now selects an in-repo
V100-compatible FlashAttention kernel. Each CTA tiles four query-token
positions and every query head sharing one KV head, then streams 32-key K/V
tiles. It stages K for the QK matrix product, reuses that shared-memory buffer
for transposed V in the PV product, and maintains the FP32 online-softmax
statistics and output accumulator on chip. Volta WMMA performs QK and PV with
FP16 inputs and FP32 accumulation. Causal tiles beyond a CTA's last query are
skipped. The sequence-sized attention matrix is never materialized.

This is an in-repository implementation of the FlashAttention algorithm, not
Dao-AILab's official kernel. `--prefill-attention flash-legacy` exposes the
previous one-query online-softmax kernel for ablation. `cutlass-fmha` names the
CUTLASS v3.9.2 fused multi-head-attention example accurately; that path also
uses online softmax, but it is not this FlashAttention kernel. The new WMMA
FlashAttention path requires `--attention-format f16`; the existing default
FP32 mode is preserved and uses the one-query implementation.

### Exact-context A/B: Qwen2.5-1.5B

The table reports full-model GEMM-plus-attention prefill, with one warmup and
three synchronized timed runs per path; each cell is the median. Model weights,
Q/K/V, and KV cache were FP16, and cuBLAS was held fixed. These are not isolated
attention-kernel timings. All three paths generated the same token at each
context. The log includes the per-case max-logit differences against the new
FlashAttention path.

| Input tokens | Fused GQA FlashAttention | Legacy one-query | CUTLASS FMHA | Generated token IDs |
|---:|---:|---:|---:|---|
| 1,024 | 197.58 ms | 303.31 ms | 146.45 ms | Identical across all three |
| 4,096 | 1.27 s | 3.12 s | 644.60 ms | Identical across all three |
| 8,192 | 4.10 s | 11.58 s | 1.79 s | Identical across all three |

The fused GQA kernel is faster than the old one-query kernel in these long
contexts, while CUTLASS FMHA remains faster in this full-model comparison.
GPU 3 was shared during the run (utilization varied); these results are
directional and do not establish an isolated kernel speedup. The
[exact-context log](benchmark-results/flashattention-gqa-2026-10-24/contexts-1k-4k-8k-1.5B-q4-final-gpu3.log)
records model, flags, each result, logits, and token agreement.

### Full `BASE_PROMPTS.txt` suites

The runs below used the same FP16 attention/cache across `flash`,
`flash-legacy`, and `cutlass-fmha`; each log contains all 12 prompt timings and
per-prompt output comparisons. All paths generated identical token IDs for
every prompt.

| Model | Projection weights / linear | GQA heads per KV head | Hardware | Result |
|---|---|---:|---|---|
| Qwen2.5-1.5B | FP16 / custom + cuBLAS | 6 | V100 GPU 3 | 12/12 prompts completed on both linear paths; all IDs identical |
| Qwen2.5-3B | FP16 / custom + cuBLAS | 8 | V100 GPU 7 | 12/12 prompts completed on both linear paths; all IDs identical |
| Qwen2.5-7B | INT8 / custom | 7 | V100 GPU 4 | 12/12 prompts completed; all IDs identical |

The 7B run used INT8 projection weights because shared GPU memory was
insufficient for its FP16 resident weights; attention inputs and cache remained
FP16. `--linear both` attempts for 3B on GPU 3 and 7B on GPUs 7 and 3 hit OOM;
the 3B run was repeated successfully on GPU 7, while 7B completed with custom
linear only. These OOM attempts are preserved in the logs. The local 14B model
symlink points to a missing directory, so it was not available for this
revision. Raw logs:
[1.5B both linear](benchmark-results/flashattention-gqa-2026-10-24/prompt-suite-1.5B-both-linear-gpu3.log),
[3B both linear](benchmark-results/flashattention-gqa-2026-10-24/prompt-suite-3B-both-linear-gpu7.log),
[3B GPU 3 OOM attempt](benchmark-results/flashattention-gqa-2026-10-24/prompt-suite-3B-both-linear-gpu3.log),
[7B custom linear](benchmark-results/flashattention-gqa-2026-10-24/prompt-suite-7B-int8-gpu4.log),
[7B GPU 7 OOM attempt](benchmark-results/flashattention-gqa-2026-10-24/prompt-suite-7B-both-linear-int8-gpu7.log), and
[7B GPU 3 OOM attempt](benchmark-results/flashattention-gqa-2026-10-24/prompt-suite-7B-both-linear-int8-gpu3.log).

### Reproduce

Build and run the complete Cargo target set:

```bash
cargo build --release
cargo test --all-targets
```

Run all three attention paths on the 1.5B prompt suite:

```bash
cargo run --release -- --gpu 3 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --weight-format fp16 --attention-format fp16 \
  --prefill-attention all --max-tokens 16 --linear both
```

The 3B suite uses the same flags with `--gpu 7` and
`models/Qwen2.5-3B-Instruct`. For the 7B suite in the recorded shared-memory
environment:

```bash
cargo run --release -- --gpu 4 \
  --model-dir models/Qwen2.5-7B-Instruct \
  --weight-format int8 --attention-format fp16 \
  --prefill-attention all --max-tokens 16 --linear custom
```

Reproduce the exact 1K/4K/8K median comparison:

```bash
cargo run --release -- --gpu 3 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --weight-format fp16 --attention-format fp16 \
  --prefill-attention all --bench-prefill --bench-repeat 3 \
  --prefill gemm --max-tokens 1 --linear cublas \
  --benchmark-contexts 1024,4096,8192
```

The targeted 33-token run crosses the 32-key tile boundary and exercises a
partial four-query tile; its log is
[here](benchmark-results/flashattention-gqa-2026-10-24/smoke-33tokens-q4-gpu3.log).
All runs used a shared Tesla V100-SXM2-32GB with CUDA 12.4 and driver
550.144.03; see the linked logs for each prompt's timing and any system load
visible during execution.

The query-tiled FlashAttention-2 path added on 2026-12-03 is faster than this
fused GQA kernel at 4K–8K; see the FlashAttention-2 section below.

## Split-KV decode attention (2026-12-03)

Decode can have too few CTAs when each query head processes the whole cache
serially. The new split-KV path assigns one CTA per `(query head, 1,024-key
chunk)`. Each CTA writes its online-softmax maximum, denominator, and output
numerator; a second kernel merges those partial results with the stable
log-sum-exp identity. `--decode-attention baseline` selects the previous
one-CTA-per-query-head kernel, `split-kv` forces split-KV at every length, and
the default `auto` selects split-KV once the cache has at least 2,048 tokens.
The threshold preserves the old path where there is little work to divide.

### Isolated decode-attention comparison

Command:

```bash
cargo run --release --example attention_decode_split_kv_bench -- 1 50
```

This benchmark uses Qwen2.5-0.5B's `(14 Q heads, 2 KV heads, head_dim 64)`
shape, deterministic FP32 input, 50 invocations per sample, five warmup calls
per path, and five alternating baseline/split-KV measurement rounds. Each
sample includes the public `AttentionKernel` call, device allocations and
launches, and a stream synchronization; the median of five per-call samples
is reported. The max difference is measured between the two final output
vectors for each sequence length.

Environment: Tesla V100-SXM2-32GB, GPU 1, CUDA 12.4, driver 550.144.03. GPU 1
had 6 MiB reported use and 0% utilization before and after the runs. The other
devices were shared, but the measured GPU was idle.

| Cache tokens | Baseline ms | Split-KV ms | Speedup | Max abs output diff |
|---:|---:|---:|---:|---:|
| 1,023 | 0.1183 | 0.1240 | 0.95x | 0.000e0 |
| 1,024 | 0.1150 | 0.1129 | 1.02x | 0.000e0 |
| 1,025 | 0.1091 | 0.1132 | 0.96x | 0.000e0 |
| 2,048 | 0.2091 | 0.1136 | 1.84x | 5.239e-10 |
| 4,096 | 0.3840 | 0.1067 | 3.60x | 3.492e-10 |
| 8,192 | 1.2019 | 0.1691 | 7.11x | 2.474e-10 |

The single-layer benchmark identifies the 2K crossover for this shape and
supports the `auto` threshold. The 1,023- and 1,025-token cases are about
4–5% slower with forced split-KV; automatic dispatch leaves them on baseline.

### Full-model synthetic-context comparison

The same exact synthetic prompts were run at 1,023, 1,024, 1,025, 2,048,
4,096, and 8,192 input tokens with both decode implementations. Each run
generated 16 tokens (15 decode steps), except that early EOS can shorten
generation in the built-in prompt suite. Prefill used GEMM with median-of-three
prefill timing; the table reports end-to-end decode duration for all 15 steps,
including every model layer and allocation. All six generated output texts
matched between paths for both FP32 and FP16 attention/cache.

| Input tokens | Attention/cache | Baseline decode ms | Split-KV decode ms | Speedup |
|---:|---|---:|---:|---:|
| 1,023 | FP32 | 144.29 | 147.22 | 0.98x |
| 1,024 | FP32 | 144.01 | 145.78 | 0.99x |
| 1,025 | FP32 | 144.51 | 145.88 | 0.99x |
| 2,048 | FP32 | 200.41 | 148.21 | 1.35x |
| 4,096 | FP32 | 309.02 | 149.08 | 2.07x |
| 8,192 | FP32 | 526.70 | 152.94 | 3.44x |
| 1,023 | FP16 | 146.88 | 148.64 | 0.99x |
| 1,024 | FP16 | 146.06 | 147.68 | 0.99x |
| 1,025 | FP16 | 147.13 | 148.70 | 0.99x |
| 2,048 | FP16 | 200.01 | 149.66 | 1.34x |
| 4,096 | FP16 | 306.48 | 149.92 | 2.04x |
| 8,192 | FP16 | 520.22 | 155.17 | 3.35x |

These are single-run full-model decode timings on Qwen2.5-0.5B-Instruct
(24 layers, 14 query heads, 2 KV heads), custom F32 projection weights, on the
same idle V100 GPU 1. The six context lengths are each a separate invocation;
the repeated prefill median is only a setup consistency check and is not part
of the decode figure.

### `BASE_PROMPTS.txt` suite

The complete 12-prompt suite ran on the same 0.5B model with `--linear both`,
FP32 attention/cache, and `--max-tokens 16`. Baseline and forced split-KV
produced identical decoded output text for all 24 prompt/backend results. In
each run, custom and cuBLAS generated identical token IDs on every prompt;
all finite-logit counts were zero. The per-prompt table reports decode time in
milliseconds as baseline / forced split-KV. Short prompts stay under the
2,048-token auto threshold; the longer cases demonstrate the change when
decode attention actually crosses it.

| Prompt | Input tokens | Generated / steps | Custom baseline / forced split / auto ms | cuBLAS baseline / forced split / auto ms |
|---|---:|---:|---:|---:|
| 1 - Tiny context | 33 | 13 / 13 | 80.05 / 82.86 / 85.81 | 84.95 / 76.37 / 76.74 |
| 2 - Short context | 45 | 16 / 15 | 93.98 / 95.86 / 93.01 | 88.22 / 89.08 / 81.39 |
| 3 - Medium context | 154 | 16 / 15 | 98.79 / 101.98 / 98.35 | 88.26 / 90.23 / 89.65 |
| 4 - Long context | 321 | 16 / 15 | 108.31 / 111.46 / 106.96 | 94.27 / 94.44 / 92.56 |
| 5 - Long context with repeated structure | 282 | 16 / 15 | 105.55 / 108.63 / 104.97 | 100.40 / 94.22 / 92.63 |
| 6 - Multi-step arithmetic | 56 | 16 / 15 | 93.33 / 96.96 / 94.19 | 93.06 / 95.59 / 88.84 |
| 7 - Compare totals | 73 | 16 / 15 | 96.24 / 97.43 / 94.80 | 89.27 / 93.97 / 88.14 |
| 8 - Exact format | 73 | 16 / 15 | 94.32 / 97.63 / 95.09 | 90.62 / 91.24 / 92.15 |
| 9 - Time extraction | 78 | 16 / 15 | 95.05 / 97.10 / 94.77 | 95.92 / 94.14 / 84.37 |
| 10 - Approximately 1K-token context | 1,006 | 1 / 1 | 9.89 / 9.95 / 9.81 | 8.79 / 8.93 / 8.86 |
| 11 - Approximately 4K-token context | 4,036 | 1 / 1 | 21.05 / 10.68 / 10.66 | 20.05 / 9.77 / 9.73 |
| 12 - Approximately 8K-token context | 8,076 | 2 / 2 | 72.31 / 23.58 / 23.91 | 70.32 / 21.48 / 21.21 |

For the default `auto` mode, a separate full suite completed all 12 prompts;
all 24 decoded texts matched the baseline, and custom/cuBLAS token IDs matched
within each prompt. `auto` uses the baseline on prompts 1–10 and split-KV on
prompts 11–12 in this model run. The table reports each mode's single-run
decode timing, including the normal run-to-run noise. Raw logs contain the full command output,
per-prompt output, timing, token agreement, and finite-logit checks:

- [isolated kernel comparison](benchmark-results/split-kv-decode-2026-12-03/kernel-microbench-f32.log)
- [synthetic contexts, FP32 baseline](benchmark-results/split-kv-decode-2026-12-03/contexts-baseline-f32.log)
- [synthetic contexts, FP32 split-KV](benchmark-results/split-kv-decode-2026-12-03/contexts-splitkv-f32.log)
- [synthetic contexts, FP16 baseline](benchmark-results/split-kv-decode-2026-12-03/contexts-baseline-f16.log)
- [synthetic contexts, FP16 split-KV](benchmark-results/split-kv-decode-2026-12-03/contexts-splitkv-f16.log)
- [built-in prompt suite, baseline](benchmark-results/split-kv-decode-2026-12-03/prompt-suite-baseline-f32.log)
- [built-in prompt suite, split-KV](benchmark-results/split-kv-decode-2026-12-03/prompt-suite-splitkv-f32.log)
- [built-in prompt suite, auto](benchmark-results/split-kv-decode-2026-12-03/prompt-suite-auto-f32.log)

The dispatch threshold was also exercised at the exact transition. With
`--max-tokens 2`, input lengths 2,047, 2,048, and 2,049 yield first decode
cache lengths 2,048, 2,049, and 2,050, respectively. Auto completed all three
cases and produced the same output text as baseline in every case; the first
uses baseline and the latter two use split-KV. These one-step timings are too
short for a useful performance comparison, so they are correctness/dispatch
checks only. Logs:
[baseline](benchmark-results/split-kv-decode-2026-12-03/auto-threshold-baseline-f32.log),
[auto](benchmark-results/split-kv-decode-2026-12-03/auto-threshold-auto-f32.log).

Reproduce the context boundary runs and prompt suites with:

```bash
cargo run --release -- --gpu 1 \
  --model-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-0.5B-Instruct \
  --benchmark-contexts 1023,1024,1025,2048,4096,8192 \
  --bench-prefill --bench-repeat 3 --max-tokens 16 --linear custom \
  --decode-attention baseline
cargo run --release -- --gpu 1 \
  --model-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-0.5B-Instruct \
  --benchmark-contexts 1023,1024,1025,2048,4096,8192 \
  --bench-prefill --bench-repeat 3 --max-tokens 16 --linear custom \
  --decode-attention split-kv
cargo run --release -- --gpu 1 \
  --model-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-0.5B-Instruct \
  --max-tokens 16 --linear both --decode-attention baseline
cargo run --release -- --gpu 1 \
  --model-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-0.5B-Instruct \
  --max-tokens 16 --linear both --decode-attention split-kv
```

Only the 0.5B fixture was available at the start of this change; the larger
snapshots were then downloaded and measured as documented below. Timing tables
are one full-model pass per path and can vary with load, while isolated kernel
samples use an alternating median protocol.

## Split-KV on larger Qwen2.5 checkpoints (2026-12-03)

After the 0.5B run, I downloaded and validated Qwen2.5-1.5B, 3B, 7B, and 14B
snapshots; pinned revisions and disk locations are listed in
[`MODEL_CHECKPOINTS.md`](MODEL_CHECKPOINTS.md). All runs used Tesla
V100-SXM2-32GB GPU 1, CUDA 12.4, driver 550.144.03, FP32 Q/K/V and KV cache,
`--max-tokens 16`, and the same `BASE_PROMPTS.txt` suite. The 1.5B and 3B
models used F32 projection weights and both custom/cuBLAS linear backends;
7B and 14B used INT8 projection weights and the custom linear backend to fit
the 32 GB GPU. Baseline/auto runs were separate processes run serially on GPU
1. Prompt timings include all model layers but exclude checkpoint loading and
prefill. Each timing is one run and may include normal GPU timing variation.

Auto matched baseline decoded text on all 48 model/prompt cases. All 1.5B/3B
cases reported identical custom/cuBLAS token IDs within each run and zero
non-finite logits. The INT8 7B/14B runs used only custom linear and completed
all prompts successfully; those single-backend runs do not report the
cross-backend logit finite-value check. The per-prompt CSV records prompt name and input
length, generated/decode steps, baseline and auto decode ms, speed ratio, and
output comparison; the raw logs preserve complete outputs and CLI commands.

| Model | Projection weights / linear backend | Prompt 11, 4,036 tokens, baseline → auto | Prompt 12, 8,076 tokens, baseline → auto | Output match |
|---|---|---:|---:|---|
| Qwen2.5-1.5B | F32 / custom + cuBLAS | 56.27 → 35.24 ms (1.60x) | 89.38 → 42.16 ms (2.12x) | 12/12 prompts |
| Qwen2.5-3B | F32 / custom + cuBLAS | 42.89 → 29.95 ms (1.43x) | 67.46 → 36.25 ms (1.86x) | 12/12 prompts |
| Qwen2.5-7B | INT8 / custom | 568.13 → 415.13 ms (1.37x) | 791.43 → 434.27 ms (1.82x) | 12/12 prompts |
| Qwen2.5-14B | INT8 / custom | 1,040.00 → 779.14 ms (1.34x) | 585.39 → 407.59 ms (1.44x) | 12/12 prompts |

Short prompt decode times were effectively unchanged by auto dispatch, with
all per-prompt values in
[`other-model-per-prompt.csv`](benchmark-results/split-kv-decode-2026-12-03/other-model-per-prompt.csv).
Prompts 11 and 12 start past the 2,048-token cache threshold, so auto selects
split-KV on those cases. Prompt 10 starts at 1,006 tokens and generally stays
on baseline; generation that crosses the threshold is dispatched dynamically.

The isolated attention benchmark was also rerun with each model's GQA head
shape, using deterministic F32 inputs, 50 invocations/sample, five warmup
calls, five alternating samples per path, and median per-call duration. The
public attention call includes scratch/output allocation, launch, and stream
synchronization. Differences are max absolute output error.

| Model shape (Q / KV / D) | Cache | Baseline ms | Split-KV ms | Speedup | Max abs diff |
|---|---:|---:|---:|---:|---:|
| 1.5B (12 / 2 / 128) | 1,023 | 0.1202 | 0.1296 | 0.93x | 0 |
|  | 1,024 | 0.1196 | 0.1296 | 0.92x | 0 |
|  | 1,025 | 0.1217 | 0.1299 | 0.94x | 0 |
|  | 2,048 | 0.2135 | 0.1193 | 1.79x | 4.729e-10 |
|  | 4,096 | 0.5272 | 0.1467 | 3.59x | 4.329e-10 |
|  | 8,192 | 1.0433 | 0.1525 | 6.84x | 3.165e-10 |
| 3B (16 / 2 / 128) | 1,023 | 0.1205 | 0.1291 | 0.93x | 0 |
|  | 1,024 | 0.1200 | 0.1287 | 0.93x | 0 |
|  | 1,025 | 0.1217 | 0.1292 | 0.94x | 0 |
|  | 2,048 | 0.2138 | 0.1194 | 1.79x | 4.729e-10 |
|  | 4,096 | 0.5517 | 0.1468 | 3.76x | 4.329e-10 |
|  | 8,192 | 1.0456 | 0.1555 | 6.72x | 3.165e-10 |
| 7B (28 / 4 / 128) | 1,023 | 0.1036 | 0.1113 | 0.93x | 0 |
|  | 1,024 | 0.1032 | 0.1113 | 0.93x | 0 |
|  | 1,025 | 0.1036 | 0.1111 | 0.93x | 0 |
|  | 2,048 | 0.2654 | 0.1455 | 1.82x | 4.293e-10 |
|  | 4,096 | 0.5238 | 0.1525 | 3.44x | 4.293e-10 |
|  | 8,192 | 1.0367 | 0.1687 | 6.14x | 3.129e-10 |
| 14B (40 / 8 / 128) | 1,023 | 0.1374 | 0.1451 | 0.95x | 0 |
|  | 1,024 | 0.1368 | 0.1443 | 0.95x | 0 |
|  | 1,025 | 0.1388 | 0.1453 | 0.96x | 0 |
|  | 2,048 | 0.2652 | 0.1465 | 1.81x | 8.367e-10 |
|  | 4,096 | 0.5218 | 0.1590 | 3.28x | 5.675e-10 |
|  | 8,192 | 1.0361 | 0.3118 | 3.32x | 3.929e-10 |

The measured 2K crossover held for every tested head shape. Below 2K, forced
split-KV costs roughly 4–8% for these larger shapes; at 2K it is 1.79–1.82x
faster and remains faster through 8K. The 14B 8K split result is slower than
the other shapes but still 3.32x faster than its one-CTA baseline. This
supports keeping the current 2,048-token auto threshold on V100 for these
four GQA shapes; it does not establish a threshold for other GPUs.

Reproduce a prompt pair with this pattern (set projection weight format and
linear backend to match the model configuration above):

```bash
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-3B-Instruct \
  --weight-format f32 --max-tokens 16 --linear both \
  --decode-attention baseline
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-3B-Instruct \
  --weight-format f32 --max-tokens 16 --linear both \
  --decode-attention auto
```

Per-shape isolated logs are
[`1.5B`](benchmark-results/split-kv-decode-2026-12-03/kernel-microbench-qwen2.5-1.5b-f32.log),
[`3B`](benchmark-results/split-kv-decode-2026-12-03/kernel-microbench-qwen2.5-3b-f32.log),
[`7B`](benchmark-results/split-kv-decode-2026-12-03/kernel-microbench-qwen2.5-7b-f32.log), and
[`14B`](benchmark-results/split-kv-decode-2026-12-03/kernel-microbench-qwen2.5-14b-f32.log).
The prompt suite logs are in the same directory as
`prompt-suite-qwen2.5-{1.5b,3b,7b,14b}-{baseline,auto}-{f32,int8}.log`.

### Prefill control runs

To check whether decode-attention dispatch affected prefill, I ran
`--benchmark-contexts 1023,2048,4096,8192 --bench-prefill --bench-repeat 3`
in baseline and auto modes on all four downloaded checkpoints. The timed
quantity is the median of three GEMM+attention prefill calls; `--max-tokens 16`
was used for 1.5B/3B/7B and `--max-tokens 1` for 14B to keep that very large
model's run focused on prefill. Runs used custom linear, FP32 Q/K/V and cache,
F32 projection weights on 1.5B/3B, and INT8 projection weights on 7B/14B.
All used GPU 1 on the V100-SXM2-32GB, CUDA 12.4, driver 550.144.03.

Each cell is baseline / auto prefill median in milliseconds:

| Model / projection weights | 1,023 tokens | 2,048 tokens | 4,096 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B / F32 | 720.45 / 721.36 | 1,580 / 1,580 | 3,720 / 3,720 | 10,350 / 10,340 |
| Qwen2.5-3B / F32 | 1,420 / 1,410 | 2,970 / 2,970 | 6,870 / 6,860 | 18,450 / 18,460 |
| Qwen2.5-7B / INT8 | 2,950 / 2,950 | 6,230 / 6,230 | 13,600 / 13,600 | 33,760 / 33,760 |
| Qwen2.5-14B / INT8 | 6,360 / 6,350 | 12,950 / 12,950 | 29,280 / 29,270 | 74,150 / 74,150 |

Auto prefill medians were within 0.7% of baseline across the 16 cases, which
is consistent with ordinary run-to-run timing variation and confirms that
the decode dispatch does not change the prefill implementation. The custom
output text matched baseline at all 16 contexts. The 14B run generated one
next token directly from prefill with zero decode steps; the other models also
ran the requested 16-token cap, so their logs include separate decode timing.
At contexts beyond the threshold, those decode times show the split-KV gain;
the prefill medians remain unchanged.

The per-context CSV includes prefill medians and deltas, decode times,
generation counts, and output comparisons:
[`prefill-context-comparison.csv`](benchmark-results/split-kv-decode-2026-12-03/prefill-context-comparison.csv).
Raw output is archived in
[`prefill-contexts-qwen2.5-1.5b-baseline-f32.log`](benchmark-results/split-kv-decode-2026-12-03/prefill-contexts-qwen2.5-1.5b-baseline-f32.log),
[`prefill-contexts-qwen2.5-1.5b-auto-f32.log`](benchmark-results/split-kv-decode-2026-12-03/prefill-contexts-qwen2.5-1.5b-auto-f32.log),
and matching baseline/auto logs for 3B, 7B, and 14B in that directory.

## Split-KV attention for GEMM prefill

This change adds an optional split-KV implementation for causal GEMM prefill.
It divides each query row's key/value range into 2,048-token chunks, computes
partial online-softmax outputs independently, then merges the partials with
the same numerically stable online-softmax rule. Query rows are grouped in
tiles of 256, which bounds temporary partial-output and statistics storage.
FP32 and FP16 Q/K/V/cache formats are supported. The existing FlashAttention
GEMM prefill remains the default; choose the new path with
`--prefill-attention split-kv`, or compare it against Flash with
`--prefill-attention flash-vs-split-kv`.

### Measurement setup and result

Measurements used Tesla V100-SXM2-32GB GPU 1, CUDA 12.4, driver 550.144.03.
The two paths received identical input tokens and weights. Context benchmarks
used custom linear, `--prefill gemm`, `--max-tokens 1`, and
`--bench-prefill --bench-repeat 3`; the reported time is the median prefill
call. Q/K/V and cache were FP32 except for the explicitly labeled 0.5B FP16
run. Projection weights were F32 for 0.5B/1.5B/3B and INT8 for 7B/14B.
The generated token comparison checks the post-prefill next token. No
non-finite logits occurred.

Each cell is Flash / split-KV median latency. The last column is max absolute
logit difference and generated token agreement for that input length.

| Model / format | Context | Flash / split-KV | Flash/split | Max logit diff; token agreement |
|---|---:|---:|---:|---|
| Qwen2.5-0.5B / F32 | 1,023 | 237.00 / 240.82 ms | 0.98x | 0; same |
|  | 2,047 | 622.97 / 632.53 ms | 0.98x | 0; same |
|  | 2,048 | 622.31 / 633.08 ms | 0.98x | 0; same |
|  | 2,049 | 627.80 / 639.57 ms | 0.98x | 2.134e-5; same |
|  | 4,096 | 1.75 / 1.80 s | 0.97x | 5.698e-5; same |
|  | 8,192 | 5.80 / 5.95 s | 0.98x | 4.756e-4; same |
| Qwen2.5-1.5B / F32 | 1,023 | 720.47 / 726.60 ms | 0.99x | 0; same |
|  | 2,047 | 1.58 / 1.61 s | 0.98x | 0; same |
|  | 2,048 | 1.58 / 1.61 s | 0.98x | 0; same |
|  | 2,049 | 1.62 / 1.65 s | 0.98x | 2.670e-5; same |
|  | 4,096 | 3.72 / 3.76 s | 0.99x | 7.105e-5; same |
|  | 8,192 | 10.34 / 10.10 s | 1.02x | 1.665e-4; same |
| Qwen2.5-3B / F32 | 2,047 | 2.97 / 3.01 s | 0.99x | 0; same |
|  | 2,048 | 2.97 / 3.02 s | 0.98x | 0; same |
|  | 2,049 | 3.01 / 3.07 s | 0.98x | 6.723e-5; same |
|  | 8,192 | 18.41 / 17.96 s | 1.03x | 6.643e-5; same |
| Qwen2.5-7B / INT8 | 2,047 | 6.23 / 6.27 s | 0.99x | 0; same |
|  | 2,048 | 6.23 / 6.27 s | 0.99x | 0; same |
|  | 2,049 | 6.32 / 6.37 s | 0.99x | 1.259e-4; same |
|  | 8,192 | 33.73 / 33.01 s | 1.02x | 9.675e-4; same |
| Qwen2.5-14B / INT8 | 2,047 | 12.95 / 13.03 s | 0.99x | 0; same |
|  | 2,048 | 12.95 / 13.03 s | 0.99x | 0; same |
|  | 2,049 | 13.12 / 13.22 s | 0.99x | 9.394e-5; same |
|  | 8,192 | 74.15 / 72.48 s | 1.02x | 2.975e-4; same |

The 0.5B FP16 run completed at 2,047, 2,048, 2,049, 4,096, and 8,192
tokens. Flash / split-KV times were 425.17/625.82, 426.37/627.16,
429.17/634.94, 945.88/1,770, and 2,450/5,910 ms. Output tokens agreed and
logits were finite, but max logit error reached 0.1939 at 8K; this generic
split kernel was 1.47–2.44x slower than the existing FP16 fused GQA prefill,
so FP16 users should retain Flash.

For FP32, the split path was within a few percent of Flash in the measured
cases, with small wins at some 8K shapes and small losses elsewhere. It did
not establish a reliable performance win or a crossover threshold. Keep it
opt-in and leave the existing Flash path as the default. The 0.5B FP16 result
also argues against automatically selecting this generic implementation for
FP16.

The complete `BASE_PROMPTS.txt` end-to-end suite was run with
`--max-tokens 16 --linear both` on 0.5B/1.5B/3B using F32 weights and on
7B/14B using INT8 weights (custom linear only for the memory-constrained
7B/14B runs). Decode attention was pinned to `baseline` to isolate prefill.
All 12 prompts completed on each model, generated token IDs matched between
Flash and split-KV, and all reported logits were finite. For the long
prompts, Flash / split-KV prefill times were:

| Model | Linear backend | ~4K prompt (ms) | ~8K prompt (ms) | Prompt token agreement |
|---|---|---:|---:|---:|
| Qwen2.5-0.5B / F32 | custom / cuBLAS | 1,720 / 1,770; 1,320 / 1,360 | 5,890 / 5,820; 5,080 / 5,000 | 12/12 per backend |
| Qwen2.5-1.5B / F32 | custom / cuBLAS | 3,670 / 3,710; 2,000 / 2,050 | 10,140 / 9,920; 6,780 / 6,590 | 12/12 per backend |
| Qwen2.5-3B / F32 | custom / cuBLAS | 6,790 / 6,850; 3,750 / 3,810 | 18,090 / 17,640; 12,220 / 11,780 | 12/12 per backend |
| Qwen2.5-7B / INT8 | custom | 13,480 / 13,550 | 33,170 / 32,500 | 12/12 |
| Qwen2.5-14B / INT8 | custom | 28,990 / 29,220 | 72,780 / 71,330 | 12/12 |

These are one-run per-prompt timings, not the three-repeat context benchmark.
The raw context and prompt logs are archived under
[`benchmark-results/split-kv-decode-2026-12-03`](benchmark-results/split-kv-decode-2026-12-03).

Reproduce the complete prompt A/B for the F32 models with:

```bash
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-3B-Instruct \
  --weight-format f32 --max-tokens 16 --linear both \
  --decode-attention baseline --prefill-attention flash-vs-split-kv
```

For 7B/14B use `--weight-format int8 --linear custom` and the matching model
directory; for the FP16 context comparison add `--attention-format f16`.

Reproduce a context A/B with:

```bash
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-3B-Instruct \
  --weight-format f32 --max-tokens 1 --linear custom \
  --benchmark-contexts 2047,2048,2049,4096,8192 --bench-prefill \
  --bench-repeat 3 --prefill gemm \
  --prefill-attention flash-vs-split-kv
```

Because decode and prefill share the online-softmax split helper, I also ran
the full 12-prompt suite on Qwen2.5-0.5B with FP32 weights, custom linear,
Flash prefill, and `--max-tokens 4`, once with `--decode-attention baseline`
and once with `--decode-attention split-kv`. Generated text matched on all
12 prompts, including the 1K/4K/8K cases that exercise multiple decode KV
chunks. Raw runs are
[`decode-helper-regression-baseline.log`](benchmark-results/split-kv-decode-2026-12-03/decode-helper-regression-baseline.log)
and
[`decode-helper-regression-split-kv.log`](benchmark-results/split-kv-decode-2026-12-03/decode-helper-regression-split-kv.log).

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
[`benchmark-results/flash-v2-prefill-2026-12-03`](benchmark-results/flash-v2-prefill-2026-12-03).

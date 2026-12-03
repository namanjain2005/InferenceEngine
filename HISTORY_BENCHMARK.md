# Git history review and per-case benchmark

Reviewed the relevant attention, prefill, and benchmark history through
`dd79689` (2026-10-24), including the attention experiment branches. This file
groups the larger changes, records which evidence exists for each group, and
gives the latest complete per-prompt run. `BENCHMARK.md` remains the source for
the historical prefill and backend comparison tables; it has prompt-by-prompt
results for the 0.5B, 1.5B, and 3B models at those milestones.

## Major changes in the history

| Commits | Change | Evidence and per-test status |
|---|---|---|
| `78386ae`, `fbb9d40`, `28aface` | Rust project, first unit check, Qwen2.5-0.5B CPU inference, CUDA setup, safetensors, tokenizer | The original `compute_sum` unit test was later removed; current `cargo test --all-targets` at that historical revision had no Rust tests. Model loading and inference are exercised by the current full prompt suite below. |
| `cdf15cb`, `d9e1c59` | Remove generated model/build artifacts from Git; small safetensors test adjustment | Repository hygiene and test-fixture maintenance; no performance behavior to benchmark. |
| `8bf4586`, `e8dc505`, `663b115`, `ab059f9` | Batched CUDA linear plus attention, RMSNorm, SwiGLU, vector ops; then reduce host/device copies | No archived per-commit timing per prompt. Current all-prompt correctness and timings are below. Later prefill tables quantify the batched GEMV path. |
| `86bb70d`, `8f96270`, `a84415b`, `5ec2ab3`, `c3054ad`, `3c31837` | CUDA launch/synchronization fixes; parallel attention softmax and warp reductions; tiled linear input | These are correctness and kernel performance changes. The current long-context prompt cases 4 and 5 complete with finite logits and matching backends; older per-commit comparisons are not present. |
| `225e05b`, `c888479`, `6ce357c`, `d2dfbb3` | Run the built-in prompt set and improve prompts/output/error reporting | The complete suite is the nine cases in the tables below. All nine pass on current `main`. |
| `e6b6999`, `0e655a7`, `5db359d`, `4a15196`, `214ffee` (attention experiment branches) | Try attention-before-softmax / attention-after-softmax variants, add comparison prompts, run all prompts, tile linear inputs | These branches establish parallel kernel experiments and prompt coverage. No per-branch timing tables were checked in; see `BENCHMARK.md` for the later measured prefill milestones. |
| `c615f10`, `b84fd45`, `678b2ce` | Qwen family backend, sharded checkpoints, GPU argmax, expanded prompt coverage | `--check-model` passes for both available fixtures (1.5B and 3B). The full nine-prompt suite passes on both available models below. The 0.5B fixture is missing locally. |
| `03990c8`, `9c20188`, `bab988f` | Blocked GEMM prefill plus fair warmup, same-work baseline, interleaved median-of-3 | Historical per-prompt measurements were recorded in BENCHMARK.md at that milestone (see git history); at 321 tokens, loop-to-GEMM was 24.1x (0.5B), 16.2x (1.5B), and 13.7x (3B). Current measurements are in the relevant result sections below. |
| `a942365`, `012db43`, `6522082`, `7ac105d`, `e0bf0b5` | cuBLAS backend, same-prompt comparison, non-finite reporting, GEMV decode | Historical per-prompt custom/cuBLAS timings and generated-token agreement were recorded in BENCHMARK.md at that milestone (see git history). Current runs compare both backends in the relevant result sections below. |
| `0b4f3e3`, `633e30c`, `d7de285` | Pad attention shared memory; fix softmax shared-memory race; document sanitizer and backend findings | The captured-input race check (15/60 NaN-producing launches before the barrier, 0/80 after) and long-prompt regression evidence were recorded at that milestone; see git history and archived logs. Current prompts 4 and 5 pass with zero non-finite logits. |
| `c923c74` | Geometric KV-cache growth and cache reuse in prefill benchmark | A separate 2070-token prompt crossed the 2048-token initial capacity, completed prefill, and exited successfully; details below. |

The history contains small documentation, prompt, and bug-fix commits in
addition to these groups; they are included above rather than reported as
separate performance claims. Timings cannot be attributed to every historical
commit: most commits predate a stable per-prompt harness, and
replaying arbitrary old revisions would mix changes in prompts, kernels,
checkpoints, compiler output, and measurement methods. Per-case historic
comparisons that can be reproduced from checked-in evidence are kept in this
file and raw logs archived in
[InferenceEngineLogs](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/);
`BENCHMARK.md` focuses on the current setup.

## Current full-suite run

Command:

```bash
cargo run --release -- --gpu 4 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --max-tokens 16 --bench-prefill --bench-repeat 3 --linear both
```

Environment: Tesla V100-SXM2-32GB, CUDA driver 550.144.03 / CUDA 12.4,
f32, shared GPU 4. GPU activity changed during the run, so these timings are a
snapshot, not an isolated performance claim. The application ran all nine
prompts through both backends; generated token IDs matched on every case and
all reported non-finite counts were zero. The table reports milliseconds.
The CLI warms up, interleaves paths, and reports median-of-three prefill runs.

### Prefill by prompt and backend

| Prompt | Input tokens | Custom loop | Custom batched GEMV | Custom GEMM | cuBLAS loop | cuBLAS batched GEMV | cuBLAS GEMM | Tokens identical |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Tiny context | 33 | 382.64 | 199.87 | 103.15 | 309.85 | 21.75 | 21.74 | 13/13 |
| Short context | 45 | 522.91 | 274.41 | 103.65 | 422.76 | 22.18 | 22.11 | 16/16 |
| Medium context | 154 | 1820 | 957.47 | 145.47 | 1480 | 51.92 | 54.04 | 16/16 |
| Long context | 321 | 3870 | 2010 | 251.91 | 3170 | 92.76 | 93.22 | 16/16 |
| Long context, repeated structure | 282 | 3390 | 1760 | 210.20 | 2760 | 84.92 | 84.53 | 16/16 |
| Multi-step arithmetic | 56 | 651.83 | 343.65 | 104.14 | 528.25 | 22.49 | 22.53 | 16/16 |
| Compare totals | 73 | 851.46 | 450.67 | 114.74 | 689.54 | 31.32 | 31.32 | 16/16 |
| Exact format | 73 | 848.13 | 450.66 | 114.70 | 689.10 | 31.37 | 31.36 | 16/16 |
| Time extraction | 78 | 910.67 | 481.30 | 114.95 | 737.29 | 31.74 | 31.78 | 16/16 |

Values printed in seconds were converted to milliseconds. The custom GEMM
column is also the custom backend's selected prefill duration; the cuBLAS GEMM
column is the cuBLAS backend's selected prefill duration.

### Decode by prompt and backend

| Prompt | Custom decode ms | cuBLAS decode ms | Max abs difference in prefill logits | Non-finite logits (custom/cuBLAS) |
|---|---:|---:|---:|---:|
| Tiny context | 169.57 | 140.17 | 1.029e-4 | 0 / 0 |
| Short context | 196.30 | 162.24 | 1.020e-4 | 0 / 0 |
| Medium context | 201.63 | 167.84 | 6.151e-5 | 0 / 0 |
| Long context | 209.63 | 177.41 | 6.104e-5 | 0 / 0 |
| Long context, repeated structure | 207.88 | 174.80 | 5.245e-5 | 0 / 0 |
| Multi-step arithmetic | 197.18 | 163.38 | 5.722e-5 | 0 / 0 |
| Compare totals | 197.90 | 163.62 | 8.821e-5 | 0 / 0 |
| Exact format | 197.38 | 165.06 | 9.727e-5 | 0 / 0 |
| Time extraction | 198.24 | 164.45 | 1.030e-4 | 0 / 0 |

`max_tokens=16`; the tiny-context case stopped after 13 tokens. Decode times are
per generation, with the output's decode-step count printed by the application.

The same nine-prompt suite also passed on the available 3B checkpoint, using:

```bash
./target/release/Engine --gpu 4 \
  --model-dir models/Qwen2.5-3B-Instruct \
  --max-tokens 16 --linear both
```

This run reports single-pass prompt timings rather than the repeated prefill
microbenchmark. Both backends generated identical tokens for all nine prompts,
with zero non-finite logits. Times are milliseconds; GPU 4 was shared.

| Prompt | Input tokens | Custom prefill | Custom decode | cuBLAS prefill | cuBLAS decode | Tokens identical |
|---|---:|---:|---:|---:|---:|---|
| Tiny context | 33 | 181.83 | 251.75 | 40.96 | 209.89 | 11/11 |
| Short context | 45 | 184.37 | 344.02 | 41.82 | 287.28 | 16/16 |
| Medium context | 154 | 265.69 | 350.48 | 87.66 | 295.37 | 16/16 |
| Long context | 321 | 483.38 | 361.13 | 181.60 | 307.95 | 16/16 |
| Long context, repeated structure | 282 | 397.97 | 359.24 | 150.74 | 303.80 | 16/16 |
| Multi-step arithmetic | 56 | 185.60 | 344.85 | 42.35 | 288.50 | 16/16 |
| Compare totals | 73 | 203.28 | 344.75 | 57.84 | 288.74 | 16/16 |
| Exact format | 73 | 202.87 | 344.89 | 57.82 | 288.32 | 16/16 |
| Time extraction | 78 | 203.15 | 345.61 | 58.48 | 290.07 | 16/16 |

## Other checks

| Check | Result |
|---|---|
| `cargo test --all-targets` | Passed; 0 tests in the binary target and 0 in each of the two example targets. Cargo emitted existing dead-code warnings for `GpuDevice::util_pct` and two `SafeTensors` methods. |
| `--check-model` on `Qwen2.5-1.5B-Instruct` | Passed: 28 layers, 338 tensors, 1,543,714,304 parameters. |
| `--check-model` on `Qwen2.5-3B-Instruct` | Passed: 36 layers, 434 tensors, 3,085,938,688 parameters. |
| KV-cache boundary (`c923c74`) | Passed: 2070 prompt tokens (above the 2048 initial capacity), cuBLAS backend, 741.02 ms prefill, one generated token; process completed successfully on GPU 4. |
| `gemv_check` example | Passed all seven projection shapes; output finite and checked against CPU reference. |
| `decode_bench` example | Passed all twelve projection shapes; GEMV vs SGEMM max difference was 0.00e0 for every shape. Per-shape measurements below. |

The historical revision had no automated Rust unit or integration test
functions. The precision-format change adds two unit tests, listed below. The
nine-prompt GPU run remains the end-to-end inference suite.

The cache boundary command used a deterministic prompt built from 2050
repetitions of `test `, which tokenized to 2070 tokens:

```bash
prompt=''
for ((i=0; i<2050; i++)); do prompt+='test '; done
./target/release/Engine --gpu 4 \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --max-tokens 1 --linear cublas --prompt "$prompt"
```

This verifies that a prefill longer than the initial capacity grows the cache
instead of failing. It does not measure long-context decode throughput.

## Standalone decode-kernel checks

Commands: `cargo run --release --example gemv_check -- 4` and
`cargo run --release --example decode_bench -- 4 50`. These examples are not
executed by `cargo test`; both were run directly. The microbenchmark warms up
five iterations and measures 50 iterations per path. It is kernel-only with
preallocated outputs. Times are milliseconds per call on the same shared GPU 4.

| Projection shape | cuBLAS GEMV ms | cuBLAS SGEMM M=1 ms | Max output diff |
|---|---:|---:|---:|
| 896 → 896 (0.5B q/o) | 0.0076 | 0.0078 | 0.00e0 |
| 896 → 128 (0.5B k/v) | 0.0075 | 0.0080 | 0.00e0 |
| 896 → 4864 (0.5B gate/up) | 0.0264 | 0.0264 | 0.00e0 |
| 4864 → 896 (0.5B down) | 0.0304 | 0.0303 | 0.00e0 |
| 896 → 151936 (0.5B logits) | 0.6402 | 0.6407 | 0.00e0 |
| 1536 → 1536 (1.5B q/o) | 0.0196 | 0.0191 | 0.00e0 |
| 1536 → 1536 (1.5B k/v) | 0.0178 | 0.0164 | 0.00e0 |
| 1536 → 8960 (1.5B gate/up) | 0.0709 | 0.0711 | 0.00e0 |
| 8960 → 1536 (1.5B down) | 0.0761 | 0.0762 | 0.00e0 |
| 1536 → 151936 (1.5B logits) | 1.0942 | 1.0914 | 0.00e0 |
| 2048 → 11008 (3B gate/up) | 0.1407 | 0.1408 | 0.00e0 |
| 2048 → 151936 (3B logits) | 1.4598 | 1.4550 | 0.00e0 |



## Precision formats and larger checkpoints (2026-10-20)

Implementation commit: `b4c2681` (`feat(inference): add fp16 and int8 weight formats`).

Commit-level summary: add FP16 projection-weight storage and symmetric
per-output-row INT8 weight quantization, retaining FP32 activations and
accumulation in the custom path; support untied `lm_head` weights; add a
checkpoint-size-aware resident-memory estimate. FP16 cuBLAS casts its input
activations to FP16 for `cublasGemmEx` and accumulates/outputs in FP32. The
INT8 cuBLAS path expands each projection to temporary FP32 before GEMV/GEMM,
so it is functionally covered but slow on decode. These are single-pass
end-to-end timings, not the median-of-three `--bench-prefill` measurements in
the historical tables above.

Qwen does not publish exact 8B/13B sizes in the tested family; Qwen2.5-7B and
Qwen2.5-14B were used as the nearest checkpoints. See
[`MODEL_CHECKPOINTS.md`](MODEL_CHECKPOINTS.md) for pinned revisions and
reproducible download commands. The downloaded checkpoint files are present
locally under `models/` (the 14B path points to `/tmp/InferenceEngine-models`
because of the home-volume quota) and are excluded from Git because together
they occupy about 43 GB.

Environment: GPU 1, Tesla V100-SXM2-32GB, CUDA 12.4 / driver 550.144.03,
release build. Every command used `--max-tokens 16 --linear both`; every
completed format/model combination ran all nine prompts from
`BASE_PROMPTS.txt` on both custom and cuBLAS backends. This was one pass per
prompt; GPU load was not controlled between cases. All 11 completed
combinations produced identical custom/cuBLAS token IDs for every prompt, and
zero non-finite logits. Per-prompt prefill/decode timings, token counts, logit
differences, and full captured outputs are in
[`per_prompt_results.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/precision-2026-10-20/per_prompt_results.csv)
and the adjacent raw `.log` files.

Reproduction (substitute `f32`, `fp16`, or `int8` where supported):

```bash
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-7B-Instruct \
  --max-tokens 16 --linear both --weight-format fp16
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-14B-Instruct \
  --max-tokens 16 --linear both --weight-format fp16
```

The 7B checkpoint completed the full suite in F32, FP16, and INT8. The 14B
checkpoint completed in FP16 and INT8; FP32 was not attempted because its
estimated 55.02 GiB of weights alone exceeds this GPU's 32 GiB. FP16 14B
estimated 28.96 GiB resident weights and left little free VRAM during loading;
INT8 estimated 15.94 GiB. Treat timings as a capacity/correctness record for
this machine, not a general speed ranking.

### Qwen2.5-7B per-prompt results

| Format | Prompt | Input tokens | Custom prefill / decode | cuBLAS prefill / decode | Identical tokens | Max abs logit diff | Non-finite (custom/cuBLAS) |
|---|---|---:|---:|---:|---:|---:|---|
| f32 | Tiny context | 33 | 283.67ms / 388.40ms | 84.50ms / 341.52ms | 9/9 | 8.774e-5 | 0 / 0 |
| f32 | Short context | 45 | 283.26ms / 648.19ms | 85.23ms / 569.78ms | 16/16 | 7.915e-5 | 0 / 0 |
| f32 | Medium context | 154 | 549.58ms / 653.69ms | 248.71ms / 575.58ms | 16/16 | 6.533e-5 | 0 / 0 |
| f32 | Long context | 321 | 1.05s / 662.03ms | 403.34ms / 584.24ms | 16/16 | 2.222e-4 | 0 / 0 |
| f32 | Long context with repeated structure | 282 | 958.67ms / 660.53ms | 368.16ms / 583.15ms | 16/16 | 1.450e-4 | 0 / 0 |
| f32 | Multi-step arithmetic | 56 | 285.58ms / 649.57ms | 86.50ms / 570.69ms | 16/16 | 1.278e-4 | 0 / 0 |
| f32 | Compare totals | 73 | 451.88ms / 649.73ms | 126.00ms / 571.74ms | 16/16 | 7.725e-5 | 0 / 0 |
| f32 | Exact format | 73 | 451.77ms / 649.66ms | 125.98ms / 571.27ms | 16/16 | 8.583e-5 | 0 / 0 |
| f32 | Time extraction | 78 | 452.38ms / 649.84ms | 126.41ms / 571.57ms | 16/16 | 1.161e-4 | 0 / 0 |
| fp16 | Tiny context | 33 | 310.06ms / 504.97ms | 38.13ms / 231.28ms | 9/9 | 1.005e-2 | 0 / 0 |
| fp16 | Short context | 45 | 325.46ms / 841.92ms | 39.32ms / 386.28ms | 16/16 | 9.233e-3 | 0 / 0 |
| fp16 | Medium context | 154 | 546.47ms / 848.64ms | 79.10ms / 390.81ms | 16/16 | 1.085e-2 | 0 / 0 |
| fp16 | Long context | 321 | 1.11s / 856.44ms | 105.63ms / 400.22ms | 16/16 | 8.895e-3 | 0 / 0 |
| fp16 | Long context with repeated structure | 282 | 969.26ms / 854.34ms | 100.64ms / 399.59ms | 16/16 | 8.425e-3 | 0 / 0 |
| fp16 | Multi-step arithmetic | 56 | 326.47ms / 843.24ms | 40.31ms / 386.98ms | 16/16 | 1.926e-2 | 0 / 0 |
| fp16 | Compare totals | 73 | 414.71ms / 843.97ms | 55.34ms / 388.13ms | 16/16 | 1.248e-2 | 0 / 0 |
| fp16 | Exact format | 73 | 414.90ms / 843.66ms | 59.39ms / 387.60ms | 16/16 | 1.847e-2 | 0 / 0 |
| fp16 | Time extraction | 78 | 415.52ms / 844.31ms | 55.89ms / 389.32ms | 16/16 | 1.138e-2 | 0 / 0 |
| int8 | Tiny context | 33 | 295.52ms / 210.67ms | 183.18ms / 1.12s | 9/9 | 8.011e-5 | 0 / 0 |
| int8 | Short context | 45 | 310.18ms / 362.59ms | 183.17ms / 1.87s | 16/16 | 8.249e-5 | 0 / 0 |
| int8 | Medium context | 154 | 533.08ms / 368.74ms | 348.35ms / 1.88s | 16/16 | 9.191e-5 | 0 / 0 |
| int8 | Long context | 321 | 1.12s / 375.35ms | 504.36ms / 1.89s | 16/16 | 8.726e-5 | 0 / 0 |
| int8 | Long context with repeated structure | 282 | 950.00ms / 375.18ms | 472.06ms / 1.89s | 16/16 | 2.232e-4 | 0 / 0 |
| int8 | Multi-step arithmetic | 56 | 311.24ms / 363.85ms | 187.05ms / 1.88s | 16/16 | 1.984e-4 | 0 / 0 |
| int8 | Compare totals | 73 | 407.24ms / 365.30ms | 233.06ms / 1.88s | 16/16 | 1.311e-4 | 0 / 0 |
| int8 | Exact format | 73 | 406.08ms / 365.11ms | 227.57ms / 1.87s | 16/16 | 1.450e-4 | 0 / 0 |
| int8 | Time extraction | 78 | 413.46ms / 363.61ms | 223.75ms / 1.88s | 16/16 | 8.440e-5 | 0 / 0 |

### Qwen2.5-14B per-prompt results

| Format | Prompt | Input tokens | Custom prefill / decode | cuBLAS prefill / decode | Identical tokens | Max abs logit diff | Non-finite (custom/cuBLAS) |
|---|---|---:|---:|---:|---:|---:|---|
| fp16 | Tiny context | 33 | 528.77ms / 1.47s | 79.61ms / 634.09ms | 13/13 | 1.012e-2 | 0 / 0 |
| fp16 | Short context | 45 | 540.05ms / 1.70s | 83.48ms / 731.39ms | 16/16 | 2.271e-2 | 0 / 0 |
| fp16 | Medium context | 154 | 1.17s / 1.71s | 154.17ms / 741.26ms | 16/16 | 1.431e-2 | 0 / 0 |
| fp16 | Long context | 321 | 2.15s / 1.72s | 225.92ms / 754.32ms | 16/16 | 8.244e-3 | 0 / 0 |
| fp16 | Long context with repeated structure | 282 | 2.02s / 1.72s | 206.82ms / 751.57ms | 16/16 | 1.356e-2 | 0 / 0 |
| fp16 | Multi-step arithmetic | 56 | 544.91ms / 1.70s | 85.03ms / 733.29ms | 16/16 | 1.783e-2 | 0 / 0 |
| fp16 | Compare totals | 73 | 843.51ms / 1.70s | 122.30ms / 733.10ms | 16/16 | 1.493e-2 | 0 / 0 |
| fp16 | Exact format | 73 | 843.24ms / 1.70s | 120.38ms / 733.99ms | 16/16 | 1.452e-2 | 0 / 0 |
| fp16 | Time extraction | 78 | 847.20ms / 1.59s | 121.57ms / 685.84ms | 14/14 | 1.714e-2 | 0 / 0 |
| int8 | Tiny context | 33 | 487.91ms / 581.02ms | 351.43ms / 3.16s | 13/13 | 8.345e-5 | 0 / 0 |
| int8 | Short context | 45 | 503.67ms / 688.93ms | 365.30ms / 3.65s | 16/16 | 8.011e-5 | 0 / 0 |
| int8 | Medium context | 154 | 1.10s / 697.73ms | 679.68ms / 3.66s | 16/16 | 1.297e-4 | 0 / 0 |
| int8 | Long context | 321 | 2.07s / 711.96ms | 946.16ms / 3.67s | 16/16 | 7.439e-5 | 0 / 0 |
| int8 | Long context with repeated structure | 282 | 1.93s / 708.51ms | 923.46ms / 3.66s | 16/16 | 1.202e-4 | 0 / 0 |
| int8 | Multi-step arithmetic | 56 | 509.44ms / 689.58ms | 352.42ms / 3.65s | 16/16 | 1.154e-4 | 0 / 0 |
| int8 | Compare totals | 73 | 763.48ms / 691.58ms | 420.70ms / 3.65s | 16/16 | 8.249e-5 | 0 / 0 |
| int8 | Exact format | 73 | 764.94ms / 691.55ms | 419.17ms / 3.65s | 16/16 | 1.137e-4 | 0 / 0 |
| int8 | Time extraction | 78 | 765.73ms / 647.28ms | 421.63ms / 3.41s | 14/14 | 1.488e-4 | 0 / 0 |

### Unit and model checks

| Check | Result |
|---|---|
| `cargo test --all-targets` | Passed: 2 unit tests (FP32→FP16 normal/subnormal/special encodings; independent rowwise INT8 scales and zero rows), 0 failed; each example target has 0 tests. Existing dead-code warnings remain. |
| `--check-model` on Qwen2.5-7B-Instruct | Passed: 28 layers, 339 tensors, 7,615,616,512 parameters; untied output head validated. |
| `--check-model` on Qwen2.5-14B-Instruct | Passed: 48 layers, 579 tensors, 14,770,033,664 parameters; untied output head validated. |
| Qwen2.5-1.5B and 3B | Full nine-prompt suites completed in F32, FP16, and INT8 on custom/cuBLAS; per-prompt evidence is in the CSV and raw logs. |
| Qwen2.5-7B | Full nine-prompt suites completed in F32, FP16, and INT8 on custom/cuBLAS. |
| Qwen2.5-14B | Full nine-prompt suites completed in FP16 and INT8 on custom/cuBLAS. |


## Same-precision cross-model comparison: FP16

**Precision/configuration audit:** all four checkpoint logs report `--weight-format fp16`, use GPU 1, `--max-tokens 16`, `--linear both`, and run all nine prompts. The saved commands match exactly apart from the model directory. No rerun was needed to make precision parity consistent. GPU load was not controlled between these single-pass runs, so timing differences are observations rather than isolated scaling claims. The original raw logs and every prompt row are preserved in [`fp16_comparison.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/precision-2026-10-20/fp16_comparison.csv).

Reproduction for each model (replace the model directory):

```bash
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-1.5B-Instruct \
  --max-tokens 16 --linear both --weight-format fp16
```

### Per-prompt custom/cuBLAS timings

All times are milliseconds unless suffixed `s`. Each row reports custom prefill/decode, cuBLAS prefill/decode, generated-token agreement, and max absolute prefill-logit difference.

| Model | Prompt | Input tokens | Custom prefill / decode | cuBLAS prefill / decode | Matching tokens | Max abs logit diff |
|---|---|---:|---:|---:|---:|---:|
| 1.5B | Tiny context | 33 | 106.00ms / 231.86ms | 13.93ms / 118.96ms | 13/13 | 9.012e-3 |
| 1.5B | Short context | 45 | 107.96ms / 268.55ms | 13.55ms / 138.88ms | 16/16 | 8.146e-3 |
| 1.5B | Medium context | 154 | 154.46ms / 273.94ms | 24.21ms / 145.47ms | 16/16 | 1.386e-2 |
| 1.5B | Long context | 321 | 252.87ms / 282.47ms | 36.49ms / 151.59ms | 16/16 | 8.789e-3 |
| 1.5B | Long context with repeated structure | 282 | 224.67ms / 280.40ms | 34.16ms / 150.35ms | 16/16 | 9.294e-3 |
| 1.5B | Multi-step arithmetic | 56 | 108.67ms / 269.10ms | 14.10ms / 143.61ms | 16/16 | 7.067e-3 |
| 1.5B | Compare totals | 73 | 118.49ms / 269.34ms | 17.35ms / 145.70ms | 16/16 | 1.175e-2 |
| 1.5B | Exact format | 73 | 118.36ms / 269.42ms | 17.10ms / 162.49ms | 16/16 | 1.389e-2 |
| 1.5B | Time extraction | 78 | 118.71ms / 270.80ms | 17.47ms / 146.88ms | 16/16 | 7.511e-3 |
| 3B | Tiny context | 33 | 187.58ms / 335.33ms | 22.71ms / 159.66ms | 11/11 | 1.225e-2 |
| 3B | Short context | 45 | 192.05ms / 458.29ms | 22.51ms / 217.65ms | 16/16 | 1.793e-2 |
| 3B | Medium context | 154 | 254.89ms / 465.72ms | 39.88ms / 225.20ms | 16/16 | 1.170e-2 |
| 3B | Long context | 321 | 486.10ms / 476.64ms | 58.14ms / 236.05ms | 16/16 | 9.747e-3 |
| 3B | Long context with repeated structure | 282 | 409.35ms / 473.85ms | 55.68ms / 233.44ms | 16/16 | 1.373e-2 |
| 3B | Multi-step arithmetic | 56 | 193.63ms / 459.10ms | 23.13ms / 219.29ms | 16/16 | 1.568e-2 |
| 3B | Compare totals | 73 | 223.12ms / 460.20ms | 29.50ms / 220.19ms | 16/16 | 1.305e-2 |
| 3B | Exact format | 73 | 223.80ms / 458.84ms | 29.35ms / 219.51ms | 16/16 | 3.186e-2 |
| 3B | Time extraction | 78 | 223.16ms / 460.44ms | 29.65ms / 221.82ms | 16/16 | 1.268e-2 |
| 7B | Tiny context | 33 | 310.06ms / 504.97ms | 38.13ms / 231.28ms | 9/9 | 1.005e-2 |
| 7B | Short context | 45 | 325.46ms / 841.92ms | 39.32ms / 386.28ms | 16/16 | 9.233e-3 |
| 7B | Medium context | 154 | 546.47ms / 848.64ms | 79.10ms / 390.81ms | 16/16 | 1.085e-2 |
| 7B | Long context | 321 | 1.11s / 856.44ms | 105.63ms / 400.22ms | 16/16 | 8.895e-3 |
| 7B | Long context with repeated structure | 282 | 969.26ms / 854.34ms | 100.64ms / 399.59ms | 16/16 | 8.425e-3 |
| 7B | Multi-step arithmetic | 56 | 326.47ms / 843.24ms | 40.31ms / 386.98ms | 16/16 | 1.926e-2 |
| 7B | Compare totals | 73 | 414.71ms / 843.97ms | 55.34ms / 388.13ms | 16/16 | 1.248e-2 |
| 7B | Exact format | 73 | 414.90ms / 843.66ms | 59.39ms / 387.60ms | 16/16 | 1.847e-2 |
| 7B | Time extraction | 78 | 415.52ms / 844.31ms | 55.89ms / 389.32ms | 16/16 | 1.138e-2 |
| 14B | Tiny context | 33 | 528.77ms / 1.47s | 79.61ms / 634.09ms | 13/13 | 1.012e-2 |
| 14B | Short context | 45 | 540.05ms / 1.70s | 83.48ms / 731.39ms | 16/16 | 2.271e-2 |
| 14B | Medium context | 154 | 1.17s / 1.71s | 154.17ms / 741.26ms | 16/16 | 1.431e-2 |
| 14B | Long context | 321 | 2.15s / 1.72s | 225.92ms / 754.32ms | 16/16 | 8.244e-3 |
| 14B | Long context with repeated structure | 282 | 2.02s / 1.72s | 206.82ms / 751.57ms | 16/16 | 1.356e-2 |
| 14B | Multi-step arithmetic | 56 | 544.91ms / 1.70s | 85.03ms / 733.29ms | 16/16 | 1.783e-2 |
| 14B | Compare totals | 73 | 843.51ms / 1.70s | 122.30ms / 733.10ms | 16/16 | 1.493e-2 |
| 14B | Exact format | 73 | 843.24ms / 1.70s | 120.38ms / 733.99ms | 16/16 | 1.452e-2 |
| 14B | Time extraction | 78 | 847.20ms / 1.59s | 121.57ms / 685.84ms | 14/14 | 1.714e-2 |

All 36 model/prompt comparisons had identical custom/cuBLAS token IDs and zero non-finite logits. The full `.log` files also contain the generated text for both backends.

## Static independent-request GPU batches (2026-10-20)

Implementation commit: `09b2b4e` (`feat(inference): add static GPU request
batching`). Summary: add a static request-batch decode path and the
`--request-batch-sizes` CLI option. Each row is an independent prompt with its
own `KVCache`; its position is tracked separately, so prompts with different
lengths can decode in one request batch. The batch path runs projection GEMMs,
RMSNorm, MLP projections/SwiGLU, final logits, and argmax over request rows.
Custom and cuBLAS paths use the same batch protocol. Untied `lm_head` weights
are also used for the batched logits projection.

### Reproduction and measurement

All four commands used the same configuration except for the checkpoint:

```bash
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-1.5B-Instruct \
  --max-tokens 16 --linear both --weight-format fp16 \
  --request-batch-sizes 1,2,5,8
```

Environment: GPU 1, Tesla V100-SXM2-32GB, CUDA 12.4 / driver 550.144.03;
FP16 projection weights with FP32 activations and accumulation. The full
`BASE_PROMPTS.txt` suite ran first on both backends for every model, followed
by each static request batch. Batch sizes 1, 2, 5, and 8 each used a front and
tail prompt window (size 1 uses the first and last prompt). The size-5 and
size-8 windows contain short and long prompts. All requests are present before
prefill starts; no requests arrive during generation.

Prefill intentionally reuses the existing single-request prefill path and is
reported per request. During decode, projection, normalization, MLP, logits,
and argmax operate over the GPU request dimension. The current attention
implementation launches its CUDA attention kernel once per request because
each cache remains an independent allocation. The batch decode time includes
all decode model work, batched argmax, host token-ID transfer, and a stream
synchronization. Aggregate decode tok/s is total returned tokens divided by
that decode duration; serial initial prefill is excluded.

### Correctness and per-case evidence

| Model | Layers / hidden | Standalone prompt suite | Static batch groups | Batched requests | Batch sizes | GPU memory result |
|---|---:|---:|---:|---:|---|---|
| Qwen2.5-1.5B | 28 / 1536 | 9/9 prompts, custom/cuBLAS tokens identical | 16/16 passed | 64/64 identical to single-request reference | 1, 2, 5, 8 | Completed |
| Qwen2.5-3B | 36 / 2048 | 9/9 prompts, custom/cuBLAS tokens identical | 16/16 passed | 64/64 identical to single-request reference | 1, 2, 5, 8 | Completed |
| Qwen2.5-7B | 28 / 3584 | 9/9 prompts, custom/cuBLAS tokens identical | 16/16 passed | 64/64 identical to single-request reference | 1, 2, 5, 8 | Completed |
| Qwen2.5-14B | 48 / 5120 | 9/9 prompts, custom/cuBLAS tokens identical | 16/16 passed | 64/64 identical to single-request reference | 1, 2, 5, 8 | Batch 8 completed; no OOM |

Each model ran 8 cases per backend: two prompt windows at each of four batch
sizes. Every request's generated token IDs exactly matched a fresh single-
request run on the same backend; the program exits with an error on a
mismatch. Every standalone custom/cuBLAS prompt comparison was token-identical
with zero non-finite logits. The prompt-level single-run timings are in
[`full_prompt_results.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/request-batching-2026-10-20/full_prompt_results.csv).
The complete, machine-readable group timings and request-level timings are in
[`batch_case_results.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/request-batching-2026-10-20/batch_case_results.csv)
and
[`per_request_results.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/request-batching-2026-10-20/per_request_results.csv).
The four `.log` files alongside those CSVs retain command output, generated
text, correctness checks, and all nine prompt timings for each model.

### Decode batch throughput observations

The table gives the two measured front/tail windows as a range. Values are
aggregate returned output tokens per second; exact group timings and every
prompt membership are in `batch_case_results.csv`.

| Model | Backend | Batch 1 | Batch 2 | Batch 5 | Batch 8 |
|---|---|---:|---:|---:|---:|
| 1.5B | custom | 54.2–57.5 | 19.2–21.2 | 48.4–50.9 | 75.7–77.1 |
| 1.5B | cuBLAS | 98.2–102.5 | 155.4–173.5 | 297.2–321.2 | 432.4–433.5 |
| 3B | custom | 32.0–34.0 | 10.3–12.2 | 27.5–29.6 | 43.6–45.3 |
| 3B | cuBLAS | 65.3–68.5 | 98.1–115.0 | 208.4–232.3 | 296.1–307.2 |
| 7B | custom | 17.6–18.7 | 7.0–8.9 | 19.8–21.9 | 31.9–33.8 |
| 7B | cuBLAS | 37.9–40.3 | 57.5–73.2 | 141.9–160.4 | 216.6–227.9 |
| 14B | custom | 8.7 | 4.1–4.2 | 10.7–10.9 | 16.9–17.0 |
| 14B | cuBLAS | 19.9–20.0 | 34.0–34.9 | 78.2–81.0 | 117.0–117.3 |

These are single-pass observations on a shared host. The custom GEMM path is
especially inefficient at small request counts, and attention remains
request-by-request; the numbers show current behavior rather than an isolated
kernel speedup. Larger request groups improve cuBLAS aggregate decode
throughput on these cases. Initial prefill is serial, so end-to-end request
batch latency includes the sum of per-prompt prefill times shown per request
in the CSV.

### Validation

| Check | Result |
|---|---|
| `cargo test --all-targets` | Passed: 2 unit tests; binary and example targets passed with 0 tests. |
| `cargo check` | Passed. |
| Standalone prompt suite, 1.5B/3B/7B/14B | 9 prompts per model on both backends; custom/cuBLAS outputs identical, zero non-finite logits. |
| Static request batches | 64 cases, 256 request records; every generated sequence matched its independent single-request reference. |
| Batch size 5 and mixed short/long prompts | Passed on both backends for every available model. |
| Batch size 8 | Passed on both backends for every available model, including 14B FP16. |

## KV-cache strategy API (2026-10-20)

Commit `5f5f98d` summary: extract cache state and policy from `model.rs` into
`src/kv_cache.rs`. `KVCacheStrategy` creates per-request state implementing
`KVCacheState`; the model calls logical capacity, append, prefill-attention,
and decode-attention operations and does not depend on a cache's physical
layout. `NaiveKVCacheStrategy` preserves the existing contiguous per-layer K/V
buffers and geometric growth as the default. `KVCacheConfig` selects a
strategy and initial capacity through the Rust API. `Qwen2Model::load` keeps
the default behavior; callers can opt into another policy with
`Qwen2Model::load_with_cache_config`. No CLI strategy selector was added.

The interface allows future strategies to choose their own storage and
attention implementation. Strategy-specific tuning belongs in the strategy
value; the shared initial-capacity setting gives implementations an initial
token or block budget. The first strategy remains the naive contiguous
baseline, so these runs validate the extraction and default behavior, not a
new cache optimization.

### Reproduction and evidence

The following command was run for each available checkpoint, changing only
the model directory:

```bash
cargo run --release -- --gpu 1 --model-dir models/Qwen2.5-1.5B-Instruct \
  --max-tokens 16 --linear both --weight-format fp16 \
  --request-batch-sizes 1,2,5,8
```

Environment: GPU 1, Tesla V100-SXM2-32GB, CUDA 12.4, driver 550.144.03;
FP16 projection weights, FP32 activations and accumulation. Each run executes
all nine `BASE_PROMPTS.txt` prompts on custom and cuBLAS, then runs the static
independent-request GPU batch suite at sizes 1, 2, 5, and 8. Batch groups
include prompt-window and mixed short/long cases. Each request has its own
cache, and all requests are present before generation begins.

| Model | Standalone prompts | Custom/cuBLAS token agreement | Batch groups | Request records | Mismatches / non-finite logits | Result |
|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-1.5B | 9 | 9/9 | 16 | 64 | 0 / 0 | Passed |
| Qwen2.5-3B | 9 | 9/9 | 16 | 64 | 0 / 0 | Passed |
| Qwen2.5-7B | 9 | 9/9 | 16 | 64 | 0 / 0 | Passed |
| Qwen2.5-14B | 9 | 9/9 | 16 | 64 | 0 / 0 | Passed; batch 8 completed |

The batch records compare every batched output against a fresh single-request
reference on the same backend. Each model log has 9 standalone prompt timing
comparisons and all 64 request-level timing rows, including input length,
prefill time, batch decode time, output length, and exact-match status. Logs:
[`1.5B.log`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/kv-cache-strategy-2026-10-20/1.5B.log),
[`3B.log`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/kv-cache-strategy-2026-10-20/3B.log),
[`7B.log`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/kv-cache-strategy-2026-10-20/7B.log), and
[`14B.log`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/kv-cache-strategy-2026-10-20/14B.log).

## FlashAttention: tiled online softmax (2026-10-21)

Commit-level summary: replace the sequence-sized shared score buffers in
prefill and decode with tiled online-softmax attention. The kernel keeps only a
bounded score tile and the output accumulator in shared memory, streams K/V
tiles from the cache, and rescales the running maximum, normalizer, and output
for each tile. The old baseline decode and prefill kernels are removed; Flash
is the only runtime attention path. This follows the tiled online-softmax
formulation in the [FlashAttention paper](https://arxiv.org/abs/2205.14135).

The full per-prompt comparison against the checked-in pre-Flash logs is in
[`per_prompt_comparison.md`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/flash-attention-2026-10-21/per_prompt_comparison.md)
and machine-readable form in
[`per_prompt_comparison.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/flash-attention-2026-10-21/per_prompt_comparison.csv).
The comparison script is
[`compare.py`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/flash-attention-2026-10-21/compare.py). It
joins each prompt/backend result with its prior log and checks that input token
counts match. The table contains all 9 prompts, both projection backends, and
the four available checkpoints: Qwen2.5-1.5B, 3B, 7B, and 14B. The 0.5B fixture
is not present locally.

Environment and protocol: Tesla V100-SXM2-32GB; CUDA 12.4 and driver
550.144.03; FP16 projection weights with FP32 activations/attention. The final
full-suite runs used GPU 4 for all four checkpoints; earlier 1.5B, 3B, and 7B
logs used GPU 1, and 14B used GPU 4. Each run used
`--max-tokens 16 --linear both --weight-format fp16`, default GEMM prefill,
and one timing pass per prompt, matching the previous logs in
[`benchmark-results/kv-cache-facade-2026-10-20/`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/kv-cache-facade-2026-10-20/).
This is a historical comparison across runs, not a simultaneous baseline
execution. GPU load and clocks were not controlled, so small timing changes
are within the limits of single-pass measurements.

### Long-context prompt comparison

Each cell gives previous attention → FlashAttention milliseconds and percent
change for the 321-token long-context prompt. Negative change means lower time.

| Model | Custom prefill | Custom decode | cuBLAS prefill | cuBLAS decode | Output text |
|---|---:|---:|---:|---:|---|
| 1.5B | 251.18 → 253.21 (+0.8%) | 281.84 → 283.05 (+0.4%) | 36.77 → 36.99 (+0.6%) | 153.98 → 152.10 (-1.2%) | Identical |
| 3B | 488.56 → 488.70 (+0.0%) | 475.47 → 478.28 (+0.6%) | 61.00 → 60.30 (-1.1%) | 240.25 → 237.28 (-1.2%) | Identical |
| 7B | 1110.00 → 1110.00 (+0.0%) | 863.52 → 854.93 (-1.0%) | 106.05 → 107.99 (+1.8%) | 401.47 → 398.96 (-0.6%) | Identical |
| 14B | 2150.00 → 2150.00 (+0.0%) | 1720.00 → 1720.00 (+0.0%) | 224.88 → 231.10 (+2.8%) | 754.31 → 754.28 (-0.0%) | Identical |

Per-prompt correctness: all 72 output-text comparisons (4 models × 9 prompts ×
2 backends) matched the prior logs. In each current run, custom and cuBLAS
generated the same tokens on all 9 prompts, and every prompt reported zero
non-finite logits. Raw current outputs and timings are in
[`benchmark-results/flash-attention-2026-10-21/`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/flash-attention-2026-10-21/).

Tile-boundary case: the 1.5B FP16 cuBLAS run on GPU 4 used 237 repetitions of `test `,
which tokenized to 257 prompt tokens. This crosses the selected 256-key tile
boundary during prefill; the following decode query attended to 258 positions.
It completed successfully: 257-token prefill 33.42 ms, two generated tokens,
and 9.72 ms decode. The log is
[`tile-boundary-257tokens.log`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/flash-attention-2026-10-21/tile-boundary-257tokens.log).

Validation: `cargo test --all-targets` passed (2 library tests; binary and
example targets passed with 0 tests). The full nine-prompt GPU suite passed on
both custom and cuBLAS for all four available checkpoints.

`cargo test --all-targets` passed (2 library unit tests; binary and example
targets passed), and `cargo check` passed. GPU timings are single-pass
observations on the shared host and are retained as per-prompt evidence in the
logs; they are not a performance comparison against a prior revision because
the same strategy implementation and measurement conditions are not archived
for that revision.

### KV-cache facade API follow-up (commit `b6cc9d3`, 2026-10-20)

The public `KVCache` facade now has an explicit constructor and forwards the
model operations to the selected `KVCacheState`. `KVCacheStrategy::new` creates
the implementation state; `KVCache::new(&config, stream, shape)` returns the
stable facade. Its operations are `ensure_capacity`, `append`, `append_prompt`,
`attend_decode`, and `attend_prefill`, with their GPU tensors, model dimensions,
kernels, and stream passed explicitly. This keeps caller-facing cache
operations uniform while leaving the state trait as the strategy extension
point.

Validation after the facade change: `cargo test --all-targets` passed (2
library tests; other targets passed with 0 tests), and `cargo check` passed.
The full nine-prompt FP16 suite passed on custom and cuBLAS for 1.5B, 3B, and
7B on GPU 1, and for 14B on GPU 4. Each run had identical generated tokens
between backends and zero non-finite logits. The 14B attempt on GPU 1 failed
during weight upload with CUDA out of memory while shared GPU memory was
constrained; retrying on GPU 4 completed. Full output and per-prompt timings
are archived in [`benchmark-results/kv-cache-facade-2026-10-20/`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/kv-cache-facade-2026-10-20/).
The facade also passed all 64 static request records for the 1.5B model on
custom and cuBLAS across batch sizes 1, 2, 5, and 8; every record matched its
single-request reference.

## Extended long-context comparison (2026-10-21)

The prompt suite was extended with repeated-token prompts of approximately
1K/4K/8K tokens (actual token counts 1,006/4,036/8,076). Paired full-suite
runs compare pre-FlashAttention commit `47960ee` with FlashAttention commit
`d381615`, using `--max-tokens 16 --linear both --weight-format fp16` on
Tesla V100-SXM2-32GB, CUDA 12.4, driver 550.144.03. The 1.5B, 3B, and 7B
pairs used GPU 3; both 14B runs used GPU 4. The host was shared, GPU 3 was
often heavily occupied, and each prompt was timed once. Treat timing changes
as noisy observations, especially for the shorter contexts.

| Model | Context coverage | Custom 8K prefill old → new | cuBLAS 8K prefill old → new | Correctness / status |
|---|---|---:|---:|---|
| Qwen2.5-1.5B | 1K, 4K, 8K completed | 20.62s → 17.54s (-14.9%) | 13.12s → 10.02s (-23.6%) | Output text matched at every completed case/backend |
| Qwen2.5-3B | 1K, 4K, 8K completed | 38.39s → 33.12s (-13.7%) | 22.76s → 17.36s (-23.7%) | Output text matched at every completed case/backend |
| Qwen2.5-7B | 1K, 4K, 8K completed | 70.46s → 62.75s (-10.9%) | 31.85s → 24.25s (-23.9%) | Output text matched at every completed case/backend |
| Qwen2.5-14B | 1K completed; 4K OOM; 8K not reached | — | — | Both revisions OOM in custom prefill at 4K while allocating GEMM output |

The complete 24-row table preserves the per-case prefill/decode time, output
comparison, and separate backend status, including the 14B cuBLAS and 8K cases
not reached after the suite stopped at 4K:
[`long_context_comparison.md`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/flash-attention-long-context-2026-10-21/long_context_comparison.md).
The CSV is
[`long_context_comparison.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/flash-attention-long-context-2026-10-21/long_context_comparison.csv);
`compare.py` rebuilds both reports from the captured old/new logs. The logs
also retain per-prompt output, timing, and failure details.

Reproduction command for each model/revision (GPU 3 for 1.5B/3B/7B and GPU 4
for 14B; model directory adjusted per row):

```bash
cargo run --release -- --gpu <id> --model-dir models/Qwen2.5-<size>-Instruct \
  --max-tokens 16 --linear both --weight-format fp16
```

Validation: both revisions completed all 12 prompts on 1.5B, 3B, and 7B, with
matching old/new generated text for every completed prompt and backend. Both
14B runs completed prompts 1–10 (through 1K); prompt 11 (4K) failed during
custom prefill with CUDA out of memory while allocating the GEMM output, and
prompt 12 (8K) was not reached. This is a model working-memory limit in these
runs, not an attention shared-memory launch failure. `cargo test --all-targets`
passed after adding the expanded prompt file (2 library tests; binary and
example targets passed with 0 tests). The 0.5B checkpoint is not available in
the local model fixtures.

## CUTLASS SM70 FP16 prefill attention prototype (2026-10-21)

Commit summary: vendor and pin CUTLASS v3.9.2, precompile its fused
multi-head-attention (FMHA) kernel for SM70, add a selectable CUTLASS FMHA causal
prefill path beside the existing CUDA FlashAttention kernel, and add an FP16
Q/K/V plus KV-cache mode shared by both paths. QKV projection fusion was not
implemented. Decode remains FlashAttention; in FP16 attention mode it consumes
the FP16 cache and rounds its attention output to FP16 before conversion to the
existing FP32 model interface.

The A/B test runs both attention paths on the same prompt/model/linear backend
with FP16 attention and cache. Full per-prompt values are archived in
[`per_prompt_ab.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/cutlass-prefill-2026-10-21/per_prompt_ab.csv)
with raw logs in the adjacent directory. For the exact 1K/4K/8K tests, timing
is the median of three synchronized full-model batched prefill runs after one
untimed warmup. All nine completed exact-context cases on 1.5B, 3B, and 7B
produced identical generated token IDs between FlashAttention and CUTLASS.
The previous revision stored FP32 Q/K/V and KV cache, so its timings are not a
fair baseline for this FP16 A/B and no cross-revision speedup is inferred.
The measured ratios and per-case logit differences are in
[`BENCHMARK.md`](BENCHMARK.md).

Validation evidence:

| Test | Result |
|---|---|
| `cargo test --all-targets` | Passed: 2 library tests; binary and example targets passed with 0 tests. |
| `cargo build --release` | Passed; build-time NVCC generated the pinned CUTLASS PTX for `compute_70`. |
| 1.5B and 3B BASE_PROMPTS suite | All 12 prompts completed with both attention paths and both linear backends; generated IDs matched per prompt. |
| 7B BASE_PROMPTS suite | All 12 prompts completed separately on CUDA FlashAttention and CUTLASS FMHA with custom linear; decoded outputs matched. Combined `both` execution hit shared-GPU OOM at the 8K transition. |
| Exact 1,024 / 4,096 / 8,192-token A/B | All nine model/context cases completed on 1.5B, 3B, and 7B. Each crossed the default 2,048-token KV-cache capacity at 4K/8K and grew successfully. |
| 14B FP16 load | OOM uploading layer 28 MLP up-projection; no attention benchmark was reached. The resident-weight estimate was 28.96 GiB on a 32 GiB V100 already using about 13 GiB. |
| Local 0.5B model | Not available. |

Hardware was GPU 0, shared Tesla V100-SXM2-32GB, CUDA 12.4 / driver
550.144.03. Absolute timings are noisy under shared load; the increasing
speedup with context length is observed for full prefill and does not by itself
classify either attention kernel as memory-bound. Nsight Compute profiling was
attempted, but the driver returned `ERR_NVGPUCTRPERM` before profiling any
kernels ([log](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/cutlass-prefill-2026-10-21/ncu-flash-1k.log)).
See
[`BENCHMARK.md`](BENCHMARK.md) for the exact per-case values, commands, and
limitations.

## CUTLASS submodule cleanup (2026-10-21)

Replace the 871-file, 25.5 MiB copied CUTLASS subset with a submodule pinned to
the same upstream v3.9.2 commit. The repository now tracks only the submodule
pointer; `CUTLASS.md` documents recursive cloning, pulling the pinned pointer,
and intentionally upgrading the dependency. NVCC's dependency scan for this
wrapper uses 257 CUTLASS headers (about 5 MiB) from the core include tree and
the fused-attention example. A build-time overlay applies the local GQA guard
to a generated copy of `kernel_forward.h`, leaving the upstream checkout clean.

Validation after the switch: `cargo build --release` and
`cargo test --all-targets` passed. A 1.5B FP16 one-prompt A/B smoke run passed
on the V100 with identical generated token IDs (FlashAttention 12.43 ms,
CUTLASS 11.84 ms prefill). The parent repository no longer stores the copied
CUTLASS files; a fresh checkout must initialize the submodule as documented in
[`CUTLASS.md`](CUTLASS.md).

## V100 fused GQA FlashAttention and backend naming (2026-10-24)

Change summary: add an in-repository FP16 WMMA prefill kernel for V100. Each
CTA processes four query-token positions and all query heads associated with
one KV head, stores a 32-key tile in shared memory, and reuses it across the
GQA group. QK and PV use Volta WMMA with FP32 accumulators; the kernel applies
causal masking and online-softmax updates while retaining the output in shared
memory. A CTA's K/V loop stops at its last query's causal limit. The old
one-query online-softmax path remains selectable as `flash-legacy`; `all`
selects the new path, that ablation, and CUTLASS FMHA in sequence. CUTLASS
symbols and CLI output now say `FMHA`, distinguishing CUTLASS's fused
multi-head-attention example from the in-repo FlashAttention algorithm.

The new path is selected by `--prefill-attention flash --attention-format
f16`. FP32 remains the CLI default and continues to use the one-query CUDA
path; CUTLASS FMHA also requires FP16 Q/K/V and cache. No QKV projection fusion
was added.

### Per-case benchmark evidence

Exact contexts used Qwen2.5-1.5B, FP16 projection weights and attention/cache,
cuBLAS linear, and a median of three synchronized full-model prefill runs
after one warmup. All three implementations generated identical token IDs.
The table is end-to-end prefill, not an isolated attention-kernel timing.

| Tokens | Fused GQA FlashAttention | `flash-legacy` | CUTLASS FMHA | Flash vs legacy max logit diff | Flash vs FMHA max logit diff |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 197.58 ms | 303.31 ms | 146.45 ms | 1.993e-2 | 1.410e-2 |
| 4,096 | 1.27 s | 3.12 s | 644.60 ms | 1.988e-2 | 2.328e-2 |
| 8,192 | 4.10 s | 11.58 s | 1.79 s | 1.926e-2 | 1.832e-2 |

The new kernel was faster than the one-query path at these contexts, while
CUTLASS FMHA was faster in the same runs. GPU 3 was shared; absolute timings
are directional. The input lengths beyond 2,048 exercised KV-cache growth.
The per-case log and exact command are in
[`BENCHMARK.md`](BENCHMARK.md) and
[`benchmark-results/flashattention-gqa-2026-10-24/contexts-1k-4k-8k-1.5B-q4-final-gpu3.log`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/flashattention-gqa-2026-10-24/contexts-1k-4k-8k-1.5B-q4-final-gpu3.log).
A targeted 33-token case crossed the 32-key boundary and ended with one query
in the four-position tile; FlashAttention, legacy, and CUTLASS generated the
same token. Its log is
[`smoke-33tokens-q4-gpu3.log`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/flashattention-gqa-2026-10-24/smoke-33tokens-q4-gpu3.log).

Every prompt in `BASE_PROMPTS.txt` ran on all three attention paths. All 12
prompts completed with identical generated token IDs for each completed
model/linear combination below:

| Model | GQA Q heads per KV head | Projection weights and linear path | Attention/cache | Device |
|---|---:|---|---|---|
| Qwen2.5-1.5B | 6 | FP16, custom and cuBLAS | FP16 | Tesla V100 GPU 3 |
| Qwen2.5-3B | 8 | FP16, custom and cuBLAS | FP16 | Tesla V100 GPU 7 |
| Qwen2.5-7B | 7 | INT8, custom | FP16 | Tesla V100 GPU 4 |

The 7B projection weights used INT8 because the shared V100 did not have enough
free memory for the FP16 resident set. Its attention inputs/cache remained
FP16. A 7B `--linear both` attempt hit OOM during model upload on GPU 7 and GPU
3, before reaching a prompt; the custom-linear suite completed. The 3B
both-linear attempt on GPU 3 reached the 8K prompt but cuBLAS ran out of memory
before its attention call; rerunning on GPU 7 completed all prompts. The 14B
model symlink target is absent locally, so that fixture could not be run. Full
per-prompt timings and comparisons, including OOM logs, are linked from
[`BENCHMARK.md`](BENCHMARK.md).

Validation:

| Check | Result |
|---|---|
| `nvcc -ptx -arch=compute_70 -std=c++17 -O3 src/kernels/layer/attention.cu` | Passed; V100 WMMA kernel compiled to PTX. |
| `cargo test --all-targets` | Passed: 2 library tests; binary and both example targets passed with 0 tests. |
| Targeted 33-token FP16 A/B | Passed; partial four-query tile and 32-key boundary crossed; all three generated IDs matched. |
| 1.5B and 3B full prompt suites | Passed all 12 prompts across both linear paths and all three attention paths; generated IDs matched. |
| 7B full prompt suite | Passed all 12 prompts across all three attention paths with INT8 projections, FP16 attention/cache, and custom linear; IDs matched. Both-linear attempts OOMed during upload. |

The CUDA 12.4 / driver 550.144.03 environment exposed eight shared
Tesla V100-SXM2-32GB devices. GPU utilization and free memory changed during
the runs; see raw logs for commands, per-prompt timing, and token/logit results.
Reproduction commands and benchmark interpretation are maintained in
[`BENCHMARK.md`](BENCHMARK.md) and [`CUTLASS.md`](CUTLASS.md). The query-tiled
FlashAttention-2 path below is faster than this fused GQA kernel at 4K–8K.

## Split-KV decode attention (working-tree change against `dd79689`)

Commit-level summary: add a selectable split-KV decode implementation for
FP32 and FP16 cache formats. A CTA computes one query head over a 1,024-token
cache chunk and writes its online-softmax statistics and unnormalized output;
a merge kernel combines the chunks. `--decode-attention baseline` retains the
previous one-CTA-per-head path, `split-kv` forces the new path, and default
`auto` dispatches to split-KV at cache lengths of 2,048 or more. Add an
alternating isolated benchmark with output-difference checking and archive raw
logs. The change is uncommitted and based on `dd79689`.

Environment: Qwen2.5-0.5B-Instruct, Tesla V100-SXM2-32GB GPU 1, CUDA 12.4,
driver 550.144.03. Attention shape is 14 query heads / 2 KV heads / dimension
64, 24 layers. GPU 1 was idle (6 MiB use, 0% utilization before and after);
other GPUs on the host were shared. At the initial implementation run, this
checkout's model folder was empty, so the available fixture at
`/home/23uec572/Naman_jain/InferenceEngine/models/` was used. Larger fixtures
were downloaded and tested in the extension recorded below.

### Per-prompt evidence

Every output from the forced baseline and forced split-KV full suites was
identical as decoded text for both linear backends (24/24 prompt/backend
outputs). In each suite, custom and cuBLAS token IDs matched for every
prompt, and each logits check reported zero non-finite values. `auto` also
completed all prompts and matched baseline decoded text 24/24; its custom and
cuBLAS token IDs matched within every case. The table lists the input and
generation lengths checked per prompt; the complete baseline/split timing
pairs are in the linked `BENCHMARK.md` table.

| Prompt | Input tokens | Generated / decode steps | Baseline vs split-KV output | Result |
|---|---:|---:|---|---|
| 1 - Tiny context | 33 | 13 / 13 | Identical, custom and cuBLAS | Pass |
| 2 - Short context | 45 | 16 / 15 | Identical, custom and cuBLAS | Pass |
| 3 - Medium context | 154 | 16 / 15 | Identical, custom and cuBLAS | Pass |
| 4 - Long context | 321 | 16 / 15 | Identical, custom and cuBLAS | Pass |
| 5 - Long context with repeated structure | 282 | 16 / 15 | Identical, custom and cuBLAS | Pass |
| 6 - Multi-step arithmetic | 56 | 16 / 15 | Identical, custom and cuBLAS | Pass |
| 7 - Compare totals | 73 | 16 / 15 | Identical, custom and cuBLAS | Pass |
| 8 - Exact format | 73 | 16 / 15 | Identical, custom and cuBLAS | Pass |
| 9 - Time extraction | 78 | 16 / 15 | Identical, custom and cuBLAS | Pass |
| 10 - Approximately 1K-token context | 1,006 | 1 / 1 | Identical, custom and cuBLAS | Pass |
| 11 - Approximately 4K-token context | 4,036 | 1 / 1 | Identical, custom and cuBLAS | Pass |
| 12 - Approximately 8K-token context | 8,076 | 2 / 2 | Identical, custom and cuBLAS | Pass |

### Targeted sequence and kernel evidence

The isolated benchmark used 50 calls per sample, five warmups, five
alternating samples per path, stream synchronization, and median per-call
timing. Its public attention calls include output/scratch allocation and the
split merge. Every output matched the baseline within the recorded max
absolute difference.

| Cache tokens | Baseline ms | Split-KV ms | Speedup | Max output difference | Result |
|---:|---:|---:|---:|---:|---|
| 1,023 | 0.1183 | 0.1240 | 0.95x | 0.000e0 | Pass |
| 1,024 | 0.1150 | 0.1129 | 1.02x | 0.000e0 | Pass |
| 1,025 | 0.1091 | 0.1132 | 0.96x | 0.000e0 | Pass |
| 2,048 | 0.2091 | 0.1136 | 1.84x | 5.239e-10 | Pass |
| 4,096 | 0.3840 | 0.1067 | 3.60x | 3.492e-10 | Pass |
| 8,192 | 1.2019 | 0.1691 | 7.11x | 2.474e-10 | Pass |

Separate full-model runs exercised the same six input lengths with FP32 and
FP16 attention/cache, generated 16 tokens in 15 decode steps at each case,
and matched decoded output text at all 12 precision/context combinations.
Decode duration per case (baseline / split-KV) was:

| Input tokens | FP32 ms | FP16 ms |
|---:|---:|---:|
| 1,023 | 144.29 / 147.22 | 146.88 / 148.64 |
| 1,024 | 144.01 / 145.78 | 146.06 / 147.68 |
| 1,025 | 144.51 / 145.88 | 147.13 / 148.70 |
| 2,048 | 200.41 / 148.21 | 200.01 / 149.66 |
| 4,096 | 309.02 / 149.08 | 306.48 / 149.92 |
| 8,192 | 526.70 / 152.94 | 520.22 / 155.17 |

The auto-dispatch edge was checked separately with 2,047, 2,048, and 2,049
input tokens and one decode step. Their first cache lengths were 2,048,
2,049, and 2,050, respectively; auto used baseline for the first and split-KV
for the latter two. All three outputs matched the baseline. Since each case
measured only one decode step, the timings are retained in raw logs as a
dispatch/correctness check rather than a speed claim.

The results support the 2,048-token dispatch threshold on this V100/model
shape: isolated attention is 1.84x faster at 2K, increasing to 7.11x at 8K;
full-model decode is 1.34–3.44x faster at 2K–8K in FP32 and 1.34–3.35x in
FP16. Forced split-KV is about 1–5% slower below the crossover. The full
suite and raw logs, including each custom/cuBLAS prompt timing, are maintained
in [`BENCHMARK.md`](BENCHMARK.md).

### Validation and archived logs

| Check | Result |
|---|---|
| `cargo check --all-targets` | Passed after adding the split-KV API and benchmark example. |
| `cargo test --all-targets` | Passed: 2 library tests; binary and all three example targets passed with 0 tests. |
| NVRTC runtime compile and short split-KV decode | Passed on GPU 1; FP32 inference completed. |
| Isolated attention comparison at six cache lengths | Passed; max absolute difference at most 5.239e-10. |
| Synthetic full-model cases, FP32 and FP16 | Passed all 12 precision/length cases with identical decoded text. |
| Auto threshold at input lengths 2,047 / 2,048 / 2,049 | Passed; first decode cache lengths 2,048 / 2,049 / 2,050; auto output matched baseline in all three cases. |
| `BASE_PROMPTS.txt`, forced baseline vs split-KV | Passed all 12 prompts on custom and cuBLAS; 24/24 decoded outputs identical, token IDs identical within each run, zero non-finite logits. |
| `BASE_PROMPTS.txt`, auto dispatch | Passed all 12 prompts on custom and cuBLAS; 24/24 decoded outputs matched baseline. |

Raw logs are in
[`benchmark-results/split-kv-decode-2026-12-03/`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/split-kv-decode-2026-12-03/).
Commands and the detailed per-prompt table are in
[`BENCHMARK.md`](BENCHMARK.md). At this initial run, larger-model thresholds
were unmeasured; later checkpoint results are documented below. Do not
extrapolate V100 results to other GPUs.

### Larger-model extension (same working-tree change)

Downloaded and validated pinned snapshots of Qwen2.5-1.5B, 3B, 7B, and 14B.
The current files live under the gitignored `models/` directory for 1.5B/3B;
7B/14B use `/tmp/InferenceEngine-models/` with symlinks in `models/` because
the home quota limited storage. Exact Hub revisions and sizes are recorded in
[`MODEL_CHECKPOINTS.md`](MODEL_CHECKPOINTS.md). The single-layer benchmark was
run for every model's query/KV head shape. At 2,048 tokens, split-KV speedups
were 1.79x (1.5B), 1.79x (3B), 1.82x (7B), and 1.81x (14B); at 8,192 tokens
they were 6.84x, 6.72x, 6.14x, and 3.32x respectively. At 1,023–1,025 tokens
the split path was 4–8% slower. Every output difference was at most
8.367e-10. These kernel measurements used F32 inputs on Tesla V100-SXM2-32GB
GPU 1 and the same alternating median timing method as the initial shape.

The complete 12-prompt baseline/auto suite ran per checkpoint with FP32
attention/cache and `--max-tokens 16`. The 1.5B/3B used F32 projection weights
with custom and cuBLAS; 7B/14B used INT8 weights with custom linear to fit GPU
memory. Auto matched baseline decoded text on all 48 model/prompt cases. Both
linear backends generated identical token IDs for 1.5B/3B; all logit checks
had zero non-finite values. The single-backend 7B/14B logs report successful
completion, but do not include the cross-backend logit finite-value check.
Prompt 11 (4,036 input tokens) and prompt 12 (8,076) show the long context
decode changes:

| Model | Weight format / linear backend | 4K prompt baseline → auto | 8K prompt baseline → auto | Text matches |
|---|---|---:|---:|---|
| Qwen2.5-1.5B | F32 / custom + cuBLAS | 56.27 → 35.24 ms | 89.38 → 42.16 ms | 12/12 |
| Qwen2.5-3B | F32 / custom + cuBLAS | 42.89 → 29.95 ms | 67.46 → 36.25 ms | 12/12 |
| Qwen2.5-7B | INT8 / custom | 568.13 → 415.13 ms | 791.43 → 434.27 ms | 12/12 |
| Qwen2.5-14B | INT8 / custom | 1,040.00 → 779.14 ms | 585.39 → 407.59 ms | 12/12 |

These are single-run prompt measurements. Timing is per-prompt decode time;
the table excludes model loading and prefill. The 14B INT8 checkpoint requires
about 16 GiB estimated resident weight memory and takes a separate startup and
upload period before each policy run. GPU 1 was used serially for all models
to avoid cross-run inference contention; other host GPUs were shared. Per-
prompt timings, generation counts, speed ratios, and baseline/auto text
comparisons are in
[`benchmark-results/split-kv-decode-2026-12-03/other-model-per-prompt.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/split-kv-decode-2026-12-03/other-model-per-prompt.csv).
Raw logs include full output, custom/cuBLAS token comparisons, and finite-logit
checks. The detailed shape-specific kernel table and reproduction commands
are in [`BENCHMARK.md`](BENCHMARK.md).

| Additional check | Result |
|---|---|
| `--check-model`, 1.5B / 3B / 7B / 14B | Passed; 1.54B / 3.09B / 7.62B / 14.77B parameters validated. |
| Isolated GQA shape microbenchmarks | Passed all 24 shape/length cases; max absolute output difference 8.367e-10. |
| 1.5B and 3B prompt suites | 12/12 baseline/auto text matches per model; custom/cuBLAS IDs identical; zero non-finite logits. |
| 7B and 14B prompt suites | 12/12 baseline/auto text matches per model; both runs completed successfully. |

### Prefill control for split-KV dispatch

Follow-up benchmark for commit `efc21f8`: compare the existing GEMM+attention
prefill path with decode-attention policy set to `baseline` and `auto`. Each
input length used `--bench-prefill --bench-repeat 3`; prefill time is the
median of three repeated calls. All cases used Tesla V100-SXM2-32GB GPU 1,
CUDA 12.4, driver 550.144.03, custom linear, and FP32 attention/cache. The
1.5B/3B models used F32 projection weights; 7B/14B used INT8. Models were run
serially on GPU 1. The 14B command used `--max-tokens 1` (zero decode steps)
to isolate prefill; 1.5B/3B/7B used `--max-tokens 16`.

Prefill medians in milliseconds are baseline / auto:

| Model | 1,023 tokens | 2,048 tokens | 4,096 tokens | 8,192 tokens | Output match |
|---|---:|---:|---:|---:|---|
| Qwen2.5-1.5B | 720.45 / 721.36 | 1,580 / 1,580 | 3,720 / 3,720 | 10,350 / 10,340 | 4/4 |
| Qwen2.5-3B | 1,420 / 1,410 | 2,970 / 2,970 | 6,870 / 6,860 | 18,450 / 18,460 | 4/4 |
| Qwen2.5-7B | 2,950 / 2,950 | 6,230 / 6,230 | 13,600 / 13,600 | 33,760 / 33,760 | 4/4 |
| Qwen2.5-14B | 6,360 / 6,350 | 12,950 / 12,950 | 29,280 / 29,270 | 74,150 / 74,150 | 4/4 |

Across the 16 comparisons, auto's prefill medians differed by at most 0.7%
from baseline. All four baseline/auto generated outputs matched per model.
This confirms decode-attention dispatch leaves the prefill path unchanged;
the long-context improvements apply to decode. Detailed per-context prefill
and decode timings are in
[`benchmark-results/split-kv-decode-2026-12-03/prefill-context-comparison.csv`](https://github.com/namanjain2005/inferengeEngineLogs/blob/main/benchmark-results/split-kv-decode-2026-12-03/prefill-context-comparison.csv).
All eight raw baseline/auto context logs are in the same result directory and
use the prefix `prefill-contexts-qwen2.5-`.

### Optional split-KV GEMM prefill

Implemented an opt-in causal split-KV prefill backend. Each query tile computes
partial online-softmax outputs over 2,048-token K/V partitions, then reduces
them with a stable online-softmax merge. FP32 and FP16 attention/cache formats
are supported. `--prefill-attention split-kv` selects it and
`flash-vs-split-kv` runs an A/B; the existing Flash path remains the default.

Validation on Tesla V100-SXM2-32GB GPU 1, CUDA 12.4, driver 550.144.03:

| Check | Result |
|---|---|
| `cargo test --all-targets` | Passed: 2 library tests; main and all three example targets compiled and ran their zero-test harnesses. |
| `BASE_PROMPTS.txt`, Qwen2.5 0.5B/1.5B/3B F32 weights | 12/12 prompts per model. Flash/split-KV token IDs matched on custom and cuBLAS linear paths; no non-finite logits. |
| `BASE_PROMPTS.txt`, Qwen2.5 7B/14B INT8 weights | 12/12 prompts per model. Flash/split-KV output token IDs matched; no non-finite logits. Custom linear used due to memory limits. |
| Three-repeat GEMM context A/B, 0.5B/1.5B/3B F32 and 7B/14B INT8 | Passed context boundaries at 2,047/2,048/2,049 tokens and long contexts through 8,192 (shape subsets archived in raw logs). Same generated token for each case; no non-finite logits. |
| Three-repeat GEMM context A/B, 0.5B FP16 | Passed at 2,047/2,048/2,049/4,096/8,192. Same generated token; no non-finite logits; max absolute logit error 0.1939 at 8,192. Split-KV was slower (0.41–0.68x Flash/split ratio). |
| Decode split-KV shared-helper regression, 0.5B F32 | Baseline vs split-KV decode on all 12 prompts with max 4 generated tokens; output text matched 12/12, including 1K/4K/8K prompts. |

In the FP32 prefill context and prompt measurements, split-KV performance was
near parity with Flash (mostly 0.97–1.04x Flash/split), with no stable
crossover. The generic FP16 split path regressed significantly. The backend
therefore stays opt-in and no automatic prefill threshold was introduced.
The detailed context table, long-prompt timings, setup, commands, and raw logs
are documented in [`BENCHMARK.md`](BENCHMARK.md) and
[`benchmark-results/split-kv-decode-2026-12-03`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/split-kv-decode-2026-12-03).

## Query-tiled FlashAttention-2 prefill (working tree against `c6f94e6`)

Change summary: add an opt-in FlashAttention-2-style FP16 causal prefill kernel
for the V100 path. Each CTA owns 64 packed `(query position, query head)` rows
and streams 32-key K/V tiles. Four warps own 16 rows each; Q and the FP32
output accumulator stay in registers for the whole key loop, and the online
softmax is warp-local, reduced with XOR shuffles. K and V use separate shared
buffers, so there is no transposed-V pass. The kernel needs two block barriers
per key tile and no shared-memory output staging: the Volta `m16n16k16`
accumulator layout is decoded per lane so each lane rescales and writes its own
output elements. The kernel is templated on head dimension and instantiated for
64 and 128; other head dimensions fall back to the existing fused GQA kernel.

CLI/backend wiring: `--prefill-attention flash-v2` selects the path,
`flash-vs-v2` and `v2-vs-cutlass` run A/B comparisons, and `all` includes it.
It requires `--attention-format f16`. The existing `flash` path remains the
default, so this is an opt-in change.

Two diagnostic example targets were added:

- `examples/attention_prefill_bench.rs` times the public
  `AttentionKernel::forward_prefill_f16` path for Flash, FlashV2, split-KV, and
  CUTLASS FMHA with deterministic inputs, and reports the max absolute
  difference against Flash.
- `examples/attention_prefill_edge_check.rs` checks Flash and FlashV2 against a
  CPU FP32 reference across the 64-row CTA, 32-key tile, and
  `start_pos`/KV-cache boundaries.

`half` was added as a dev-dependency for deterministic FP16 inputs in these
examples.

Environment: Tesla V100-SXM2-32GB GPU 1, CUDA 12.4, driver 550.144.03. GPU 1
was idle at the start of the isolated runs; other GPUs on the host were shared.
All attention Q/K/V and KV cache used FP16. Projection weights and linear paths
were: 0.5B F32/custom; 1.5B FP16/custom and FP16/cuBLAS; 3B and 7B
FP16/cuBLAS; 14B INT8/custom. Timings are snapshots on a shared host, not a
controlled multi-tenant benchmark.

Measurement method:

- Isolated attention: 3 timed iterations per sample, 5 alternating-order
  samples, stream synchronization, and the median per-call time. The public
  entry point includes Q/output FP16 casts, output allocation, kernel launch,
  and synchronization.
- Full-model contexts: `--bench-prefill --bench-repeat 3 --max-tokens 1`; the
  printed value is the median of three synchronized full-model prefill calls.
  Both paths received identical tokens and weights.
- Prompt suite: `--max-tokens 48`, one run per prompt, decode pinned to
  `--decode-attention baseline` to isolate prefill. Input tokens and the
  post-prefill next token/logits were compared between paths.

### Isolated attention benchmark

The table is milliseconds per single attention layer. `Flash/V2` is the
existing fused GQA Flash time divided by the new kernel's time. CUTLASS FMHA
and split-KV are absolute times; split-KV is also shown relative to Flash in
the text below. The last column is FlashV2's maximum absolute output difference
from Flash.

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

The new kernel is 1.60–7.89x faster than the existing fused GQA Flash kernel
across these shapes and contexts. Split-KV is 0.25–0.54x of Flash in the same
runs, so it is not competitive for prefill. CUTLASS FMHA is faster through
2K (its one-CTA-per-32-query-token grid exposes more parallelism at short
contexts), while FlashV2 is faster at 4K and 8K, where the 64-row CTA and K/V
reuse win. The largest FlashV2 output difference from Flash is 6.104e-5.

### Full-model context benchmark

All rows are end-to-end GEMM-plus-attention prefill, not isolated attention.
The three context lengths around 2K cross the KV-cache growth boundary.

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

### Full prompt suite

The full `BASE_PROMPTS.txt` suite ran on every available model with both
linear backends where the resident weight set fit. All 12 prompts completed on
every configuration, all logits were finite, and 107/108 token-ID comparisons
were identical. The single divergence was Qwen2.5-3B prompt 4 (321 tokens) on
the cuBLAS path, which diverged at token 42. The same prompt and attention
paths matched with custom linear, a separate V2-vs-CUTLASS run on cuBLAS also
diverged at token 42, and the isolated kernel matches the CPU reference at this
length. The divergence is therefore a cuBLAS-path greedy near-tie rather than a
kernel error.

| Model / weights / linear | Prompts | Identical token IDs | Divergence | Max logit diff | Non-finite logits |
|---|---:|---:|---|---:|---:|
| Qwen2.5-0.5B / F32 / custom | 12 | 12 | none | 3.437e-2 | 0 |
| Qwen2.5-0.5B / FP16 / cuBLAS | 12 | 12 | none | 1.279e-1 | 0 |
| Qwen2.5-1.5B / FP16 / custom | 12 | 12 | none | 2.919e-2 | 0 |
| Qwen2.5-1.5B / FP16 / cuBLAS | 12 | 12 | none | 1.098e-1 | 0 |
| Qwen2.5-3B / FP16 / custom | 12 | 12 | none | 4.320e-2 | 0 |
| Qwen2.5-3B / FP16 / cuBLAS | 12 | 11 | prompt 4 at token 42 | 6.117e-2 | 0 |
| Qwen2.5-7B / FP16 / custom | 12 | 12 | none | 4.264e-2 | 0 |
| Qwen2.5-7B / FP16 / cuBLAS | 12 | 12 | none | 4.790e-2 | 0 |
| Qwen2.5-14B / INT8 / custom | 12 | 12 | none | 1.188e-1 | 0 |

Long-prompt prefill timings from those runs (Flash / FlashV2):

| Model / linear | ~1K prompt | ~4K prompt | ~8K prompt | Prompt token agreement |
|---|---:|---:|---:|---|
| Qwen2.5-0.5B / custom | 190.70 / 170.36 ms | 934.06 / 676.33 ms | 2.40 / 1.41 s | 12/12 |
| Qwen2.5-0.5B / cuBLAS | 49.59 / 28.76 ms | 382.96 / 129.33 ms | 1.30 / 0.302 s | 12/12 |
| Qwen2.5-1.5B / custom | 665.39 / 644.64 ms | 2.69 / 2.38 s | 5.95 / 4.70 s | 12/12 |
| Qwen2.5-1.5B / cuBLAS | 96.72 / 77.11 ms | 620.37 / 305.42 ms | 1.96 / 0.722 s | 12/12 |
| Qwen2.5-3B / custom | 1.35 / 1.33 s | 5.19 / 4.82 s | 11.06 / 9.57 s | 12/12 |
| Qwen2.5-3B / cuBLAS | 154.82 / 131.62 ms | 925.00 / 549.97 ms | 2.76 / 1.28 s | 11/12 (prompt 4) |
| Qwen2.5-7B / custom | 2.87 / 2.83 s | 11.70 / 11.10 s | 24.84 / 22.46 s | 12/12 |
| Qwen2.5-7B / cuBLAS | 268.74 / 236.22 ms | 1.56 / 0.976 s | 4.63 / 2.26 s | 12/12 |
| Qwen2.5-14B / custom | 6.08 / 5.94 s | 24.71 / 22.54 s | 53.68 / 45.01 s | 12/12 |

Full per-prompt timings for every model are in [`BENCHMARK.md`](BENCHMARK.md).
The raw prompt and context logs are in
[`benchmark-results/flash-v2-prefill-2026-12-03`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/flash-v2-prefill-2026-12-03).

### Edge checks and validation

| Check | Result |
|---|---|
| `nvcc -ptx -arch=compute_70 -std=c++17 -O3 src/kernels/layer/attention.cu` | Passed; the new template instantiated for D=64 and D=128. The only warnings were pre-existing unused declarations. |
| `cargo test --all-targets` | Passed: 2 library tests; binary and all example targets compiled and ran their zero-test harnesses. |
| CPU-reference edge check, 44 configurations per path | Passed. Batches 1/2/31/32/33/63/64/65/127/128/129, `start_pos` 0 and 96, shapes (14/2, D=64) and (12/2, D=128). Worst max absolute difference was 3.154e-4 for both Flash and FlashV2. |
| Isolated attention A/B, 20 shape/context cases | Passed; max FlashV2-vs-Flash output difference 6.104e-5; no non-finite outputs. |
| Full-model context A/B, 21 cases | Passed; all generated token IDs matched; no non-finite logits. |
| `BASE_PROMPTS.txt`, nine model/linear configurations | Passed; 107/108 token-ID comparisons identical; the 3B prompt-4 divergence is reproduced by V2-vs-CUTLASS. |
| 3B V2-vs-CUTLASS prompt suite | 11/12 identical; the same prompt 4 diverges at token 42. |

The edge check crosses the 64-row CTA boundary (batches 63/64/65 and
127/128/129), the 32-key K/V tile boundary, and a non-zero `start_pos` that
models KV-cache growth. The targeted cases are archived in
`edge-check.log`; the benchmark and context logs are in the same result
directory.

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
faster choice at 4K–8K.
## Optimized FP16 decode attention and adaptive split-KV (working tree)

Change summary: improved decode attention for FP16 KV cache. Added
`attention_decode_flash_v2_f16_64` - a 128-thread, one-CTA-per-query-head
kernel for head_dim 64 that keeps the FP32 output accumulator in registers,
stages Q/K/V tiles in shared memory with vectorized 16-byte loads, and uses
warp-shuffle online softmax with fewer barriers than the old decode kernel.
Added adaptive split-KV scheduling (`decode_split_config`) that targets ~80
SMs worth of CTAs with 256-1024 token chunks, replacing the fixed 1024-token
split. The old decode split-kv CUDA macro now accepts `chunk_size` so F32 and
D=128 FP16 split-kv paths also benefit from adaptive scheduling. For D=128, the
v2 decode kernel regressed on V100 due to 33KB shared-memory occupancy; the
dispatch keeps the old D=128 baseline kernel and uses adaptive split-kv
scheduling, while D=64 uses the new kernel.

Environment: Tesla V100-SXM2-32GB GPU 1, CUDA 12.4, driver 550.144.03.
Attention/cache FP16 for the f16 microbench; prompt-suite configs as listed.

### Decode microbench (old vs new, FP16 attention/cache, median of 5 samples x 20 iters)

| Shape | Seq | Old baseline | New baseline | Old split-KV | New split-KV | New base/old | New split/old | Max diff new base/split |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5B (14/2, D=64) | 1023 | 0.1268ms | 0.1090ms | 0.1332ms | 0.0471ms | 1.16x | 2.83x | 1.192e-7 |
| 0.5B (14/2, D=64) | 1024 | 0.1258ms | 0.1098ms | 0.1317ms | 0.0477ms | 1.15x | 2.76x | 5.960e-8 |
| 0.5B (14/2, D=64) | 2048 | 0.2367ms | 0.2038ms | 0.1325ms | 0.0595ms | 1.16x | 2.23x | 0.000e0 |
| 0.5B (14/2, D=64) | 4096 | 0.4577ms | 0.3919ms | 0.1329ms | 0.0912ms | 1.17x | 1.46x | 0.000e0 |
| 0.5B (14/2, D=64) | 8192 | 0.8215ms | 0.7677ms | 0.1277ms | 0.1237ms | 1.07x | 1.03x | 0.000e0 |
| 1.5B/3B (12/2, D=128) | 1023 | 0.1061ms | 0.1257ms | 0.1135ms | 0.0567ms | 0.84x | 2.00x | 2.384e-7 |
| 1.5B/3B (12/2, D=128) | 1024 | 0.1057ms | 0.1241ms | 0.1112ms | 0.0503ms | 0.85x | 2.21x | 5.960e-8 |
| 1.5B/3B (12/2, D=128) | 2048 | 0.1982ms | 0.2345ms | 0.1128ms | 0.0604ms | 0.85x | 1.87x | 5.960e-8 |
| 1.5B/3B (12/2, D=128) | 4096 | 0.3830ms | 0.4153ms | 0.1126ms | 0.0877ms | 0.92x | 1.28x | 5.960e-8 |
| 1.5B/3B (12/2, D=128) | 8192 | 1.0096ms | 1.0681ms | 0.1556ms | 0.1637ms | 0.95x | 0.95x | 5.960e-8 |
| 7B (28/4, D=128) | 1023 | 0.1055ms | 0.1070ms | 0.1116ms | 0.0557ms | 0.99x | 2.00x | 5.960e-8 |
| 7B (28/4, D=128) | 1024 | 0.1063ms | 0.1050ms | 0.1129ms | 0.0550ms | 1.01x | 2.05x | 1.192e-7 |
| 7B (28/4, D=128) | 2048 | 0.1971ms | 0.1977ms | 0.1134ms | 0.0904ms | 1.00x | 1.25x | 5.960e-8 |
| 7B (28/4, D=128) | 4096 | 0.5149ms | 0.5154ms | 0.1543ms | 0.1557ms | 1.00x | 0.99x | 5.960e-8 |
| 7B (28/4, D=128) | 8192 | 1.0148ms | 1.0149ms | 0.1693ms | 0.1692ms | 1.00x | 1.00x | 0.000e0 |

D=64 gets both kernel and scheduling wins. D=128 baseline is kept on the old
kernel after a v2 shared-memory-occupancy regression; D=128 split-kv keeps the
old kernel but uses adaptive chunking, which helps most near 1K-2K where the
old fixed 1024-token split underfilled the GPU.

### End-to-end prompt suite (BASE_PROMPTS.txt, 12 prompts, --max-tokens 48, --prefill-attention flash-vs-v2, --decode-attention auto)

Correctness: 107/108 token-ID comparisons identical, 0 non-finite logits. The
single divergence is 3B cuBLAS prompt 4 at token 42, the same greedy near-tie
seen before this change.

| Config | New identical | Old identical | Avg decode tok/s old | Avg decode tok/s new | New/old decode |
|---|---:|---:|---:|---:|---:|
| 0.5B F32 custom | 12/12 | 12/12 | 134.68 | 139.56 | 1.036x |
| 0.5B FP16 cuBLAS | 12/12 | 12/12 | 111.77 | 127.69 | 1.142x |
| 1.5B FP16 custom | 12/12 | 12/12 | 52.05 | 52.19 | 1.003x |
| 1.5B FP16 cuBLAS | 12/12 | 12/12 | 85.94 | 95.21 | 1.108x |
| 3B FP16 custom | 12/12 | 12/12 | 30.47 | 30.45 | 0.999x |
| 3B FP16 cuBLAS | 11/12 | 11/12 | 60.34 | 58.64 | 0.972x |
| 7B FP16 custom | 12/12 | 12/12 | 17.38 | 17.39 | 1.001x |
| 7B FP16 cuBLAS | 12/12 | 12/12 | 36.91 | 37.04 | 1.004x |
| 14B INT8 custom | 12/12 | 12/12 | 20.97 | 20.96 | 1.000x |

Decode speedup is largest where attention is a larger fraction of decode time
(small FP16 cuBLAS configs) and where the D=64 v2 kernel applies. Custom-GEMV
and larger D=128 models are dominated by projection cost in these short decode
runs; split-kv adaptive scheduling still improves long-context split-kv
microbench cases as shown above.

### Validation

| Check | Result |
|---|---|
| `cargo test --all-targets` | Passed. |
| `nvcc -ptx -arch=compute_70 -std=c++17 -O3 src/kernels/layer/attention.cu` | Passed. |
| F16 decode correctness check (D=64/128, 7 seq lengths x 4 shapes) | Max f32-vs-f16 diff 5.929e-5 (expected f16 storage rounding); baseline-vs-split max diff 2.384e-7. |
| Prefill edge check `attention_prefill_edge_check` | Passed; worst max abs diff 3.154e-4 for Flash and FlashV2, unchanged. |
| Full BASE_PROMPTS 9 configs (new) | 107/108 identical; 0 non-finite; same 3B/cuBLAS prompt-4 near-tie. |
| Full BASE_PROMPTS 9 configs (old) | Same correctness pattern for comparison. |

Raw logs: [`benchmark-results/decode-v2-2026-12-03`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/decode-v2-2026-12-03).

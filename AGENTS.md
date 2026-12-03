# Repository workflow

When making a substantive change, first inspect the relevant history and the
existing validation/benchmark documentation. Run the complete test suite (all
targets, not a sample or an aggregate-only benchmark), then run the relevant
end-to-end checks. For performance-sensitive or behavior-changing work, record
results per test case and per relevant benchmark path, including correctness,
hardware/model/configuration, command, and timing method. Compare against the
previous behavior where both revisions can be run fairly; label missing or
non-comparable historical measurements instead of inferring them.

Update `HISTORY_BENCHMARK.md` for major changes with a commit-level summary and
per-test evidence, and update `BENCHMARK.md` when results concern its existing
prefill/backend comparisons. Keep test and benchmark results reproducible and
identify environmental limits such as missing model fixtures or shared GPU
load. Run Cargo's full target set with:

```bash
cargo test --all-targets
```

This repo's GPU inference prompt suite is an end-to-end test in addition to
Cargo's test harness. Run every prompt from `BASE_PROMPTS.txt` on each available
model/backend relevant to the change; keep output/timing per prompt. The prompt
suite can be run with:

```bash
cargo run --release -- --gpu <id> --model-dir <model-dir> \
  --max-tokens 16 --linear both
```

Use `--bench-prefill --bench-repeat 3` when comparing prefill paths. Don't
report suite averages as a substitute for per-prompt results. For a change that
adds an edge condition (such as KV-cache growth), add a targeted case that
crosses that boundary and report it separately.

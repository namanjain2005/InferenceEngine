# Tested checkpoints

The engine was exercised with Qwen2.5 instruct checkpoints from 0.5B to 14B.
For the requested 8B and 13B sizes, the available official 7B and 14B models
were used as the closest substitutes. The official Qwen2.5 repositories
declare Apache 2.0 licensing.

| Local directory | Hugging Face repository | Pinned revision | Parameters | Source weights |
|---|---|---|---:|---:|
| `/home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-1.5B-Instruct` | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | 1,543,714,304 | 2.9 GB |
| `/home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-3B-Instruct` | [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | 3,085,938,688 | 5.8 GB |
| `/home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-7B-Instruct` → `/tmp/InferenceEngine-models/Qwen2.5-7B-Instruct` | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | `a09a35458c702b33eeacc393d103063234e8bc28` | 7,615,616,512 | 15 GB |
| `/home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-14B-Instruct` → `/tmp/InferenceEngine-models/Qwen2.5-14B-Instruct` | [`Qwen/Qwen2.5-14B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | 14,770,033,664 | 28 GB |

Download the exact tested snapshots with the Hugging Face CLI:

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --include '*.json' --include 'model-*.safetensors' \
  --local-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-1.5B-Instruct

hf download Qwen/Qwen2.5-3B-Instruct \
  --revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --include '*.json' --include 'model-*.safetensors' \
  --local-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-3B-Instruct

hf download Qwen/Qwen2.5-7B-Instruct \
  --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --include '*.json' --include 'model-*.safetensors' \
  --local-dir /tmp/InferenceEngine-models/Qwen2.5-7B-Instruct

hf download Qwen/Qwen2.5-14B-Instruct \
  --revision cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8 \
  --include '*.json' --include 'model-*.safetensors' \
  --local-dir /tmp/InferenceEngine-models/Qwen2.5-14B-Instruct
```

The checkpoint files are intentionally not stored in Git. The four snapshots
take about 52 GB. This checkout's own `models/` directory is empty; the 1.5B
and 3B files are in the shared model directory shown in the table, and 7B/14B
are under `/tmp/InferenceEngine-models/` with symlinks in that shared model
directory because the home-volume quota prevented storing them there.
`--check-model` passed on all four downloaded snapshots. On another machine,
choose local directories with enough free space and update `--model-dir`
accordingly.

To validate each downloaded snapshot and reproduce the full 12-prompt suite
configurations from the split-KV comparison, use:

```bash
cargo run --release -- --gpu 1 --model-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-1.5B-Instruct \
  --max-tokens 16 --linear both --weight-format f32 --decode-attention auto
cargo run --release -- --gpu 1 --model-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-3B-Instruct \
  --max-tokens 16 --linear both --weight-format f32 --decode-attention auto
cargo run --release -- --gpu 1 --model-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-7B-Instruct \
  --max-tokens 16 --linear custom --weight-format int8 --decode-attention auto
cargo run --release -- --gpu 1 --model-dir /home/23uec572/Naman_jain/InferenceEngine/models/Qwen2.5-14B-Instruct \
  --max-tokens 16 --linear custom --weight-format int8 --decode-attention auto
```

`BASE_PROMPTS.txt` is the source of the 12 cases. Split-KV baseline/auto
comparisons on all four checkpoints are documented in [`BENCHMARK.md`](BENCHMARK.md).
Full captured outputs and per-prompt timings from earlier precision runs are archived in
[`benchmark-results/precision-2026-10-20/`](https://github.com/namanjain2005/inferengeEngineLogs/tree/main/benchmark-results/precision-2026-10-20/)
and summarized in [`HISTORY_BENCHMARK.md`](HISTORY_BENCHMARK.md).

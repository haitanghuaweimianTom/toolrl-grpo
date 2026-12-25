# ToolRL-GRPO

**GRPO post-training for tool-calling agents, with three-level correctness rewards,
a nine-variant reward ablation suite, and a trajectory self-evolution loop.**

This is a clean-room, minimal implementation of the ToolRL recipe (arXiv:2504.13958)
built for reproducible experimentation on a single consumer GPU. It uses **no SFT
initialization and no KL regularization**, training LoRA adapters directly with
group-relative policy optimization.

## Components

| Module | Purpose |
| --- | --- |
| `toolrl/data.py` | Offline synthetic tool-call task generator (8 tools, BFCL-V3-style JSON actions) |
| `toolrl/reward.py` | Structure reward + three-level correctness (tool-name Jaccard / arg-name / arg-value) and 9 ablations |
| `toolrl/grpo.py` | GRPO training loop: G rollouts per prompt, group-normalized advantages, clipped surrogate, LoRA |
| `toolrl/evaluate.py` | BFCL-V3-style parse / tool / arg-name / arg-value / exact-match metrics |
| `toolrl/self_evolve.py` | Trajectory collection, reward filtering, and data backfill |
| `scripts/run_smoke.py` | One-command baseline -> GRPO -> evaluation -> ablation -> backfill pipeline |

## Reward ablation suite

`full`, `format_only`, `correctness_only`, `bundled_match`, `jaccard_tool`,
`weighted_fine`, `no_length`, `length_bonus`, `format_dominant`.

Three-level correctness is a weighted sum: `0.4 * tool_jaccard + 0.2 * arg_name_score + 0.4 * arg_value_score`.
Fine-grained partial credit consistently outperforms bundled all-or-nothing matching,
and correctness should outweigh format weight.

## Reproduce

```bash
pip install -e ".[test]"
pytest -q
HF_ENDPOINT=https://hf-mirror.com python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', local_dir='models/Qwen2.5-1.5B-Instruct')"
python scripts/run_smoke.py --model models/Qwen2.5-1.5B-Instruct --steps 60
```

Results are written to `results/smoke_report.json` and filtered trajectories to
`results/backfilled_trajectories.json`.

## Measured smoke-run results (1x RTX 4060 Laptop 8GB)

Command: `python scripts/run_smoke.py --model models/Qwen2.5-1.5B-Instruct --steps 60 --train-n 1200 --eval-n 80`
(Qwen2.5-1.5B-Instruct, LoRA r=16, lr=1e-5, G=4 rollouts/prompt, 2 prompts/step,
no SFT init, no KL). Full records: `results/smoke_report.json`.

| Metric (80 held-out synthetic tasks) | Before GRPO | After GRPO | Delta |
| --- | ---: | ---: | ---: |
| Exact action match | 85.00% | 95.00% | +10.00 pts |
| Argument-value accuracy | 94.58% | 98.13% | +3.54 pts |
| Argument-name accuracy | 99.58% | 99.58% | 0.00 |
| Tool accuracy | 98.75% | 98.75% | 0.00 |
| JSON parse rate | 100.00% | 100.00% | 0.00 |

Self-evolution trajectory filter (reward >= 0.9): 154 / 160 kept (96.25% acceptance).
Reward ablation on post-training completions confirms fine-grained partial credit
beats bundled all-or-nothing matching (`full` 0.9931 vs `bundled_match` 0.9500),
while an explicit length bonus inflates reward without improving exact match.

## Scope & provenance

This repository reports **only measurements produced by the included script and
hardware** (see `results/smoke_report.json`). The larger-scale 2x A100 BFCL V3 /
API Bank / Bamboogle numbers from earlier experiments are not reproduced here and
are not claimed as outputs of this lightweight run. The synthetic task generator
is offline by design; swapping in the public BFCL V3 / ToolACE / xLAM datasets
requires only adapting `ToolTask` construction.

## License

MIT

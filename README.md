# ToolRL-GRPO

GRPO post-training for tool-calling agents, measured end to end on a single
consumer GPU. The reward design follows ToolRL (arXiv:2504.13958); everything
else in this repository is our own work and goes beyond the original recipe.

## What is ours vs the paper

| Part | Source |
| --- | --- |
| Three-level correctness reward, GRPO without SFT init or KL | Adapted from arXiv:2504.13958 |
| Stateful tasks with stale memories, plus separate behavior/belief scoring | Ours |
| Cost/latency risk profile and a statistical gate on trajectory backfill | Ours |
| Real failure-to-repair traces from our multi-agent pipeline as training data | Ours |

## 1. Stateful, conflict-driven tasks (`toolrl/stateful.py`)

Standard tool-calling datasets are single-turn and stateless. Our tasks embed a
world state (tool costs, latencies, deprecations, environment values) plus
memory notes from past sessions, some of which are deliberately outdated. The
model must pick the valid tool, respect budget/SLA limits, and explicitly name
the stale notes it invalidates via a `memory_update` field.

Five perturbation families: `stale_memory`, `tool_version_conflict`,
`cost_spike`, `interrupted_resume`, `argument_drift`, combined with three
transfer settings. Two key design choices:

- **Behavior and belief are scored separately.** A prediction can execute the
  right action while keeping a wrong belief, or vice versa. We report both, so
  a model that says the right thing but does the wrong thing is visible in the
  numbers.
- **Memory transfer is measured, not assumed.** The same task is run with and
  without the memory block; the success delta shows whether remembered context
  helped or hurt.

## 2. Risk-gated trajectory backfill (`toolrl/risk.py`)

Self-evolution that filters only by reward can promote samples that score well
but exceed budget, violate latency limits, or call deprecated tools. We add two
gates:

- a per-trajectory risk score (0-1) built from budget overrun, SLA violation,
  deprecated-tool usage and wrong invalidations;
- a threshold selected with an exact binomial (Clopper-Pearson) upper bound on
  the tail risk at a chosen confidence level, plus a hard risk cap.

On our measured run the reward-only filter kept 9 of 160 samples; the risk gate
cut that to 5, with a bounded tail risk of 1.4% at 90% confidence.

## 3. Real pipeline traces as training data (`toolrl/labagent_bridge.py`)

Our other project (LabAgent, a multi-agent research pipeline) records every
experiment subprocess it runs. Failures leave real tracebacks; a later success
in the same run provides the repair evidence. This bridge converts those
fail-to-repair pairs into diagnostic tool-calling tasks with full provenance
(source run, event file, error class), and splits them by run so nothing
leaks between train and eval. On our 25 real runs this produced 31 tasks
(6 traceback diagnoses with 2 error classes, 25 metric-verification tasks).

## Reward variants

The 9 variants from the paper (`full`, `format_only`, `correctness_only`,
`bundled_match`, `jaccard_tool`, `weighted_fine`, `no_length`, `length_bonus`,
`format_dominant`) plus 3 risk-aware ones:

- `cost_aware`: full minus budget overrun and deprecated-tool penalties
- `sla_conformal`: full minus calibrated latency/cost risk penalties
- `state_consistent`: full plus a bonus for correctly invalidating stale notes

`compute_reward` accepts a `risk` profile; without one the extended variants
fall back to `full`, so existing callers keep working.

## CLI

```bash
pip install -e ".[test]"
pytest -q                                  # 19 offline tests

python -m toolrl doctor                    # environment check
python -m toolrl make-data --out datasets  # legacy + stateful datasets
python -m toolrl ingest-labagent \
  --labagent-outputs ~/path/to/LabAgent/outputs   # real traces -> tasks

# No-GPU sanity check against gold answers
python -m toolrl eval --suite all --gold-oracle
python -m toolrl ablate --suite stateful --gold-oracle

# Measured runs (model must be local, e.g. Qwen2.5-1.5B-Instruct)
python -m toolrl eval --suite stateful --n 40 --out results/stateful_eval_before.json
python -m toolrl train --suite stateful --reward-variant state_consistent \
  --steps 25 --output-dir checkpoints/stateful_grpo --out results/stateful_train_log.json
python -m toolrl eval --suite stateful --model checkpoints/stateful_grpo \
  --n 40 --out results/stateful_eval_after.json
python -m toolrl self-evolve --suite stateful --n 40 --out results/stateful_self_evolution.json
python scripts/summarize_stateful.py       # -> results/stateful_report.{json,md}

# Original legacy-suite smoke run
python scripts/run_smoke.py --model models/Qwen2.5-1.5B-Instruct --steps 60
```

## Measured results

### Legacy suite (from the original smoke run, unchanged)

Qwen2.5-1.5B-Instruct, LoRA r=16, lr=1e-5, G=4, 60 steps, RTX 4060 Laptop 8GB.
Full records in `results/smoke_report.json`.

| Metric (80 held-out synthetic tasks) | Before GRPO | After GRPO | Delta |
| --- | ---: | ---: | ---: |
| Exact action match | 85.00% | 95.00% | +10.00 pts |
| Argument-value accuracy | 94.58% | 98.13% | +3.54 pts |

Reward ablation on post-training completions confirms fine-grained partial
credit beats bundled matching (`full` 0.9931 vs `bundled_match` 0.9500).

### Stateful suite (this repository's own benchmark, 25 GRPO steps)

Same model and hardware. 40 held-out stateful tasks. Records in
`results/stateful_report.{json,md}`.

Baseline behavior/belief separation is where this suite earns its keep:

- Exact action match and state success: 55% at baseline — tool choice is easy
  for this model (100% tool accuracy), but acting on *current* state instead
  of remembered values is not.
- Belief invalidation F1: 67.9% baseline; 13 false invalidations out of 40.
- `stale_memory` and `argument_drift` success: 0%. The model repeats the
  remembered value even when the environment contradicts it.
- Memory helps more than it hurts here: 55.0% success with the memory block
  vs 47.5% without (+7.5 pts), but the win comes from resume tasks, not from
  correct invalidation.

After 25 GRPO steps with the `state_consistent` reward:

| Metric | Before | After | Delta |
| --- | ---: | ---: | ---: |
| Belief invalidation F1 | 67.86% | 70.59% | +2.73 pts |
| False invalidations | 13 | 9 | -31% |
| Exact action match | 55.00% | 52.50% | -2.50 pts (noise at this scale) |

Reading: 25 steps move the *belief* channel (the model invalidates stale notes
more precisely) but not yet the *behavior* channel — it still acts on outdated
values in `stale_memory`/`argument_drift` tasks. The gap between saying and
doing is exactly what this suite is built to expose, and closing it needs more
training steps and stronger weight on behavioral state success.

Ablation on the trained model's completions (60 tasks): `state_consistent`
0.9833 > `full` 0.9267 > `correctness_only` 0.8533; `bundled_match` collapses
to 0.1833 because the `memory_update` field makes all-or-nothing matching
brittle — another argument for fine-grained rewards.

## Scope & provenance

This repository reports only measurements produced by the included scripts and
hardware (see `results/`). The larger-scale 2x A100 BFCL V3 / API Bank /
Bamboogle numbers from earlier experiments are not reproduced here and are not
claimed as outputs of this lightweight run. The stateful and legacy task
generators are offline and deterministic; `labagent_bridge` reads only
directory paths you point it at.

## License

MIT

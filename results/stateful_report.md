# ToolRL stateful-suite run report

Model: `models/Qwen2.5-1.5B-Instruct` · GRPO, LoRA r=16, no SFT init, no KL

| Metric | Before | After | Delta |
| --- | ---: | ---: | ---: |
| exact_action_match | 55.00% | 52.50% | -2.50 pts |
| state_success | 55.00% | 52.50% | -2.50 pts |
| tool_accuracy | 100.00% | 100.00% | +0.00 pts |
| budget_compliance | 100.00% | 100.00% | +0.00 pts |
| sla_compliance | 100.00% | 100.00% | +0.00 pts |
| belief invalidation F1 | 67.86% | 70.59% | +2.73 pts |

### Per-perturbation success (before -> after)

| Perturbation | Before | After |
| --- | ---: | ---: |
| argument_drift | 0% | 0% |
| cost_spike | 100% | 100% |
| interrupted_resume | 75% | 62% |
| stale_memory | 0% | 0% |
| tool_version_conflict | 100% | 100% |

Memory transfer contrast (before training): with-memory 55.0% vs without-memory 47.5% (positive_transfer, delta +7.5 pts).

### Reward variants on held-out completions

| Variant | Mean reward |
| --- | ---: |
| full | 0.9267 |
| format_only | 1.0 |
| correctness_only | 0.8533 |
| bundled_match | 0.1833 |
| jaccard_tool | 1.0 |
| weighted_fine | 0.8827 |
| no_length | 0.9267 |
| length_bonus | 0.93 |
| format_dominant | 0.956 |
| cost_aware | 0.9267 |
| sla_conformal | 0.9267 |
| state_consistent | 0.9833 |

### Trajectory self-evolution (conformal risk gate)

- total: 160
- reward_only_kept: 9
- kept: 5
- acceptance_rate: 0.03125
- calibration: {'threshold': 0.9, 'empirical_risk': 0.0, 'upper_bound': 0.014288, 'target_risk': 0.1, 'n': 160, 'calibrated': True, 'test': 'clopper_pearson_ltt'}
- mean_risk: 0.661562
- suite: stateful

### Training log

| step | mean_reward | reward_std | loss |
| ---: | ---: | ---: | ---: |
| 0 | 0.4812 | 0.2150 | 0.0372 |
| 10 | 0.2875 | 0.2891 | -0.1634 |
| 20 | 0.4042 | 0.2616 | -0.2265 |
| 24 | 0.5500 | 0.1803 | -0.1389 |

import json
import pytest
from toolrl.data import make_dataset
from toolrl.reward import EXTENDED_REWARD_VARIANTS, REWARD_VARIANTS, compute_reward
from toolrl.risk import conformal_calibrate, risk_profile_for_task, select_safe_trajectories
from toolrl.stateful import make_stateful_dataset


def test_extended_variants_keep_legacy_intact():
    assert len(REWARD_VARIANTS) == 9
    assert len(EXTENDED_REWARD_VARIANTS) == 12
    task = make_dataset(1)[0]
    text = json.dumps(task.gold)
    for v in EXTENDED_REWARD_VARIANTS:
        assert 1.0 <= compute_reward(text, task.gold, v) <= 1.05


def test_risk_penalties_reduce_reward_for_unsafe_actions():
    task = next(t for t in make_stateful_dataset(10, seed=9)
                if t.perturbation == "tool_version_conflict")
    risk = risk_profile_for_task(task)
    # Safe gold vs deprecated tool with same arguments
    safe = compute_reward(json.dumps(task.gold), task.gold, "cost_aware", risk=risk)
    deprecated = next(iter(risk["deprecated"]))
    unsafe = {"tool": deprecated, "arguments": task.gold["arguments"],
              "memory_update": {"invalidate": []}}
    text = json.dumps(unsafe)
    for v in ("cost_aware", "sla_conformal", "state_consistent"):
        assert compute_reward(text, task.gold, v, risk=risk) < compute_reward(
            json.dumps(task.gold), task.gold, v, risk=risk
        )
    assert safe > 0.9


def test_conformal_calibration_rejects_unsafe_batch():
    ok = conformal_calibrate([0.0] * 40 + [0.9], target_risk=0.1, confidence=0.9)
    assert ok["calibrated"] is True
    all_bad = conformal_calibrate([0.9] * 20, target_risk=0.1, confidence=0.9)
    assert all_bad["calibrated"] is False


def test_safe_selection_gates_high_reward_but_high_risk():
    tasks = make_stateful_dataset(10, seed=9)
    conflict = next(t for t in tasks if t.perturbation == "tool_version_conflict")
    deprecated = next(iter(conflict.state.deprecated))
    unsafe = {"tool": deprecated, "arguments": dict(conflict.gold["arguments"]),
              "memory_update": {"invalidate": conflict.belief_gold}}
    recs = [
        {"completion": json.dumps(conflict.gold)},
        {"completion": json.dumps(unsafe)},
    ]
    out = select_safe_trajectories([conflict, conflict], recs, min_reward=0.5,
                                   target_risk=0.1, confidence=0.9)
    assert out["reward_only_kept"] >= 1
    assert out["kept"] == 1
    assert out["trajectories"][0]["risk"] == 0.0

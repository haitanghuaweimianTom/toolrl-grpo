import json
import pytest
from toolrl.stateful import (
    PERTURBATIONS, TRANSFER_SETTINGS, StatefulToolTask, evaluate_stateful,
    make_stateful_dataset, simulate_action, split_by_transfer, transfer_contrast,
)


def test_stateful_dataset_is_deterministic_and_balanced():
    a = make_stateful_dataset(25, seed=17)
    b = make_stateful_dataset(25, seed=17)
    assert [x.gold for x in a] == [x.gold for x in b]
    assert {x.perturbation for x in a} == set(PERTURBATIONS)
    assert all(x.gold["tool"] in x.tool_names for x in a)
    assert all(x.state.budget_usd > 0 for x in a)


def test_gold_simulates_success_for_every_perturbation():
    tasks = make_stateful_dataset(20, seed=3)
    for t in tasks:
        sim = simulate_action(t, t.gold)
        assert sim["success"], (t.perturbation, sim)
        assert sim["violations"] == []


def test_dual_readout_separates_behavior_and_belief():
    tasks = make_stateful_dataset(10, seed=5)
    # Predict gold action but drop memory_update -> behavior ok, belief fails
    no_belief = [json.dumps({"tool": t.gold["tool"], "arguments": t.gold["arguments"]})
                 for t in tasks]
    m = evaluate_stateful(tasks, no_belief)
    assert m["behavioral"]["state_success"] == 1.0
    assert m["belief"]["invalidation_recall"] < 1.0
    # Stale-memory / drift tasks should have low belief F1
    gold = [json.dumps(t.gold) for t in tasks]
    assert evaluate_stateful(tasks, gold)["belief"]["invalidation_f1"] == 1.0


def test_deprecated_tool_and_budget_violations_detected():
    tasks = make_stateful_dataset(10, seed=9)
    conflict = next(t for t in tasks if t.perturbation == "tool_version_conflict")
    old = conflict.memory[0].text.split("Use ")[1].split(" ")[0]
    sim = simulate_action(conflict, {"tool": old, "arguments": conflict.gold["arguments"]})
    assert "deprecated_tool" in sim["violations"]
    assert conflict.risk_profile["deprecated"] == [old]

    cost = next(t for t in tasks if t.perturbation == "cost_spike")
    expensive = {"tool": cost.gold["tool"], "arguments": cost.gold["arguments"]}
    cheap = {"tool": "run_python", "arguments": {"code": "print(1)"}}
    assert simulate_action(cost, cheap)["violations"] == ["sla_violated"]
    assert simulate_action(cost, expensive)["success"]


def test_transfer_split_and_contrast():
    tasks = make_stateful_dataset(20, seed=11)
    sp = split_by_transfer(tasks)
    assert sp["train"] and sp["eval"]
    assert not ({id(t) for t in sp["train"]} & {id(t) for t in sp["eval"]})
    gold = [json.dumps(t.gold) for t in tasks]
    bad = [json.dumps({"tool": "run_sql", "arguments": {"query": "x", "limit": 1},
                       "memory_update": {"invalidate": []}}) for _ in tasks]
    c = transfer_contrast(tasks, gold, bad)
    assert c["transfer_delta"] > 0
    assert c["interpretation"] == "positive_transfer"

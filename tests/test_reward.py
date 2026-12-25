import json
from toolrl.data import make_dataset
from toolrl.evaluate import evaluate
from toolrl.reward import REWARD_VARIANTS, compute_reward, fine_correctness, parse_action, structure_reward


def test_parse_action_tolerates_fence():
    action = parse_action('```json\n{"tool": "get_weather", "arguments": {"city": "Beijing"}}\n```')
    assert action["tool"] == "get_weather"


def test_gold_reward_is_one_for_full_variant():
    task = make_dataset(1)[0]
    text = json.dumps(task.gold)
    assert compute_reward(text, task.gold, "full") == 1.0
    assert compute_reward(text, task.gold, "bundled_match") == 1.0
    assert structure_reward(text, task.gold) == 1.0
    assert fine_correctness(task.gold, task.gold) == 1.0


def test_partial_credit_beats_bundled_match():
    gold = {"tool": "get_weather", "arguments": {"city": "Beijing", "unit": "celsius"}}
    partial = {"tool": "get_weather", "arguments": {"city": "Beijing", "unit": "wrong"}}
    text = json.dumps(partial)
    assert compute_reward(text, gold, "bundled_match") == 0.0
    assert 0.4 < compute_reward(text, gold, "full") < 1.0


def test_all_variants_bounded_and_distinct():
    gold = make_dataset(1)[0].gold
    text = json.dumps({"tool": "get_weather", "arguments": {"city": "wrong"}})
    scores = {v: compute_reward(text, gold, v) for v in REWARD_VARIANTS}
    assert len(scores) == 9
    assert all(0.0 <= s <= 1.05 for s in scores.values())
    assert scores["format_only"] == 1.0
    assert scores["correctness_only"] < 1.0


def test_evaluate_matches_gold():
    tasks = make_dataset(5)
    texts = [json.dumps(t.gold) for t in tasks]
    m = evaluate(tasks, texts)
    assert m["exact_match"] == 1.0 and m["tool_accuracy"] == 1.0 and m["parse_rate"] == 1.0

import json
from toolrl.labagent_bridge import (
    build_bridge_dataset, extract_error_class, extract_source_file,
    split_by_run_id, summarize, to_backfill_data,
)
from toolrl.evaluate import evaluate
from toolrl.cli import deserialize_legacy, deserialize_stateful, serialize_legacy, serialize_stateful
from toolrl.data import make_dataset
from toolrl.stateful import make_stateful_dataset


DEMO_ERR = (
    'Traceback (most recent call last):\n'
    '  File "/tmp/exp_demo_abc.py", line 12, in <module>\n'
    '    for x in pairs[:K\n'
    "SyntaxError: '[' was never closed\n"
)


def _write_experiment(root, run_id, idx, payload):
    d = root / run_id / "evidence"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"experiment_{idx}.json").write_text(json.dumps(payload), encoding="utf-8")
    m = root / run_id / "runtime"
    m.mkdir(parents=True, exist_ok=True)
    (m / "manifest.json").write_text(json.dumps({"problem": "bike rebalancing"}), encoding="utf-8")


def test_error_extraction():
    assert extract_error_class(DEMO_ERR) == "SyntaxError"
    assert extract_source_file(DEMO_ERR) == "exp_demo_abc.py"


def test_bridge_pairs_failures_with_successors_and_splits_by_run(tmp_path):
    _write_experiment(tmp_path, "run-a", 0, {
        "run_id": "run-a", "returncode": 1, "stderr": DEMO_ERR, "stdout": "",
    })
    _write_experiment(tmp_path, "run-a", 1, {
        "run_id": "run-a", "returncode": 0, "stderr": "",
        "stdout": "baseline\ntotal_cost: 100.0\nproposed\ntotal_cost: 80.0\n",
    })
    _write_experiment(tmp_path, "run-b", 0, {
        "run_id": "run-b", "returncode": 1,
        "stderr": "Traceback (most recent call last): NameError: name 'foo' is not defined",
        "stdout": "",
    })
    tasks = build_bridge_dataset(tmp_path)
    s = summarize(tasks)
    assert s["source_runs"] == 2
    assert s["diagnostic_tasks"] == 2
    assert s["error_classes"] == {"NameError": 1, "SyntaxError": 1}
    diag = [t for t in tasks if t.gold["tool"] == "diagnose_traceback"]
    assert {t.provenance["source_run_id"]: t.provenance["recovered"] for t in diag} == {
        "run-a": True, "run-b": False}
    assert diag[0].gold["arguments"]["repair_action"] == "repair_syntax"
    # Evaluate gold completions with the shared evaluator
    assert evaluate(tasks, [json.dumps(t.gold) for t in tasks])["exact_match"] == 1.0
    sp = split_by_run_id(tasks)
    assert {t.provenance["source_run_id"] for t in sp["train"]}.isdisjoint(
        {t.provenance["source_run_id"] for t in sp["eval"]}
    )
    backfill = to_backfill_data(sp["train"])
    assert backfill["kept"] == len(sp["train"])
    assert all(t["reward"] == 1.0 and t["source"] == "labagent_real_trace"
               for t in backfill["trajectories"])


def test_serialization_roundtrip():
    t = make_dataset(2)[0]
    assert serialize_legacy(deserialize_legacy(serialize_legacy(t))) == serialize_legacy(t)
    s = make_stateful_dataset(2)[0]
    assert serialize_stateful(deserialize_stateful(serialize_stateful(s))) == serialize_stateful(s)

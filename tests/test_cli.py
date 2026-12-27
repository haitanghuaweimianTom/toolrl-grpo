import json
from toolrl.cli import main
from toolrl.config import ToolRLConfig


def test_config_roundtrip_and_yaml(tmp_path):
    cfg = ToolRLConfig(seed=42, reward_variant="cost_aware", target_risk=0.05)
    p = tmp_path / "cfg.yaml"
    cfg.save(p)
    assert ToolRLConfig.load(p).to_dict() == cfg.to_dict()


def test_offline_cli_chain(tmp_path, capsys):
    ds = tmp_path / "datasets"
    res = tmp_path / "results"
    assert main(["make-data", "--out", str(ds)]) == 0
    assert (ds / "stateful_eval.jsonl").exists()

    lab = tmp_path / "labagent_outputs" / "r1" / "evidence"
    lab.mkdir(parents=True)
    (lab / "experiment_0.json").write_text(json.dumps({
        "run_id": "r1", "returncode": 1, "stderr": "SyntaxError: invalid syntax", "stdout": "",
    }), encoding="utf-8")
    assert main(["ingest-labagent", "--labagent-outputs", str(tmp_path / "labagent_outputs"),
                 "--out", str(ds)]) == 0
    assert (ds / "labagent_backfill.json").exists()

    assert main(["eval", "--suite", "all", "--gold-oracle", "--data-dir", str(ds),
                 "--n", "10", "--out", str(res / "eval.json")]) == 0
    ev = json.loads((res / "eval.json").read_text(encoding="utf-8"))
    assert ev["results"]["stateful"]["behavioral"]["state_success"] == 1.0

    assert main(["ablate", "--suite", "stateful", "--gold-oracle", "--data-dir", str(ds),
                 "--n", "10", "--out", str(res / "ablation.json")]) == 0
    ab = json.loads((res / "ablation.json").read_text(encoding="utf-8"))
    assert len(ab["ablation"]) == 12

    assert main(["report", "--run-dir", str(res)]) == 0
    assert (res / "report.md").exists()

"""Merge the stateful-suite artifacts into one report (JSON + Markdown).

Inputs (all optional, missing files are skipped):
  results/stateful_eval_before.json
  results/stateful_eval_after.json
  results/stateful_train_log.json
  results/stateful_ablation.json
  results/stateful_self_evolution.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

FILES = {
    "before": RES / "stateful_eval_before.json",
    "after": RES / "stateful_eval_after.json",
    "train_log": RES / "stateful_train_log.json",
    "ablation": RES / "stateful_ablation.json",
    "self_evolution": RES / "stateful_self_evolution.json",
}


def load(name: str) -> dict | None:
    p = FILES[name]
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> int:
    data = {k: load(k) for k in FILES}
    report = {
        "hardware": "NVIDIA GeForce RTX 4060 Laptop GPU (8GB)",
        "model": (data.get("before") or {}).get("model"),
        "suite": "stateful",
        "before": (data.get("before") or {}).get("results", {}).get("stateful"),
        "after": (data.get("after") or {}).get("results", {}).get("stateful"),
        "train_log": (data.get("train_log") or {}).get("history"),
        "train_config": (data.get("train_log") or {}).get("config"),
        "ablation": (data.get("ablation") or {}).get("ablation"),
        "self_evolution": {k: v for k, v in (data.get("self_evolution") or {}).items()
                           if k != "trajectories"},
    }
    out_json = RES / "stateful_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# ToolRL stateful-suite run report", ""]
    b, a = report["before"], report["after"]
    if b and a:
        bb, ba = b["behavioral"], a["behavioral"]
        bbel, abel = b["belief"], a["belief"]
        lines += [
            f"Model: `{report['model']}` · GRPO, LoRA r=16, no SFT init, no KL",
            "",
            "| Metric | Before | After | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
        for key in ("exact_action_match", "state_success", "tool_accuracy", "budget_compliance",
                    "sla_compliance"):
            d = (ba[key] - bb[key]) * 100
            lines.append(f"| {key} | {bb[key]*100:.2f}% | {ba[key]*100:.2f}% | {d:+.2f} pts |")
        lines += [
            f"| belief invalidation F1 | {bbel['invalidation_f1']*100:.2f}% | "
            f"{abel['invalidation_f1']*100:.2f}% | "
            f"{(abel['invalidation_f1']-bbel['invalidation_f1'])*100:+.2f} pts |",
            "",
            "### Per-perturbation success (before -> after)",
            "",
            "| Perturbation | Before | After |",
            "| --- | ---: | ---: |",
        ]
        for k in sorted(set(b["by_perturbation"]) | set(a["by_perturbation"])):
            vb = b["by_perturbation"].get(k)
            va = a["by_perturbation"].get(k)
            lines.append(f"| {k} | "
                         f"{f'{vb*100:.0f}%' if vb is not None else '-'} | "
                         f"{f'{va*100:.0f}%' if va is not None else '-'} |")
        if b.get("transfer_contrast"):
            tc = b["transfer_contrast"]
            lines += ["", f"Memory transfer contrast (before training): "
                          f"with-memory {tc['with_memory_state_success']*100:.1f}% vs "
                          f"without-memory {tc['without_memory_state_success']*100:.1f}% "
                          f"({tc['interpretation']}, delta {tc['transfer_delta']*100:+.1f} pts)."]
    if report["ablation"]:
        lines += ["", "### Reward variants on held-out completions", "",
                  "| Variant | Mean reward |", "| --- | ---: |"]
        for k, v in report["ablation"].items():
            lines.append(f"| {k} | {v} |")
    if report["self_evolution"]:
        se = report["self_evolution"]
        lines += ["", "### Trajectory self-evolution (conformal risk gate)", ""]
        for k, v in se.items():
            lines.append(f"- {k}: {v}")
    if report["train_log"]:
        lines += ["", "### Training log", "", "| step | mean_reward | reward_std | loss |",
                  "| ---: | ---: | ---: | ---: |"]
        for rec in report["train_log"]:
            lines.append(f"| {rec['step']} | {rec['mean_reward']:.4f} | "
                         f"{rec['reward_std']:.4f} | {rec['loss']:.4f} |")
    lines.append("")
    (RES / "stateful_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("REPORT_SAVED", out_json)
    print("MD_SAVED", RES / "stateful_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

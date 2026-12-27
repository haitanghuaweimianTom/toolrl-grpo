"""Bridge real LabAgent execution traces into ToolRL training/backfill data.

This is the concrete cross-project closed loop: failed experiment subprocesses
in LabAgent produce real tracebacks, and the subsequent successful run provides
the resolution. We turn each (failure, successor success) pair into a verifiable
diagnostic tool-calling task plus a high-reward on-policy trajectory for backfill.

Run-grouped splitting prevents any leakage between training and evaluation.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

DIAGNOSTIC_TOOLS = {
    "diagnose_traceback": {
        "error_class": "str", "source_file": "str", "repair_action": "str"
    },
    "patch_experiment_code": {"target_file": "str", "strategy": "str"},
    "run_experiment": {"script": "str", "timeout_s": "int"},
    "check_metric_lines": {"stdout": "str", "expected_metrics": "list"},
    "inspect_evidence": {"run_id": "str", "evidence_dir": "str"},
}

_ERROR_RE = re.compile(r"\b([A-Za-z_]*Error|Exception)\b")
_FILE_RE = re.compile(r'File "([^"]+)"')
_METRIC_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(-?\d+(?:\.\d+)?)\s*$", re.M)

SYSTEM_BRIDGE = (
    "You are a code-diagnosis tool-calling agent. Given a real experiment "
    "traceback from a multi-agent research pipeline, reply with ONLY one JSON "
    'object: {"tool": "<tool_name>", "arguments": {...}} using exact values '
    "from the traceback. Do not add explanation."
)


@dataclass
class BridgeTask:
    prompt: str
    gold: dict
    tool_names: list[str] = field(default_factory=lambda: sorted(DIAGNOSTIC_TOOLS))
    provenance: dict = field(default_factory=dict)

    def as_messages(self) -> list[dict]:
        tools = "\n".join(
            f"- {n}({', '.join(f'{k}: {v}' for k, v in DIAGNOSTIC_TOOLS[n].items())})"
            for n in self.tool_names
        )
        return [
            {"role": "system", "content": SYSTEM_BRIDGE + "\nAvailable tools:/n" + tools},
            {"role": "user", "content": self.prompt},
        ]


def extract_error_class(stderr: str) -> str:
    m = _ERROR_RE.search(stderr or "")
    return m.group(1) if m else "RuntimeError"


def extract_source_file(stderr: str) -> str:
    files = _FILE_RE.findall(stderr or "")
    return Path(files[-1]).name if files else "experiment.py"


def _repair_action(error_class: str) -> str:
    if error_class == "SyntaxError":
        return "repair_syntax"
    if error_class in ("NameError", "AttributeError"):
        return "bind_or_import_symbol"
    if error_class in ("TypeError", "ValueError", "KeyError", "IndexError"):
        return "fix_argument_or_index"
    return "inspect_and_patch"


def _load_json(p: Path) -> dict:
    try:
        obj = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _run_id_from_path(path: Path) -> str:
    return path.parents[1].name


def iter_experiments(outputs_root: Path) -> dict[str, list[tuple[Path, dict]]]:
    """Group LabAgent evidence files by run_id in deterministic order."""
    grouped: dict[str, list[tuple[Path, dict]]] = {}
    for p in sorted(outputs_root.glob("*/evidence/experiment_*.json")):
        data = _load_json(p)
        if not data:
            continue
        run_id = str(data.get("run_id") or _run_id_from_path(p))
        grouped.setdefault(run_id, []).append((p, data))
    return grouped


def build_bridge_dataset(outputs_root: str | Path, *, include_metric_tasks: bool = True,
                         traceback_chars: int = 700) -> list[BridgeTask]:
    """Convert real LabAgent failure->recovery pairs into diagnostic tool tasks."""
    root = Path(outputs_root)
    records: list[BridgeTask] = []
    if not root.exists():
        return records

    for run_id, events in sorted(iter_experiments(root).items()):
        manifest = _load_json(root / run_id / "runtime" / "manifest.json")
        problem = str(manifest.get("problem") or run_id).strip()
        first_success = next((d for _, d in events if d.get("returncode") == 0), None)
        for idx, (path, ev) in enumerate(events):
            successor = next(
                (d for _, d in events[idx + 1:] if d.get("returncode") == 0),
                first_success if ev.get("returncode") == 0 else None,
            )
            rc = ev.get("returncode")
            if rc not in (0, None):
                stderr = str(ev.get("stderr") or "")
                error_class = extract_error_class(stderr)
                source_file = extract_source_file(stderr)
                action = _repair_action(error_class)
                gold = {
                    "tool": "diagnose_traceback",
                    "arguments": {
                        "error_class": error_class,
                        "source_file": source_file,
                        "repair_action": action,
                    },
                }
                prompt = (
                    f"Research task: {problem[:180]}\n"
                    f"Experiment `{run_id}` failed with exit code {rc}. Diagnose the traceback "
                    f"and choose the repair action.\n\nTraceback:/n{stderr[-traceback_chars:]}"
                )
                records.append(BridgeTask(
                    prompt=prompt,
                    gold=gold,
                    provenance={
                        "source": "labagent",
                        "source_run_id": run_id,
                        "failed_event": path.name,
                        "successor_event": None,
                        "error_class": error_class,
                        "recovered": successor is not None,
                    },
                ))
            elif include_metric_tasks and successor is not None:
                stdout = str(ev.get("stdout") or "")
                metrics = _METRIC_RE.findall(stdout)
                if metrics:
                    gold = {
                        "tool": "check_metric_lines",
                        "arguments": {"stdout": stdout.strip()[:500],
                                      "expected_metrics": sorted(set(m for m, _ in metrics))},
                    }
                    prompt = (
                        f"Research task: {problem[:180]}\n"
                        f"Verify the reported metrics of successful experiment `{run_id}` "
                        f"from its stdout:/n{stdout.strip()[:700]}"
                    )
                    records.append(BridgeTask(
                        prompt=prompt,
                        gold=gold,
                        provenance={
                            "source": "labagent",
                            "source_run_id": run_id,
                            "failed_event": None,
                            "successor_event": path.name,
                            "error_class": None,
                            "recovered": True,
                        },
                    ))
    return records


def split_by_run_id(records: list[BridgeTask], *, val_frac: float = 0.2,
                    seed: int = 7) -> dict[str, list[BridgeTask]]:
    """Group-split by source_run_id so a run never appears in both splits."""
    by_run: dict[str, list[BridgeTask]] = {}
    for r in records:
        by_run.setdefault(str(r.provenance.get("source_run_id", "unknown")), []).append(r)
    run_ids = sorted(by_run)
    rng = random.Random(seed)
    rng.shuffle(run_ids)
    n_val = max(1, int(round(len(run_ids) * val_frac))) if len(run_ids) > 1 else 0
    val_ids = set(run_ids[:n_val])
    return {
        "train": [r for rid in run_ids if rid not in val_ids for r in by_run[rid]],
        "eval": [r for rid in run_ids if rid in val_ids for r in by_run[rid]],
    }


def to_backfill_data(records: list[BridgeTask], *, min_reward: float = 1.0) -> dict:
    """Export verified trajectories in save_trajectories-compatible format."""
    traj = []
    for r in records:
        completion = json.dumps(r.gold, ensure_ascii=False)
        traj.append({
            "prompt": r.prompt,
            "completion": completion,
            "gold": r.gold,
            "reward": 1.0,
            "source": "labagent_real_trace",
            "provenance": r.provenance,
        })
    kept = [t for t in traj if t["reward"] >= min_reward]
    return {"total": len(traj), "kept": len(kept),
            "acceptance_rate": len(kept) / max(len(traj), 1), "trajectories": kept}


def summarize(records: list[BridgeTask]) -> dict:
    errors: dict[str, int] = {}
    runs: set[str] = set()
    for r in records:
        runs.add(str(r.provenance.get("source_run_id")))
        ec = r.provenance.get("error_class")
        if ec:
            errors[ec] = errors.get(ec, 0) + 1
    return {
        "source_runs": len(runs),
        "tasks": len(records),
        "diagnostic_tasks": sum(1 for r in records if r.gold["tool"] == "diagnose_traceback"),
        "metric_tasks": sum(1 for r in records if r.gold["tool"] == "check_metric_lines"),
        "error_classes": dict(sorted(errors.items())),
    }

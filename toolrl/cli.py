"""Unified CLI for ToolRL: data, bridge, eval, ablation, train, self-evolution, report.

Usage:
  python -m toolrl doctor
  python -m toolrl make-data --out datasets
  python -m toolrl ingest-labagent --labagent-outputs ~/projects/MathModel-MutiAgentSystem/outputs
  python -m toolrl eval --suite stateful --gold-oracle
  python -m toolrl ablate --suite stateful --gold-oracle
  python -m toolrl train --suite stateful --reward-variant cost_aware --steps 20
  python -m toolrl self-evolve --suite stateful --n 40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ToolRLConfig
from .data import ToolTask, make_dataset
from .reward import EXTENDED_REWARD_VARIANTS, compute_reward
from .risk import risk_profile_for_task, safe_collect, select_safe_trajectories
from .stateful import (
    EnvironmentState,
    MemoryNote,
    StatefulToolTask,
    evaluate_stateful,
    format_stateful_prompt,
    make_stateful_dataset,
    transfer_contrast,
)


def _dump_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------- serialization ----------

def serialize_legacy(task: ToolTask) -> dict:
    return {"kind": "legacy", "prompt": task.prompt, "gold": task.gold,
            "tool_names": task.tool_names, "difficulty": task.difficulty}


def deserialize_legacy(d: dict) -> ToolTask:
    return ToolTask(prompt=d["prompt"], gold=d["gold"], tool_names=d["tool_names"],
                    difficulty=d.get("difficulty", "easy"))


def serialize_stateful(task: StatefulToolTask) -> dict:
    st = task.state
    return {
        "kind": "stateful",
        "prompt": task.prompt, "gold": task.gold, "tool_names": task.tool_names,
        "perturbation": task.perturbation, "transfer_setting": task.transfer_setting,
        "difficulty": task.difficulty,
        "state": {
            "env_id": st.env_id, "values": st.values, "deprecated": sorted(st.deprecated),
            "cost_usd": st.cost_usd, "latency_ms": st.latency_ms,
            "budget_usd": st.budget_usd, "sla_ms": st.sla_ms,
        },
        "memory": [{"note_id": n.note_id, "text": n.text, "stale": n.stale, "source": n.source}
                   for n in task.memory],
    }


def deserialize_stateful(d: dict) -> StatefulToolTask:
    st = d["state"]
    state = EnvironmentState(
        env_id=st["env_id"], values=st.get("values", {}),
        deprecated=set(st.get("deprecated", [])),
        cost_usd=st["cost_usd"], latency_ms=st.get("latency_ms", {}),
        budget_usd=float(st.get("budget_usd", 2.0)), sla_ms=int(st.get("sla_ms", 1000)),
    )
    memory = [MemoryNote(**m) for m in d.get("memory", [])]
    return StatefulToolTask(
        prompt=d["prompt"], gold=d["gold"], tool_names=d["tool_names"],
        state=state, memory=memory,
        perturbation=d.get("perturbation", "stale_memory"),
        transfer_setting=d.get("transfer_setting", "same_task_cross_env"),
        difficulty=d.get("difficulty", "medium"),
    )


def load_tasks(suite: str, split: str, data_dir: Path, cfg: ToolRLConfig) -> list:
    path = data_dir / f"{suite}_{split}.jsonl"
    rows = _read_jsonl(path)
    if rows:
        fn = deserialize_stateful if suite == "stateful" else deserialize_legacy
        return [fn(r) for r in rows]
    if suite == "stateful":
        return make_stateful_dataset(
            cfg.stateful_train_n if split == "train" else cfg.stateful_eval_n,
            seed=cfg.seed if split == "train" else cfg.seed + 900,
        )
    return make_dataset(
        cfg.train_n if split == "train" else cfg.eval_n,
        seed=cfg.seed if split == "train" else 999,
    )


# ---------- model helpers ----------

def load_model(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    if (Path(model_path) / "adapter_config.json").exists():
        # Trained LoRA adapter directory: load base weights + adapter
        from peft import AutoPeftModelForCausalLM
        model = AutoPeftModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype,
                                                         trust_remote_code=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype,
                                                     trust_remote_code=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return model, tokenizer, str(device), str(dtype)


def greedy_completions(tasks: list, model, tokenizer, *, stateful: bool = False,
                       with_memory: bool = True, max_new_tokens: int = 96) -> list[str]:
    import torch
    from .data import format_prompt
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for task in tasks:
            prompt = (format_stateful_prompt(task, tokenizer, with_memory=with_memory)
                      if stateful else format_prompt(task, tokenizer))
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.pad_token_id)
            out.append(tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return out


def _oracle_completions(tasks: list) -> list[str]:
    return [json.dumps(t.gold, ensure_ascii=False) for t in tasks]


# ---------- commands ----------

def cmd_doctor(cfg: ToolRLConfig, args) -> int:
    import importlib.util
    import torch
    deps = {m: bool(importlib.util.find_spec(m)) for m in
            ("torch", "transformers", "peft", "numpy", "yaml", "pytest")}
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model_exists": Path(cfg.model_path).exists(),
        "deps": deps,
        "reward_variants": len(EXTENDED_REWARD_VARIANTS),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_make_data(cfg: ToolRLConfig, args) -> int:
    out = Path(args.out)
    splits = {
        "legacy_train": [serialize_legacy(t) for t in make_dataset(cfg.train_n, seed=cfg.seed)],
        "legacy_eval": [serialize_legacy(t) for t in make_dataset(cfg.eval_n, seed=999)],
        "stateful_train": [serialize_stateful(t) for t in make_stateful_dataset(cfg.stateful_train_n, seed=cfg.seed)],
        "stateful_eval": [serialize_stateful(t) for t in make_stateful_dataset(cfg.stateful_eval_n, seed=cfg.seed + 900)],
    }
    for name, rows in splits.items():
        _dump_jsonl(out / f"{name}.jsonl", rows)
    manifest = {"seed": cfg.seed, "counts": {k: len(v) for k, v in splits.items()},
                "reward_variants": EXTENDED_REWARD_VARIANTS}
    _dump_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def cmd_ingest_labagent(cfg: ToolRLConfig, args) -> int:
    from .labagent_bridge import (build_bridge_dataset, split_by_run_id,
                                  summarize, to_backfill_data)
    path = Path(args.labagent_outputs or cfg.labagent_outputs)
    tasks = build_bridge_dataset(path)
    if not tasks:
        print(json.dumps({"warning": "no LabAgent evidence found", "path": str(path)}))
        return 0
    sp = split_by_run_id(tasks)
    out = Path(args.out)
    for name, rows in sp.items():
        _dump_jsonl(out / f"labagent_{name}.jsonl", [
            {"kind": "bridge", "prompt": t.prompt, "gold": t.gold,
             "tool_names": t.tool_names, "provenance": t.provenance}
            for t in rows
        ])
    summary = summarize(tasks)
    summary["split"] = {"train": len(sp["train"]), "eval": len(sp["eval"])}
    _dump_json(out / "labagent_summary.json", summary)
    backfill = to_backfill_data(sp["train"])
    _dump_json(out / "labagent_backfill.json", backfill)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_eval(cfg: ToolRLConfig, args) -> int:
    from .evaluate import evaluate
    suites = ["legacy", "stateful"] if args.suite == "all" else [args.suite]
    report = {"suite": args.suite, "gold_oracle": args.gold_oracle, "results": {}}
    if not args.gold_oracle:
        model, tokenizer, device, dtype = load_model(args.model or cfg.model_path)
        report["model"] = args.model or cfg.model_path
        report["device"] = device
    for suite in suites:
        tasks = load_tasks(suite, "eval", Path(args.data_dir), cfg)[:args.n]
        if args.gold_oracle:
            comps = _oracle_completions(tasks)
        else:
            comps = greedy_completions(tasks, model, tokenizer, stateful=(suite == "stateful"))
        if suite == "stateful":
            metrics = evaluate_stateful(tasks, comps)
            if not args.gold_oracle:
                comps_nomem = greedy_completions(tasks, model, tokenizer,
                                                 stateful=True, with_memory=False)
                metrics["transfer_contrast"] = transfer_contrast(tasks, comps, comps_nomem)
        else:
            metrics = evaluate(tasks, comps)
        report["results"][suite] = metrics
    _dump_json(Path(args.out), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_ablate(cfg: ToolRLConfig, args) -> int:
    suite = args.suite
    tasks = load_tasks(suite, "eval", Path(args.data_dir), cfg)[:args.n]
    if args.gold_oracle:
        comps = _oracle_completions(tasks)
    else:
        model, tokenizer, _, _ = load_model(args.model or cfg.model_path)
        comps = greedy_completions(tasks, model, tokenizer, stateful=(suite == "stateful"))
    ablation = {}
    for variant in EXTENDED_REWARD_VARIANTS:
        ablation[variant] = round(
            sum(compute_reward(t, task.gold, variant, risk=risk_profile_for_task(task))
                for t, task in zip(comps, tasks)) / max(len(tasks), 1), 4
        )
    report = {"suite": suite, "n": len(tasks), "gold_oracle": args.gold_oracle,
              "ablation": ablation}
    _dump_json(Path(args.out), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_train(cfg: ToolRLConfig, args) -> int:
    from .grpo import GRPOConfig, train_grpo
    suite = args.suite
    tasks = load_tasks(suite, "train", Path(args.data_dir), cfg)
    model, tokenizer, device, dtype = load_model(args.model or cfg.model_path)
    tcfg = GRPOConfig(
        model_path=args.model or cfg.model_path,
        output_dir=args.output_dir,
        reward_variant=args.reward_variant or cfg.reward_variant,
        group_size=cfg.group_size, batch_prompts=cfg.batch_prompts,
        steps=args.steps or cfg.steps, lr=cfg.lr, max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature, seed=cfg.seed, lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
    )
    log = train_grpo(tasks, tcfg, tokenizer=tokenizer, model=model)
    _dump_json(Path(args.out), {"suite": suite, "task_count": len(tasks),
                                "config": tcfg.__dict__, "history": log["history"],
                                "elapsed_s": log["elapsed_s"]})
    return 0


def cmd_self_evolve(cfg: ToolRLConfig, args) -> int:
    from .self_evolve import collect_trajectories, save_trajectories
    suite = args.suite
    tasks = load_tasks(suite, "eval", Path(args.data_dir), cfg)[:args.n]
    model, tokenizer, _, _ = load_model(args.model or cfg.model_path)
    if suite == "stateful":
        result = safe_collect(tasks, model, tokenizer, min_reward=cfg.min_reward,
                              target_risk=cfg.target_risk, group_size=cfg.group_size)
    else:
        result = collect_trajectories(tasks, model, tokenizer,
                                      min_reward=cfg.min_reward, group_size=cfg.group_size,
                                      reward_variant=cfg.reward_variant)
    summary = {k: v for k, v in result.items() if k != "trajectories"}
    summary["suite"] = suite
    _dump_json(Path(args.out), summary)
    save_trajectories(result, args.backfill)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_report(args) -> int:
    run_dir = Path(args.run_dir)
    lines = [f"# ToolRL Run Report — `{run_dir.name}`", ""]
    for p in sorted(run_dir.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        lines += [f"## {p.name}", "", "```json",
                  json.dumps(obj, ensure_ascii=False, indent=2)[:4000], "```", ""]
    md = "\n".join(lines)
    out = run_dir / "report.md"
    out.write_text(md, encoding="utf-8")
    print(out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="toolrl", description="ToolRL experiment CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    def _add_config(p):
        p.add_argument("--config", default=None, help="JSON or YAML config file")

    p = sub.add_parser("doctor")
    _add_config(p)

    p = sub.add_parser("make-data")
    _add_config(p)
    p.add_argument("--out", default="datasets")

    p = sub.add_parser("ingest-labagent")
    _add_config(p)
    p.add_argument("--labagent-outputs", default="")
    p.add_argument("--out", default="datasets")

    p = sub.add_parser("eval")
    _add_config(p)
    p.add_argument("--suite", default="all", choices=["legacy", "stateful", "all"])
    p.add_argument("--model", default=None)
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--gold-oracle", action="store_true")
    p.add_argument("--out", default="results/eval.json")

    p = sub.add_parser("ablate")
    _add_config(p)
    p.add_argument("--suite", default="stateful", choices=["legacy", "stateful"])
    p.add_argument("--model", default=None)
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--n", type=int, default=80)
    p.add_argument("--gold-oracle", action="store_true")
    p.add_argument("--out", default="results/ablation.json")

    p = sub.add_parser("train")
    _add_config(p)
    p.add_argument("--suite", default="stateful", choices=["legacy", "stateful"])
    p.add_argument("--model", default=None)
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--output-dir", default="checkpoints/grpo")
    p.add_argument("--reward-variant", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--out", default="results/train_log.json")

    p = sub.add_parser("self-evolve")
    _add_config(p)
    p.add_argument("--suite", default="stateful", choices=["legacy", "stateful"])
    p.add_argument("--model", default=None)
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--out", default="results/self_evolution.json")
    p.add_argument("--backfill", default="results/backfilled_trajectories.json")

    p = sub.add_parser("report")
    _add_config(p)
    p.add_argument("--run-dir", default="results")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    cfg_path = getattr(args, "config", None)
    cfg = ToolRLConfig.load(cfg_path) if cfg_path else ToolRLConfig()
    dispatch = {
        "doctor": cmd_doctor, "make-data": cmd_make_data,
        "ingest-labagent": cmd_ingest_labagent, "eval": cmd_eval,
        "ablate": cmd_ablate, "train": cmd_train,
        "self-evolve": cmd_self_evolve,
    }
    if args.command == "report":
        return cmd_report(args)
    return dispatch[args.command](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())

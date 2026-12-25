"""Reproducible small-scale ToolRL experiment (1x RTX 4060 8GB).

Runs:
  1. baseline evaluation before GRPO
  2. GRPO training with composite reward (no SFT init, no KL)
  3. post-training evaluation
  4. reward-variant ablation on a fixed set of model completions
  5. trajectory collection / filtering (self-evolution step)

Usage:
  python scripts/run_smoke.py --model models/Qwen2.5-1.5B-Instruct --steps 60
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from toolrl.data import make_dataset
from toolrl.evaluate import evaluate
from toolrl.grpo import GRPOConfig, train_grpo
from toolrl.reward import REWARD_VARIANTS, compute_reward
from toolrl.self_evolve import collect_trajectories, save_trajectories


def greedy_completions(tasks, model, tokenizer, max_new_tokens=96):
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for task in tasks:
            from toolrl.data import format_prompt
            enc = tokenizer(format_prompt(task, tokenizer), return_tensors="pt").to(device)
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.pad_token_id)
            out.append(tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--train-n", type=int, default=1200)
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--out", default="results/smoke_report.json")
    args = ap.parse_args()

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"device={device} dtype={dtype} gpu={torch.cuda.get_device_name(0) if device=='cuda' else 'cpu'}", flush=True)

    tasks = make_dataset(args.train_n)
    eval_tasks = make_dataset(args.eval_n, seed=999)
    base_texts = greedy_completions(eval_tasks, model, tokenizer)
    base_metrics = evaluate(eval_tasks, base_texts)

    cfg = GRPOConfig(model_path=args.model, steps=args.steps, batch_prompts=2, group_size=4)
    train_log = train_grpo(tasks[:args.train_n], cfg, tokenizer=tokenizer, model=model)

    post_texts = greedy_completions(eval_tasks, model, tokenizer)
    post_metrics = evaluate(eval_tasks, post_texts)

    ablation = {}
    for variant in REWARD_VARIANTS:
        ablation[variant] = round(sum(compute_reward(t, task.gold, variant)
                                      for t, task in zip(post_texts, eval_tasks)) / len(eval_tasks), 4)

    traj = collect_trajectories(eval_tasks[:40], model, tokenizer, min_reward=0.9)
    save_trajectories(traj, "results/backfilled_trajectories.json")

    report = {
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "model": args.model,
        "config": {k: v for k, v in cfg.__dict__.items() if k != "model_path"},
        "baseline": base_metrics,
        "after_grpo": post_metrics,
        "reward_ablation_on_post_completions": ablation,
        "self_evolution": {k: v for k, v in traj.items() if k != "trajectories"},
        "training_log": train_log["history"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"baseline": base_metrics, "after_grpo": post_metrics,
                      "self_evolution": report["self_evolution"], "elapsed_s": report["elapsed_s"]}, indent=2))
    print("REPORT_SAVED", args.out)


if __name__ == "__main__":
    main()

"""Trajectory self-evolution loop: collect -> filter -> backfill.

Keeps only high-reward on-policy trajectories as candidates for the next
training iteration (rejection-sampling data backfill).
"""
from __future__ import annotations

import json
from pathlib import Path
import torch
from .data import ToolTask, format_prompt
from .reward import compute_reward


def collect_trajectories(tasks: list[ToolTask], model, tokenizer, *, reward_variant="full",
                         min_reward: float = 0.9, group_size: int = 4, max_new_tokens: int = 96) -> dict:
    device = next(model.parameters()).device
    model.eval()
    kept, total = [], 0
    with torch.no_grad():
        for task in tasks:
            prompt = format_prompt(task, tokenizer)
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            gen = model.generate(
                **enc, do_sample=True, temperature=0.8, top_p=0.95,
                num_return_sequences=group_size, max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            for seq in gen:
                text = tokenizer.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                r = compute_reward(text, task.gold, reward_variant)
                total += 1
                if r >= min_reward:
                    kept.append({"prompt": task.prompt, "completion": text,
                                 "gold": task.gold, "reward": r})
    return {"total": total, "kept": len(kept), "acceptance_rate": len(kept) / max(total, 1),
            "trajectories": kept}


def save_trajectories(result: dict, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

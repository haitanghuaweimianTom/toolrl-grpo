"""Minimal GRPO (Group Relative Policy Optimization) trainer for tool calling.

No SFT initialization, no KL penalty, LoRA adapters only. Group-relative
advantages are computed from the composite reward of G rollouts per prompt;
the clipped surrogate objective is applied to completion tokens only.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import ToolTask, format_prompt
from .reward import compute_reward
from .risk import risk_profile_for_task
from .stateful import StatefulToolTask, format_stateful_prompt


class GRPOConfig:
    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        output_dir: str = "checkpoints/grpo",
        reward_variant: str = "full",
        group_size: int = 4,
        batch_prompts: int = 2,
        steps: int = 80,
        lr: float = 1e-5,
        max_new_tokens: int = 96,
        temperature: float = 0.9,
        clip_eps: float = 0.2,
        seed: int = 7,
        lora_r: int = 16,
        lora_alpha: int = 32,
    ):
        self.__dict__.update(locals())
        del self.self


def _completion_logprobs(model, input_ids, attention_mask, prompt_len, chunk: int = 2):
    """Mean log-prob per completion token, computed in fp32 chunks to save VRAM."""
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    start = prompt_len - 1
    logits = out.logits[:, start:-1, :]
    targets = input_ids[:, start + 1 :]
    comp_mask = attention_mask[:, start + 1 :].float()
    per_seq = []
    for i in range(0, logits.shape[0], chunk):
        lp = F.log_softmax(logits[i : i + chunk].float(), dim=-1)
        gathered = lp.gather(-1, targets[i : i + chunk].unsqueeze(-1)).squeeze(-1)
        m = comp_mask[i : i + chunk]
        per_seq.append((gathered * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0))
    return torch.cat(per_seq, dim=0)


def train_grpo(tasks: list[ToolTask], cfg: GRPOConfig, tokenizer=None, model=None) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_path, torch_dtype=dtype, trust_remote_code=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    ).to(device)
    if device == "cuda":
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)

    history = []
    t0 = time.time()
    for step in range(cfg.steps):
        idx = rng.choice(len(tasks), size=cfg.batch_prompts, replace=False)
        batch_tasks = [tasks[int(i)] for i in idx]
        prompts = [
            format_stateful_prompt(t, tokenizer) if isinstance(t, StatefulToolTask)
            else format_prompt(t, tokenizer)
            for t in batch_tasks
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(device)
        prompt_len = enc["input_ids"].shape[1]

        # Rollout G completions per prompt
        model.eval()
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=cfg.temperature,
                top_p=0.95,
                num_return_sequences=cfg.group_size,
                max_new_tokens=cfg.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        model.train()
        gen = gen.reshape(cfg.batch_prompts, cfg.group_size, -1)
        texts = tokenizer.batch_decode(gen[:, :, prompt_len:].reshape(-1, gen.shape[-1] - prompt_len), skip_special_tokens=True)

        rewards = np.array(
            [
                compute_reward(
                    t, batch_tasks[i // cfg.group_size].gold, cfg.reward_variant,
                    risk=risk_profile_for_task(batch_tasks[i // cfg.group_size]),
                )
                for i, t in enumerate(texts)
            ],
            dtype=np.float32,
        ).reshape(cfg.batch_prompts, cfg.group_size)
        advantages = (rewards - rewards.mean(axis=1, keepdims=True)) / (rewards.std(axis=1, keepdims=True) + 1e-6)
        adv = torch.tensor(advantages.reshape(-1), dtype=torch.float32, device=device)

        flat_ids = gen.reshape(-1, gen.shape[-1])
        attn = (flat_ids != tokenizer.pad_token_id).long()
        # On-policy single update: old_logp == current_logp (ratio = 1);
        # clipped surrogate reduces to policy gradient with group advantage.
        logp = _completion_logprobs(model, flat_ids, attn, prompt_len)
        loss = -(adv * logp).mean()
        if not torch.isfinite(loss):
            continue
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 10 == 0 or step == cfg.steps - 1:
            rec = {"step": step, "mean_reward": float(rewards.mean()),
                   "reward_std": float(rewards.std()), "loss": float(loss.item()),
                   "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[GRPO] step={step:3d} reward={rec['mean_reward']:.4f} "
                  f"std={rec['reward_std']:.4f} loss={rec['loss']:.4f} t={rec['elapsed_s']}s", flush=True)

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return {"history": history, "config": cfg.__dict__, "elapsed_s": round(time.time() - t0, 1)}

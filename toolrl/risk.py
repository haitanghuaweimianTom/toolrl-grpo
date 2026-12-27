"""Conformal risk calibration and safe trajectory selection.

This module borrows the Learn-then-Test (LTT) idea from our SLA-calibrated
routing work: instead of accepting trajectories purely by reward threshold, we
calibrate an acceptance threshold with a finite-sample upper bound on the
failure rate. High reward with unsafe cost/latency or stale-tool usage is
rejected before backfill.
"""
from __future__ import annotations

import math

from .data import ToolTask, format_prompt
from .reward import compute_reward
from .stateful import StatefulToolTask, format_stateful_prompt, simulate_action, belief_scores
from .reward import parse_action


def conformal_calibrate(risks: list[float], *, target_risk: float = 0.10,
                        confidence: float = 0.90) -> dict:
    """Learn-then-Test style threshold via exact Clopper-Pearson risk upper bound.

    `risks` are per-sample loss values in [0, 1] on a calibration set; larger
    means more dangerous. Returns the smallest threshold tau such that the
    one-sided (1 - confidence) upper bound on P(risk > tau) is <= target_risk.
    A smaller tau is stricter; when no threshold passes, the calibration is
    marked uncalibrated and the caller must reject the batch.
    """
    if not risks:
        return {"threshold": 1.0, "empirical_risk": 0.0, "upper_bound": 0.0,
                "target_risk": target_risk, "n": 0, "calibrated": False}
    n = len(risks)
    delta = max(1e-6, 1.0 - confidence)

    def _cp_upper(k: int) -> float:
        """Largest p with P(X <= k | Binomial(n, p)) >= delta."""
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            cdf = sum(math.comb(n, j) * (mid ** j) * ((1.0 - mid) ** (n - j))
                      for j in range(k + 1))
            if cdf >= delta:
                lo = mid
            else:
                hi = mid
        return lo

    candidates = sorted(set([0.0] + [min(1.0, max(0.0, float(r))) for r in risks]))
    for tau in candidates:
        k = sum(1 for r in risks if r > tau)
        emp = k / n
        bound = _cp_upper(k)
        if bound <= target_risk + 1e-12:
            return {"threshold": round(tau, 6), "empirical_risk": round(emp, 6),
                    "upper_bound": round(bound, 6), "target_risk": target_risk,
                    "n": n, "calibrated": True, "test": "clopper_pearson_ltt"}
    return {"threshold": 0.0, "empirical_risk": 1.0, "upper_bound": 1.0,
            "target_risk": target_risk, "n": n, "calibrated": False,
            "test": "clopper_pearson_ltt"}


def trajectory_risk(task, completion: str) -> tuple[float, dict]:
    """Return (risk in [0, 1], diagnostics) for one on-policy trajectory."""
    action = parse_action(completion)
    if isinstance(task, StatefulToolTask):
        sim = simulate_action(task, action)
        violations = sim["violations"]
        tp, fp, fn = belief_scores(task, action)
        risk = 0.0
        if not sim["success"]:
            risk += 0.55
        risk += 0.25 * bool({"budget_exceeded", "sla_violated"} & set(violations))
        risk += 0.20 * ("deprecated_tool" in violations)
        risk += 0.10 * (fp / max(1, tp + fp + fn))
        return min(1.0, risk), {"violations": violations, "sim": sim, "belief": (tp, fp, fn)}
    # Stateless task: risk derived from reward shortfall + malformed action
    r = compute_reward(completion, task.gold, "full")
    return min(1.0, max(0.0, 1.0 - r)), {"violations": [] if action else ["unparseable"]}


def risk_profile_for_task(task) -> dict:
    """Build the `risk` keyword expected by reward.compute_reward."""
    if not isinstance(task, StatefulToolTask):
        return {}
    return {
        "cost_usd": task.state.cost_usd,
        "latency_ms": task.state.latency_ms,
        "budget_usd": task.state.budget_usd,
        "sla_ms": task.state.sla_ms,
        "deprecated": sorted(task.state.deprecated),
        "belief_gold": task.belief_gold,
    }


def select_safe_trajectories(tasks: list, records: list[dict], *, min_reward: float = 0.9,
                             target_risk: float = 0.10, confidence: float = 0.90,
                             max_risk: float = 0.55) -> dict:
    """Reward filter + conformal risk gate for trajectory backfill.

    Each record may carry an explicit `task_index`; otherwise records are
    matched to tasks round-robin, which matches grouped on-policy collection.
    """
    scored = []
    for i, rec in enumerate(records):
        task = tasks[rec.get("task_index", i % len(tasks))]
        text = rec.get("completion", "")
        reward = compute_reward(text, task.gold, "full", risk=risk_profile_for_task(task))
        risk, diag = trajectory_risk(task, text)
        item = dict(rec)
        item.update({"reward": round(reward, 6), "risk": round(risk, 6), "diagnostics": diag})
        scored.append(item)
    risks = [s["risk"] for s in scored]
    cal = conformal_calibrate(risks, target_risk=target_risk, confidence=confidence)
    gate = cal["threshold"] if cal["calibrated"] else 0.0
    kept = [s for s in scored if s["reward"] >= min_reward
            and s["risk"] <= min(gate, max_risk)]
    # Ensure at most group_size trajectories per task survive backfill
    per_task: dict[int, int] = {}
    deduped = []
    for s in kept:
        ti = s.get("task_index", scored.index(s) % len(tasks))
        if per_task.get(ti, 0) < 2:
            per_task[ti] = per_task.get(ti, 0) + 1
            deduped.append(s)
    kept = deduped
    return {
        "total": len(scored),
        "reward_only_kept": sum(1 for s in scored if s["reward"] >= min_reward),
        "kept": len(kept),
        "acceptance_rate": len(kept) / max(len(scored), 1),
        "calibration": cal,
        "mean_risk": round(sum(risks) / len(risks), 6) if risks else 0.0,
        "trajectories": kept,
    }


def safe_collect(tasks: list, model, tokenizer, *, min_reward: float = 0.9,
                 target_risk: float = 0.10, group_size: int = 4, max_new_tokens: int = 96) -> dict:
    """On-policy collection with conformal risk-gated filtering."""
    import torch
    device = next(model.parameters()).device
    model.eval()
    records: list[dict] = []
    with torch.no_grad():
        for task in tasks:
            prompt = (format_stateful_prompt(task, tokenizer) if isinstance(task, StatefulToolTask)
                      else format_prompt(task, tokenizer))
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            gen = model.generate(
                **enc, do_sample=True, temperature=0.8, top_p=0.95,
                num_return_sequences=group_size, max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            for seq in gen:
                text = tokenizer.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                records.append({"prompt": task.prompt, "completion": text, "gold": task.gold})
    return select_safe_trajectories(tasks, records, min_reward=min_reward, target_risk=target_risk)

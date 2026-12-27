"""Composite and ablated reward functions for tool-calling GRPO.

Structure reward: JSON parseability + required top-level keys + argument type check.
Correctness reward: three-level matching
  1. tool-name Jaccard (set of names mentioned / predicted vs gold)
  2. argument-name recall/precision
  3. argument-value exact match (normalized string / numeric / list)
"""
from __future__ import annotations

import json
import re
from typing import Any

EXTENDED_REWARD_VARIANTS = []  # populated after REWARD_VARIANTS

REWARD_VARIANTS = [
    "full",                 # format + fine-grained correctness (default)
    "format_only",          # structure reward only
    "correctness_only",     # fine-grained correctness only
    "bundled_match",        # all-or-nothing exact action match
    "jaccard_tool",         # tool-name Jaccard only
    "weighted_fine",        # correctness weight > format weight
    "no_length",            # full without implicit brevity tie-break
    "length_bonus",         # full + explicit length reward (ablation: harmful)
    "format_dominant",      # format weight > correctness weight
]


EXTENDED_REWARD_VARIANTS = REWARD_VARIANTS + [
    "cost_aware",          # full - budget overrun & deprecated-tool penalty
    "sla_conformal",       # full - calibrated cost/latency risk penalty
    "state_consistent",    # full + explicit stale-memory invalidation F1
]


def _risk_terms(action: dict | None, gold: dict, risk: dict | None) -> tuple[float, float, float, float]:
    """Return (cost_excess, sla_excess, deprecated, belief_f1)."""
    risk = risk or {}
    tool = str(action.get("tool", "")) if action else ""
    c = float((risk.get("cost_usd") or {}).get(tool, 0.0))
    l = float((risk.get("latency_ms") or {}).get(tool, 0.0))
    budget = float(risk.get("budget_usd", 1e9))
    sla = float(risk.get("sla_ms", 1e9))
    cost_excess = max(0.0, (c - budget) / max(budget, 1e-6))
    sla_excess = max(0.0, (l - sla) / max(sla, 1e-6))
    deprecated = float(tool in set(risk.get("deprecated") or []))

    upd = (action or {}).get("memory_update") or {}
    pred = set(str(x) for x in (upd.get("invalidate", []) if isinstance(upd, dict) else []))
    gold_upd = (gold.get("memory_update") or {}) if isinstance(gold, dict) else {}
    gb = set(str(x) for x in (risk.get("belief_gold") or gold_upd.get("invalidate") or []))
    tp, fp, fn = len(pred & gb), len(pred - gb), len(gb - pred)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    bf1 = 2 * prec * rec / (prec + rec) if prec + rec else (1.0 if not gb and not pred else 0.0)
    return min(1.0, cost_excess), min(1.0, sla_excess), deprecated, bf1


def parse_action(text: str) -> dict | None:
    """Extract the first JSON object from a completion, tolerating code fences."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start < 0:
        return None
    end = text.rfind("}")
    if end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _norm(v: Any) -> str:
    if isinstance(v, list):
        return ",".join(sorted(_norm(x) for x in v))
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip().lower()


def structure_reward(text: str, action: dict | None) -> float:
    if "{" not in text or "}" not in text:
        return 0.0
    score = 0.4
    if action is not None:
        score += 0.3
        if isinstance(action.get("tool"), str) and isinstance(action.get("arguments"), dict):
            score += 0.3
    return score


def fine_correctness(action: dict | None, gold: dict) -> float:
    if action is None:
        return 0.0
    pred_tool = str(action.get("tool", ""))
    gold_tool = gold["tool"]
    tool_jaccard = len({pred_tool} & {gold_tool}) / len({pred_tool} | {gold_tool}) if (pred_tool or gold_tool) else 0.0
    pred_args = action.get("arguments", {})
    gold_args = gold["arguments"]
    if not isinstance(pred_args, dict):
        pred_args = {}
    gold_names, pred_names = set(gold_args), set(pred_args)
    name_recall = len(gold_names & pred_names) / len(gold_names) if gold_names else 1.0
    name_precision = len(gold_names & pred_names) / len(pred_names) if pred_names else 0.0
    name_score = 0.5 * name_recall + 0.5 * name_precision
    matched_values = sum(
        1 for k in gold_names & pred_names if _norm(pred_args[k]) == _norm(gold_args[k])
    )
    value_score = matched_values / len(gold_args) if gold_args else 1.0
    return 0.4 * tool_jaccard + 0.2 * name_score + 0.4 * value_score


def compute_reward(text: str, gold: dict, variant: str = "full", *, risk: dict | None = None) -> float:
    """Return reward in [0, 1] (length_bonus may slightly exceed 1 by design).

    The three extended variants require a `risk` profile (cost, latency,
    deprecated tools, belief gold); without one they gracefully fall back to
    `full` so legacy callers remain compatible.
    """
    action = parse_action(text)
    fmt = structure_reward(text, action)
    corr = fine_correctness(action, gold)
    exact = float(action == gold)
    if variant in ("cost_aware", "sla_conformal", "state_consistent"):
        base = 0.5 * fmt + 0.5 * corr
        if risk is None:
            return base
        cost_excess, sla_excess, deprecated, bf1 = _risk_terms(action, gold, risk)
        if variant == "cost_aware":
            return max(0.0, base - 0.4 * cost_excess - 0.4 * deprecated)
        if variant == "sla_conformal":
            return max(0.0, base - 0.3 * sla_excess - 0.3 * cost_excess - 0.4 * deprecated)
        return min(1.05, max(0.0, base + 0.15 * bf1 - 0.35 * deprecated))
    if variant == "format_only":
        return fmt
    if variant == "correctness_only":
        return corr
    if variant == "bundled_match":
        return exact
    if variant == "jaccard_tool":
        return len({str(action.get("tool", "")) if action else ""} & {gold["tool"]}) / len(
            {str(action.get("tool", "")) if action else "", gold["tool"]}
        )
    if variant == "weighted_fine":
        return 0.2 * fmt + 0.8 * corr
    if variant == "format_dominant":
        return 0.7 * fmt + 0.3 * corr
    if variant == "length_bonus":
        return 0.5 * fmt + 0.5 * corr + 0.05 * max(0.0, 1.0 - len(text) / 160.0)
    if variant == "no_length":
        return 0.5 * fmt + 0.5 * corr
    if variant == "full":
        return 0.5 * fmt + 0.5 * corr
    raise ValueError(f"Unknown reward variant: {variant}")

"""BFCL-V3-style offline evaluation of generated tool calls."""
from __future__ import annotations

import numpy as np
from .data import ToolTask
from .reward import _norm, parse_action


def evaluate(tasks: list[ToolTask], completions: list[str]) -> dict:
    assert len(tasks) == len(completions)
    n = len(tasks)
    tool_hit = arg_name_hit = arg_value_hit = exact = parsed = 0
    for task, text in zip(tasks, completions):
        action = parse_action(text)
        gold = task.gold
        if action is not None:
            parsed += 1
        pred_tool = str(action.get("tool", "")) if action else ""
        tool_hit += int(pred_tool == gold["tool"])
        pred_args = action.get("arguments", {}) if action else {}
        if not isinstance(pred_args, dict):
            pred_args = {}
        gold_args = gold["arguments"]
        shared = set(gold_args) & set(pred_args)
        arg_name_hit += len(shared) / len(gold_args)
        arg_value_hit += sum(1 for k in shared if _norm(pred_args[k]) == _norm(gold_args[k])) / len(gold_args)
        exact += int(action == gold)
    return {
        "n": n,
        "parse_rate": parsed / n,
        "tool_accuracy": tool_hit / n,
        "arg_name_accuracy": arg_name_hit / n,
        "arg_value_accuracy": arg_value_hit / n,
        "exact_match": exact / n,
    }

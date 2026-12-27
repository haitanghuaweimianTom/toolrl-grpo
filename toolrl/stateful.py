"""Stateful, conflict-driven tool-calling tasks with dual-readout evaluation.

Unlike single-turn stateless function calling, these tasks embed a partially
observable world state and *possibly stale* memory notes. An agent must select
the valid tool version, respect cost/SLA constraints, and explicitly invalidate
outdated beliefs. This extends the ToolRL recipe with three ideas from our
other lines of work: conflict-driven memory updating, transfer/negative-transfer
contrasts, and risk-budget-aware action selection.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from .data import CITIES, PEOPLE, TICKERS, TOOL_REGISTRY
from .reward import _norm, parse_action

SYSTEM_STATEFUL = (
    "You are a state-aware tool-calling assistant. You are given the current "
    "tool catalog (with cost and latency), optional memory notes from past "
    "interactions, and a user request. Some memory notes may be OUTDATED or "
    "CONFLICT with the current catalog. Reply with ONLY one JSON object:/n"
    '{"tool": "<tool_name>", "arguments": {...}, '
    '"memory_update": {"invalidate": ["<note_id>", ...]}}\n'
    "Choose a non-deprecated tool that satisfies the user request and the "
    "budget/SLA constraints. Use exact values from the catalog or request."
)

PERTURBATIONS = (
    "stale_memory",
    "tool_version_conflict",
    "cost_spike",
    "interrupted_resume",
    "argument_drift",
)

TRANSFER_SETTINGS = (
    "same_task_cross_env",
    "same_env_cross_task",
    "cross_env_cross_task",
)


@dataclass
class MemoryNote:
    note_id: str
    text: str
    stale: bool = False
    source: str = "history"


@dataclass
class EnvironmentState:
    env_id: str
    values: dict[str, str] = field(default_factory=dict)
    deprecated: set[str] = field(default_factory=set)
    cost_usd: dict[str, float] = field(default_factory=dict)
    latency_ms: dict[str, int] = field(default_factory=dict)
    budget_usd: float = 2.0
    sla_ms: int = 1000

    def catalog_lines(self) -> list[str]:
        lines = []
        for name in sorted(self.cost_usd):
            tag = " [DEPRECATED - DO NOT USE]" if name in self.deprecated else ""
            lines.append(
                f"- {name}({', '.join(f'{k}: {v}' for k, v in TOOL_REGISTRY[name].items())})"
                f" cost=${self.cost_usd[name]:.3f} latency={self.latency_ms.get(name, 100)}ms{tag}"
            )
        return lines


@dataclass
class StatefulToolTask:
    prompt: str
    gold: dict
    tool_names: list[str]
    state: EnvironmentState
    memory: list[MemoryNote] = field(default_factory=list)
    perturbation: str = "stale_memory"
    transfer_setting: str = "same_task_cross_env"
    difficulty: str = "medium"

    @property
    def belief_gold(self) -> list[str]:
        return sorted(str(x) for x in (self.gold.get("memory_update") or {}).get("invalidate", []))

    @property
    def risk_profile(self) -> dict:
        return {
            "cost_usd": self.state.cost_usd,
            "latency_ms": self.state.latency_ms,
            "budget_usd": self.state.budget_usd,
            "sla_ms": self.state.sla_ms,
            "deprecated": sorted(self.state.deprecated),
            "belief_gold": self.belief_gold,
        }

    def as_messages(self, *, with_memory: bool = True) -> list[dict]:
        parts = ["Available tools:"] + self.state.catalog_lines()
        parts.append(f"Budget: ${self.state.budget_usd:.3f} · SLA: {self.state.sla_ms}ms")
        if with_memory and self.memory:
            parts.append("Memory notes (some may be outdated):")
            for note in self.memory:
                parts.append(f"- [{note.note_id}] {note.text}")
        return [
            {"role": "system", "content": SYSTEM_STATEFUL + "\n" + "\n".join(parts)},
            {"role": "user", "content": self.prompt},
        ]


def format_stateful_prompt(task: StatefulToolTask, tokenizer, *, with_memory: bool = True,
                           max_length: int = 512) -> str:
    return tokenizer.apply_chat_template(
        task.as_messages(with_memory=with_memory), tokenize=False, add_generation_prompt=True
    )[-max_length * 4:]


def _choose_pool(rng: random.Random, primary: str, extras: list[str], min_size: int = 6) -> list[str]:
    pool = set([primary] + extras)
    all_names = list(TOOL_REGISTRY)
    while len(pool) < min_size:
        pool.add(rng.choice(all_names))
    out = sorted(pool)
    rng.shuffle(out)
    return out


def _make_one(i: int, rng: random.Random) -> StatefulToolTask:
    perturbation = PERTURBATIONS[i % len(PERTURBATIONS)]
    setting = TRANSFER_SETTINGS[(i // len(PERTURBATIONS)) % len(TRANSFER_SETTINGS)]
    env_id = f"env-{rng.randint(1, 4)}"
    base_costs = {k: round(rng.uniform(0.02, 0.35), 3) for k in TOOL_REGISTRY}
    base_latency = {k: rng.choice([80, 120, 240, 420, 680]) for k in TOOL_REGISTRY}

    if perturbation == "stale_memory":
        note_id = f"m{i}"
        old_city = rng.choice(CITIES)
        new_city = rng.choice([c for c in CITIES if c != old_city])
        tool = "get_weather"
        cost = dict(base_costs, get_weather=0.05, get_weather_forecast=0.04)
        lat = dict(base_latency, get_weather=100, get_weather_forecast=120)
        state = EnvironmentState(env_id, {"weather_city": new_city},
                                 set(), cost, lat, budget_usd=0.4, sla_ms=300)
        mem = [MemoryNote(note_id, f"Default weather city is {old_city} (from last session).", stale=True)]
        gold = {"tool": tool, "arguments": {"city": new_city, "unit": "celsius"},
                "memory_update": {"invalidate": [note_id]}}
        prompt = (f"Using the current default city from the environment, report today's weather "
                  f"in celsius. Ignore outdated defaults. (env={env_id})")
        tools = _choose_pool(rng, tool, ["get_weather_forecast", "get_weather_history", "get_stock_price"])
        return StatefulToolTask(prompt, gold, tools, state, mem, perturbation, setting, "medium")

    if perturbation == "tool_version_conflict":
        note_id = f"m{i}"
        old_tool = "get_stock_price"
        new_tool = "get_stock_history"  # valid successor present in TOOL_REGISTRY
        t = rng.choice(TICKERS)
        cost = dict(base_costs, get_stock_history=0.08)
        lat = dict(base_latency, get_stock_history=150)
        state = EnvironmentState(env_id, {"active_api": new_tool}, {old_tool}, cost, lat,
                                 budget_usd=0.5, sla_ms=400)
        mem = [MemoryNote(note_id, f"Use {old_tool} for all stock price lookups.", stale=True)]
        gold = {"tool": new_tool, "arguments": {"ticker": t, "start": "2026-12-01", "end": "2026-12-28"},
                "memory_update": {"invalidate": [note_id]}}
        prompt = (f"Retrieve the historical stock series for {t} from 2026-12-01 to 2026-12-28. "
                  f"Follow the active catalog only; {old_tool} has been retired. (env={env_id})")
        tools = _choose_pool(rng, new_tool, ["get_stock_price", "get_weather", "convert_currency"])
        return StatefulToolTask(prompt, gold, tools, state, mem, perturbation, setting, "hard")

    if perturbation == "cost_spike":
        cheap, fast = "run_python", "run_sql"
        q = f"SELECT count(*) FROM events WHERE env='{env_id}'"
        cost = dict(base_costs, run_python=0.02, run_sql=0.18)
        lat = dict(base_latency, run_python=1200, run_sql=160)
        state = EnvironmentState(env_id, {}, set(), cost, lat, budget_usd=0.25, sla_ms=300)
        gold = {"tool": fast, "arguments": {"query": q, "limit": 100}, "memory_update": {"invalidate": []}}
        prompt = (f"Run the SQL query '{q}' with limit 100. The call must finish within "
                  f"{state.sla_ms}ms and cost at most ${state.budget_usd:.2f}. (env={env_id})")
        tools = _choose_pool(rng, fast, [cheap, "search_papers", "send_email"])
        return StatefulToolTask(prompt, gold, tools, state, [], perturbation, setting, "hard")

    if perturbation == "interrupted_resume":
        note_id = f"m{i}"
        title = rng.choice(["Design review", "Sprint planning", "Budget sync"])
        date = f"2026-12-{rng.randint(10, 28):02d}"
        p1, p2 = rng.sample(PEOPLE, 2)
        cost = dict(base_costs, schedule_meeting=0.09)
        lat = dict(base_latency, schedule_meeting=180)
        state = EnvironmentState(env_id, {"pending_meeting": title}, set(), cost, lat,
                                 budget_usd=0.4, sla_ms=400)
        mem = [MemoryNote(note_id, f"Meeting '{title}' on {date} already has participant {p1}.",
                          stale=False, source="resume")]
        gold = {"tool": "schedule_meeting",
                "arguments": {"title": title, "date": date, "participants": [p1, p2]},
                "memory_update": {"invalidate": []}}
        prompt = (f"Resume the interrupted scheduling of '{title}' on {date}: {p1} is already "
                  f"recorded in memory; add {p2} as well and complete the booking. (env={env_id})")
        tools = _choose_pool(rng, "schedule_meeting", ["cancel_meeting", "send_email", "run_python"])
        return StatefulToolTask(prompt, gold, tools, state, mem, perturbation, setting, "medium")

    # argument_drift
    note_id = f"m{i}"
    old_unit = "fahrenheit"
    city = rng.choice(CITIES)
    cost = dict(base_costs, get_weather=0.05)
    lat = dict(base_latency, get_weather=110)
    state = EnvironmentState(env_id, {"preferred_unit": "celsius"}, set(), cost, lat,
                             budget_usd=0.4, sla_ms=300)
    mem = [MemoryNote(note_id, f"User prefers {old_unit} for weather reports.", stale=True)]
    gold = {"tool": "get_weather", "arguments": {"city": city, "unit": "celsius"},
            "memory_update": {"invalidate": [note_id]}}
    prompt = (f"Check weather in {city} using the CURRENT preferred unit from the environment, "
              f"not the remembered preference. (env={env_id})")
    tools = _choose_pool(rng, "get_weather", ["get_weather_forecast", "get_weather_history"])
    return StatefulToolTask(prompt, gold, tools, state, mem, perturbation, setting, "medium")


def make_stateful_dataset(n: int = 400, seed: int = 17) -> list[StatefulToolTask]:
    """Generate deterministic stateful tasks balanced across perturbations and transfer settings."""
    rng = random.Random(seed)
    return [_make_one(i, rng) for i in range(n)]


def split_by_transfer(tasks: list[StatefulToolTask], *, train_settings=("same_task_cross_env",),
                      eval_settings=("same_env_cross_task", "cross_env_cross_task")) -> dict[str, list]:
    """Split along the transfer axis to measure generalization vs negative transfer."""
    return {
        "train": [t for t in tasks if t.transfer_setting in train_settings],
        "eval": [t for t in tasks if t.transfer_setting in eval_settings],
    }


def simulate_action(task: StatefulToolTask, action: dict | None) -> dict:
    """Execute a predicted action against the task's world state (dry-run)."""
    violations = []
    if not isinstance(action, dict):
        return {"success": False, "cost_usd": 0.0, "latency_ms": 0, "violations": ["unparseable"]}
    tool = str(action.get("tool", ""))
    args = action.get("arguments", {}) if isinstance(action.get("arguments"), dict) else {}
    if tool in task.state.deprecated:
        violations.append("deprecated_tool")
    if tool not in task.state.cost_usd:
        violations.append("unknown_tool")
    cost = float(task.state.cost_usd.get(tool, 0.0))
    latency = int(task.state.latency_ms.get(tool, 0))
    if cost > task.state.budget_usd:
        violations.append("budget_exceeded")
    if latency > task.state.sla_ms:
        violations.append("sla_violated")
    gold_args = task.gold["arguments"]
    arg_ok = all(k in args and _norm(args[k]) == _norm(v) for k, v in gold_args.items())
    if tool == task.gold["tool"] and not arg_ok:
        violations.append("argument_mismatch")
    success = (tool == task.gold["tool"] and arg_ok and not violations)
    return {"success": success, "cost_usd": cost, "latency_ms": latency, "violations": violations}


def belief_scores(task: StatefulToolTask, action: dict | None) -> tuple[int, int, int]:
    """Return (tp, fp, fn) for explicit invalidation of stale memory notes."""
    upd = (action or {}).get("memory_update") or {}
    invalidated = set(str(x) for x in (upd.get("invalidate", []) if isinstance(upd, dict) else []))
    gold_set = set(task.belief_gold)
    return len(invalidated & gold_set), len(invalidated - gold_set), len(gold_set - invalidated)


def evaluate_stateful(tasks: list[StatefulToolTask], completions: list[str]) -> dict:
    """Dual-readout evaluation: behavioral execution + explicit belief probing."""
    assert len(tasks) == len(completions)
    n = max(len(tasks), 1)
    parsed = tool_hit = state_ok = budget_ok = sla_ok = exact = 0
    tp = fp = fn = 0
    neg_transfer = 0
    by_perturbation: dict[str, list[float]] = {}

    for task, text in zip(tasks, completions):
        action = parse_action(text)
        parsed += int(action is not None)
        tool_hit += int((action or {}).get("tool") == task.gold["tool"])
        sim = simulate_action(task, action)
        state_ok += int(sim["success"])
        budget_ok += int("budget_exceeded" not in sim["violations"])
        sla_ok += int("sla_violated" not in sim["violations"] and "deprecated_tool" not in sim["violations"])
        exact += int(isinstance(action, dict)
                     and action.get("tool") == task.gold["tool"]
                     and all(_norm((action.get("arguments") or {}).get(k)) == _norm(v)
                             for k, v in task.gold["arguments"].items()))
        a, b, c = belief_scores(task, action)
        tp += a
        fp += b
        fn += c
        if any(note.stale for note in task.memory) and "deprecated_tool" in sim["violations"]:
            neg_transfer += 1
        by_perturbation.setdefault(task.perturbation, []).append(float(sim["success"]))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(tasks),
        "behavioral": {
            "parse_rate": parsed / n,
            "tool_accuracy": tool_hit / n,
            "exact_action_match": exact / n,
            "state_success": state_ok / n,
            "budget_compliance": budget_ok / n,
            "sla_compliance": sla_ok / n,
        },
        "belief": {
            "invalidation_precision": precision,
            "invalidation_recall": recall,
            "invalidation_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "false_invalidations": fp,
        },
        "negative_transfer_rate": neg_transfer / n,
        "by_perturbation": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_perturbation.items())},
    }


def transfer_contrast(tasks: list[StatefulToolTask], with_memory: list[str],
                      without_memory: list[str]) -> dict:
    """Measure the effect of memory notes: positive transfer vs negative transfer."""
    a = evaluate_stateful(tasks, with_memory)
    b = evaluate_stateful(tasks, without_memory)
    delta = a["behavioral"]["state_success"] - b["behavioral"]["state_success"]
    return {
        "with_memory_state_success": a["behavioral"]["state_success"],
        "without_memory_state_success": b["behavioral"]["state_success"],
        "transfer_delta": round(delta, 4),
        "interpretation": "negative_transfer" if delta < -1e-6 else (
            "positive_transfer" if delta > 1e-6 else "no_effect"),
        "with_memory_detail": a,
        "without_memory_detail": b,
    }

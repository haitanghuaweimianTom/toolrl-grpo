"""Deterministic synthetic tool-calling tasks with a BFCL-V3-style action format.

Includes confusable tool names, randomized tool subsets and high-cardinality
argument values so that a base model has measurable headroom for GRPO.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

TOOL_REGISTRY = {
    "get_weather": {"city": "str", "unit": "str"},
    "get_weather_forecast": {"city": "str", "days": "int"},
    "get_weather_history": {"city": "str", "date": "str"},
    "get_stock_price": {"ticker": "str", "currency": "str"},
    "get_stock_history": {"ticker": "str", "start": "str", "end": "str"},
    "convert_currency": {"amount": "float", "src": "str", "dst": "str"},
    "convert_crypto": {"amount": "float", "coin": "str", "dst": "str"},
    "schedule_meeting": {"title": "str", "date": "str", "participants": "list"},
    "cancel_meeting": {"meeting_id": "str"},
    "search_papers": {"query": "str", "year": "int"},
    "search_books": {"query": "str", "author": "str"},
    "run_python": {"code": "str"},
    "run_sql": {"query": "str", "limit": "int"},
    "send_email": {"to": "str", "subject": "str", "body": "str"},
    "send_sms": {"number": "str", "message": "str"},
    "book_flight": {"origin": "str", "destination": "str", "date": "str"},
}

CITIES = ["Beijing", "Shanghai", "Shenzhen", "Guangzhou", "Hangzhou", "Tokyo", "London", "Berlin", "Seoul", "Singapore"]
TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "TSLA", "BABA", "AMZN", "META", "AMD", "NFLX"]
CURRENCIES = ["USD", "CNY", "EUR", "JPY", "GBP", "HKD", "SGD", "KRW"]
TOPICS = ["LLM routing", "embodied memory", "GRPO", "conformal risk control", "graphrag", "tool learning", "world models"]
PEOPLE = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi"]
COINS = ["BTC", "ETH", "SOL", "DOGE"]
SUBJECTS = ["Status", "Update", "Report", "Review", "Invoice", "Schedule"]


@dataclass
class ToolTask:
    prompt: str
    gold: dict
    tool_names: list[str]
    difficulty: str = "easy"

    def as_messages(self) -> list[dict]:
        tools = "\n".join(
            f"- {name}({', '.join(f'{k}: {v}' for k, v in TOOL_REGISTRY[name].items())})"
            for name in self.tool_names
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT + "\nAvailable tools:/n" + tools},
            {"role": "user", "content": self.prompt},
        ]


SYSTEM_PROMPT = (
    "You are a tool-calling assistant. Given a user request and the list of available tools, "
    "reply with ONLY one JSON object of the form "
    '{"tool": "<tool_name>", "arguments": {...}} using exact values from the request. '
    "Do not use markdown or add explanation."
)


def make_dataset(n: int = 4000, seed: int = 7) -> list[ToolTask]:
    """Generate reproducible tool-calling tasks (confusable tools, high-cardinality args)."""
    import random

    rng = random.Random(seed)
    all_names = list(TOOL_REGISTRY)
    tasks: list[ToolTask] = []
    for i in range(n):
        case = i % 8
        if case == 0:
            city, unit = rng.choice(CITIES), rng.choice(["celsius", "fahrenheit"])
            gold = {"tool": "get_weather", "arguments": {"city": city, "unit": unit}}
            prompt = f"What is the current weather in {city} in {unit}? (now, not forecast)"
        elif case == 1:
            t, cur = rng.choice(TICKERS), rng.choice(CURRENCIES)
            gold = {"tool": "get_stock_price", "arguments": {"ticker": t, "currency": cur}}
            prompt = f"Check the latest {cur} price of {t} stock (current price only)."
        elif case == 2:
            amt, s, d = rng.choice([13, 27, 84, 165, 390, 725, 1480]), rng.choice(CURRENCIES), rng.choice(CURRENCIES)
            while d == s:
                d = rng.choice(CURRENCIES)
            gold = {"tool": "convert_currency", "arguments": {"amount": amt, "src": s, "dst": d}}
            prompt = f"Convert {amt} {s} into {d}."
        elif case == 3:
            title, date = rng.choice(["Design review", "Sprint planning", "Paper reading", "Budget sync"]), f"2026-12-{rng.randint(10, 28):02d}"
            parts = rng.sample(PEOPLE, rng.randint(2, 4))
            gold = {"tool": "schedule_meeting", "arguments": {"title": title, "date": date, "participants": parts}}
            prompt = f"Schedule a meeting titled '{title}' on {date} with {', '.join(parts)}."
        elif case == 4:
            q, y = rng.choice(TOPICS), rng.randint(2021, 2026)
            gold = {"tool": "search_papers", "arguments": {"query": q, "year": y}}
            prompt = f"Find {y} research papers about {q}."
        elif case == 5:
            code = f"print(sum(range({rng.randint(3, 29)})))"
            gold = {"tool": "run_python", "arguments": {"code": code}}
            prompt = f"Execute this Python snippet: {code}"
        elif case == 6:
            to, subj = rng.choice(["team@example.com", "bob@example.com", "ops@example.org"]), rng.choice(SUBJECTS)
            body = rng.choice(["Please review.", "Send confirmation.", "Attach the report."])
            gold = {"tool": "send_email", "arguments": {"to": to, "subject": subj, "body": body}}
            prompt = f"Send an email to {to} with subject '{subj}' and body '{body}'."
        else:
            o, d = rng.choice(CITIES), rng.choice(CITIES)
            while d == o:
                d = rng.choice(CITIES)
            date = f"2027-01-{rng.randint(1, 28):02d}"
            gold = {"tool": "book_flight", "arguments": {"origin": o, "destination": d, "date": date}}
            prompt = f"Book a flight from {o} to {d} on {date}."

        # Available tools = gold tool + 5..8 distractors (including confusable siblings)
        siblings = [k for k in all_names if k.split("_")[0] == gold["tool"].split("_")[0] and k != gold["tool"]]
        pool = set(siblings) | {gold["tool"]}
        while len(pool) < rng.randint(7, 10):
            pool.add(rng.choice(all_names))
        tool_names = sorted(pool)
        rng.shuffle(tool_names)
        tasks.append(ToolTask(prompt=prompt, gold=gold, tool_names=tool_names))
    return tasks


def format_prompt(task: ToolTask, tokenizer, max_length: int = 384) -> str:
    return tokenizer.apply_chat_template(task.as_messages(), tokenize=False, add_generation_prompt=True)[-max_length * 4:]

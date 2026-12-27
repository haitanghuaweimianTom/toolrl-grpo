"""Configuration for reproducible, single-GPU ToolRL experiments."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class ToolRLConfig:
    seed: int = 7
    model_path: str = "models/Qwen2.5-1.5B-Instruct"
    out_dir: str = "results"
    train_n: int = 1200
    eval_n: int = 120
    stateful_train_n: int = 400
    stateful_eval_n: int = 120
    steps: int = 60
    group_size: int = 4
    batch_prompts: int = 2
    lr: float = 1e-5
    max_new_tokens: int = 96
    temperature: float = 0.9
    lora_r: int = 16
    lora_alpha: int = 32
    reward_variant: str = "full"
    min_reward: float = 0.9
    target_risk: float = 0.10
    confidence: float = 0.90
    max_risk: float = 0.55
    labagent_outputs: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "ToolRLConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})

    @classmethod
    def load(cls, path: str | Path) -> "ToolRLConfig":
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            return cls.from_dict(json.loads(text))
        import yaml
        return cls.from_dict(yaml.safe_load(text) or {})

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml
            p.write_text(yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=True),
                         encoding="utf-8")
        else:
            p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

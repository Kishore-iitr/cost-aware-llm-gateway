"""Tier and baseline definitions from configs/models.yaml."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import load_yaml


@dataclass(frozen=True)
class Tier:
    id: str
    provider: str  # "ollama" | "anthropic"
    model: str
    effort: str | None = None  # Claude only
    max_tokens: int | None = None  # Claude only
    think: bool | None = None  # Ollama only
    options: dict = field(default_factory=dict)  # Ollama only
    ollama_digest: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def load_systems(path: str = "models.yaml") -> dict[str, Tier]:
    cfg = load_yaml(path)
    out = {}
    for group in ("tiers", "baselines"):
        for sid, spec in (cfg.get(group) or {}).items():
            out[sid] = Tier(id=sid, **spec)
    for t in out.values():
        if t.provider == "anthropic" and (t.effort is None or t.max_tokens is None):
            raise ValueError(f"{t.id}: Claude tiers need effort and max_tokens")
        if t.provider not in ("ollama", "anthropic"):
            raise ValueError(f"{t.id}: unknown provider {t.provider}")
    return out


def tier_ids() -> list[str]:
    return list(load_yaml("models.yaml")["tiers"])

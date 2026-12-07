"""Tier definitions from configs/models.yaml (all local Ollama models)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import load_yaml


@dataclass(frozen=True)
class Tier:
    id: str
    provider: str  # "ollama"
    model: str
    think: bool = False
    options: dict = field(default_factory=dict)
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
        if t.provider != "ollama":
            raise ValueError(f"{t.id}: only local Ollama tiers are supported (nothing paid)")
        if t.think and t.options.get("num_predict", 0) >= t.options.get("num_ctx", 0):
            raise ValueError(f"{t.id}: num_ctx must hold the prompt plus num_predict")
    return out


def tier_ids() -> list[str]:
    return list(load_yaml("models.yaml")["tiers"])

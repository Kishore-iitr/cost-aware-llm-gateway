"""Cost-aware LLM gateway: routing across models and reasoning effort."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def load_yaml(name: str | Path) -> dict:
    path = Path(name)
    if not path.is_absolute():
        path = CONFIGS / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

"""Compute cost of a request: GPU-seconds on the serving GPU (the laptop's RTX 3050 4 GB).

    GPU-seconds = input_tokens x prefill s/token + output_tokens x decode s/token

Output tokens include thinking (Ollama's eval_count counts both). Each tier's two rates are
measured on the laptop, one request at a time, by scripts/calibrate_speed.py and kept in
configs/speed.yaml. Token counts come from the labeling runs, so a reply labeled on a Kaggle
T4 is priced at the laptop's speed: the cost is what serving it on the laptop would take.
"""

from __future__ import annotations

from pathlib import Path

from . import CONFIGS, load_yaml

SPEED_FILE = CONFIGS / "speed.yaml"


class MissingSpeed(RuntimeError):
    """configs/speed.yaml is missing (run scripts/calibrate_speed.py on the laptop)."""


def load_rates(path: Path = SPEED_FILE) -> dict[str, dict]:
    """{tier: {"prefill_s_per_token": float, "decode_s_per_token": float, ...}}"""
    if not Path(path).exists():
        raise MissingSpeed(
            f"{path} not found: run `uv run scripts/calibrate_speed.py` on the laptop first"
        )
    return load_yaml(path)["tiers"]


def base_tier(system_id: str) -> str:
    """Extra samples ('qwen4b-s1') run at the speed of their tier ('qwen4b')."""
    head, sep, tail = system_id.rpartition("-s")
    return head if sep and tail.isdigit() else system_id


def gpu_seconds(rates: dict, input_tokens: int | None, output_tokens: int | None) -> float:
    return float(
        (input_tokens or 0) * rates["prefill_s_per_token"]
        + (output_tokens or 0) * rates["decode_s_per_token"]
    )


def row_gpu_seconds(row: dict, tier_rates: dict) -> float:
    """GPU-seconds of one labeled row (its usage) at its tier's laptop rates."""
    u = row.get("usage") or {}
    return gpu_seconds(tier_rates, u.get("input_tokens"), u.get("output_tokens"))

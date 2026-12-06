"""Cost from logged usage and configs/pricing.yaml. Thinking tokens are inside output_tokens."""

from __future__ import annotations

from functools import lru_cache

from . import load_yaml

USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


@lru_cache(maxsize=1)
def pricing() -> dict:
    return load_yaml("pricing.yaml")


def cost_usd(model: str, usage: dict, batch: bool = False) -> float:
    cfg = pricing()
    if model not in cfg["models"]:
        raise KeyError(f"no price for {model} in configs/pricing.yaml")
    p = cfg["models"][model]
    usd = (
        usage.get("input_tokens", 0) * p["input"]
        + usage.get("output_tokens", 0) * p["output"]
        + usage.get("cache_read_tokens", 0) * p["cache_read"]
        + usage.get("cache_write_tokens", 0) * p["cache_write"]
    ) / 1e6
    return usd * (cfg["batch_discount"] if batch else 1.0)


def add_usage(total: dict, usage: dict) -> dict:
    for k, v in usage.items():
        if isinstance(v, int | float):
            total[k] = total.get(k, 0) + v
    return total

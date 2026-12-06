"""Render the single user prompt for an item (same template for every tier)."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

from . import load_yaml
from .data import LETTERS


@lru_cache(maxsize=1)
def templates() -> dict:
    return load_yaml("prompt.yaml")


def template_info() -> dict:
    t = templates()
    blob = json.dumps(t, sort_keys=True).encode()
    return {"version": t["version"], "sha256": hashlib.sha256(blob).hexdigest()}


def render(item: dict) -> str:
    t = templates()
    if item["kind"] == "math":
        return t["math"].replace("{problem}", item["question"].strip())
    if item["kind"] == "mcq":
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(item["options"]))
        return t["mcq"].replace("{question}", item["question"].strip()).replace("{options}", opts)
    raise ValueError(item["kind"])


def messages(item: dict) -> list[dict]:
    return [{"role": "user", "content": render(item)}]

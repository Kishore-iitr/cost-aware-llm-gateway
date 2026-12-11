"""The tier labels: one labeling run per system on the 1,500-item pool (M2), as aligned arrays.

Systems are the four tiers plus the extra samples of the thinking-off tiers ("qwen4b-s1", ...).
For each system the latest run in results/runs on the frozen pool is used (smoke checks and
other splits are ignored), and its dataset hash must match configs/splits.lock.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import CONFIGS, RESULTS, ROOT
from .cost import base_tier, row_gpu_seconds

POOL_DATASET = "router-pool"


def find_label_runs(runs_dir: Path = RESULTS / "runs") -> dict[str, Path]:
    """{system_id: run JSON path} of the latest pool labeling run per system."""
    out: dict[str, Path] = {}
    for p in sorted(Path(runs_dir).glob("*.json")):  # run ids start with a timestamp
        rec = json.loads(p.read_text(encoding="utf-8"))
        ds = rec.get("dataset") or {}
        if ds.get("name") != POOL_DATASET or ds.get("split") != "pool":
            continue
        if str(rec.get("notes", "")).startswith("smoke"):
            continue
        out[rec["system_id"]] = p
    return out


@dataclass
class Labels:
    rows: dict[str, dict[str, dict]]  # system -> item id -> labeled row
    run_ids: dict[str, str] = field(default_factory=dict)

    @property
    def systems(self) -> list[str]:
        return list(self.rows)

    def has(self, system: str) -> bool:
        return system in self.rows

    def row(self, system: str, item_id: str) -> dict:
        return self.rows[system][item_id]

    def correct(self, systems: list[str], ids: list[str]) -> np.ndarray:
        """(n_items, n_systems) bool."""
        return np.array(
            [[bool(self.rows[s][i]["correct"]) for s in systems] for i in ids], dtype=bool
        )

    def gpu_seconds(self, systems: list[str], ids: list[str], rates: dict) -> np.ndarray:
        """(n_items, n_systems) GPU-seconds of each labeled reply at the laptop rates."""
        return np.array(
            [[row_gpu_seconds(self.rows[s][i], rates[base_tier(s)]) for s in systems] for i in ids]
        )

    def tokens(self, systems: list[str], ids: list[str], key: str = "output_tokens") -> np.ndarray:
        return np.array([[self.rows[s][i]["usage"][key] for s in systems] for i in ids])


def load_labels(
    systems: list[str], runs_dir: Path = RESULTS / "runs", required: bool = True
) -> Labels:
    """Load the per-item rows of each system's latest pool run. Systems without a run are
    skipped unless `required` (then it raises)."""
    lock = json.loads((CONFIGS / "splits.lock.json").read_text(encoding="utf-8"))
    runs = find_label_runs(runs_dir)
    rows, run_ids = {}, {}
    for s in systems:
        if s not in runs:
            if required:
                raise FileNotFoundError(
                    f"no labeling run for {s} in {runs_dir} (label it with "
                    f"scripts/label_tier.py, or pull it: scripts/hub_sync.py pull)"
                )
            continue
        rec = json.loads(runs[s].read_text(encoding="utf-8"))
        if rec["dataset"]["sha256"] != lock["sha256"]["pool"]:
            raise ValueError(f"{runs[s].name}: dataset hash differs from the frozen pool")
        path = ROOT / rec["per_item_file"]
        with open(path, encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
        rows[s] = {r["id"]: r for r in items}
        run_ids[s] = rec["run_id"]
    return Labels(rows, run_ids)

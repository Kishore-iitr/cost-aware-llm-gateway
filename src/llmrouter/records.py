"""Run records for the evaluations (same layout as the labeling runs: results/runs/<run_id>.json
+ <run_id>.items.jsonl, one per system)."""

from __future__ import annotations

from pathlib import Path

from . import RESULTS, ROOT
from .data import items_sha256
from .runlog import (
    git_sha,
    make_run_id,
    package_versions,
    python_version,
    utc_now,
    write_json,
    write_jsonl,
)

POOL = "router-pool"


def write_eval_run(
    system_id: str,
    description: str,
    items: list[dict],
    metrics: dict,
    rows: list[dict],
    config: dict,
    *,
    split: str = "test",
    dataset_name: str = POOL,
    notes: str = "",
    hardware: str = "offline: from the tier labels + laptop speed rates (configs/speed.yaml)",
    started_at: str | None = None,
    duration_s: float = 0.0,
    out_dir: Path = RESULTS / "runs",
    dataset_extra: dict | None = None,
) -> dict:
    run_id = make_run_id(system_id)
    per_item = Path(out_dir) / f"{run_id}.items.jsonl"
    record = {
        "run_id": run_id,
        "system_id": system_id,
        "description": description,
        "config": config,
        "git_sha": git_sha(ROOT),
        "dataset": {
            "name": dataset_name,
            "split": split,
            "n": len(items),
            "sha256": items_sha256(items),
            **(dataset_extra or {}),
        },
        "metrics": metrics,
        "per_item_file": str(per_item.resolve().relative_to(ROOT)).replace("\\", "/"),
        "usage": {},
        "cost_usd": 0.0,
        "hardware": hardware,
        "software": {
            "python": python_version(),
            **package_versions(["numpy", "scikit-learn", "sentence-transformers"]),
        },
        "started_at": started_at or utc_now(),
        "duration_s": duration_s,
        "notes": notes,
    }
    write_jsonl(per_item, rows)
    write_json(Path(out_dir) / f"{run_id}.json", record)
    return record

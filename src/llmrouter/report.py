"""Helpers for scripts/make_report.py: find the latest run per system, fill the resume bullets.

Numbers only ever come from run records; a bullet value that is missing (or whose claim does
not hold) keeps its {placeholder}.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import ROOT

_PLACEHOLDER = re.compile(r"\{([a-zA-Z0-9_]+)\}")


def latest_runs(runs_dir: Path, splits: tuple[str, ...] = ("test",)) -> dict[str, dict]:
    """{system_id: record} of the latest run per system whose dataset split is in `splits`."""
    out: dict[str, dict] = {}
    for p in sorted(Path(runs_dir).glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if (rec.get("dataset") or {}).get("split") in splits:
            out[rec["system_id"]] = rec
    return out


def per_item(rec: dict) -> dict[str, dict]:
    path = ROOT / rec["per_item_file"]
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in rows if "id" in r}


def bullet_template(project_md: str) -> list[str]:
    """The bullet lines under '## Resume bullets' in PROJECT.md."""
    lines, inside = [], False
    for line in project_md.splitlines():
        if line.startswith("## "):
            inside = line.startswith("## Resume bullets")
            continue
        if inside and line.strip().startswith("- "):
            lines.append(line.strip())
    return lines


def fill(template: str, values: dict[str, str | None]) -> str:
    """Replace {name} with values[name] when it is present and not None."""

    def sub(m):
        v = values.get(m.group(1))
        return m.group(0) if v is None else str(v)

    return _PLACEHOLDER.sub(sub, template)


def missing(text: str) -> list[str]:
    return _PLACEHOLDER.findall(text)

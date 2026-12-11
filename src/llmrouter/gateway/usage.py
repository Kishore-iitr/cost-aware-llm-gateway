"""Usage log: one SQLite row per gateway request."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

COLUMNS = [
    ("ts", "REAL"),
    ("request_id", "TEXT"),
    ("model", "TEXT"),  # what the client asked for: auto or a tier id
    ("routed_tier", "TEXT"),
    ("served_by", "TEXT"),
    ("escalated", "INTEGER"),
    ("cache", "TEXT"),  # off | miss | exact | semantic
    ("quality", "REAL"),
    ("lambda", "REAL"),
    ("n_calls", "INTEGER"),
    ("input_tokens", "INTEGER"),
    ("output_tokens", "INTEGER"),
    ("gpu_seconds", "REAL"),
    ("latency_ms", "REAL"),
    ("overhead_ms", "REAL"),
    ("error", "TEXT"),
]


class UsageLog:
    def __init__(self, path: str | Path | None):
        if path is not None and str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path or ":memory:"), check_same_thread=False)
        cols = ", ".join(f"{n} {t}" for n, t in COLUMNS)
        self.db.execute(f"CREATE TABLE IF NOT EXISTS usage ({cols})")
        self.db.commit()

    def log(self, **row) -> None:
        row.setdefault("ts", time.time())
        names = [n for n, _ in COLUMNS]
        self.db.execute(
            f"INSERT INTO usage ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
            [row.get(n) for n in names],
        )
        self.db.commit()

    def rows(self) -> list[dict]:
        cur = self.db.execute("SELECT * FROM usage ORDER BY ts")
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    def close(self) -> None:
        self.db.close()

"""Semantic cache: SQLite store + in-memory cosine search (M5).

lookup(prompt, emb):
  1. exact: the same prompt text was answered before -> that answer (always safe);
  2. semantic: the most similar stored prompt has cosine >= tau -> its answer.
tau = None turns the semantic step off (exact repeats only). tau is chosen on the val replay
(scripts/sweep_cache.py: highest hit rate with false-hit rate <= 1%).

`simulate` replays a request stream against a cache on embeddings only (no generation), so the
tau sweep can score hit and false-hit rates for many thresholds quickly; the gateway uses the
same rule.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np


def prompt_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


class SemanticCache:
    def __init__(self, path: str | Path | None, dim: int, tau: float | None):
        self.tau = tau
        self.dim = dim
        if path is not None and str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path or ":memory:"), check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS entries (id INTEGER PRIMARY KEY, key TEXT, prompt TEXT, "
            "emb BLOB, payload TEXT, created REAL)"
        )
        self.db.commit()
        self.keys: dict[str, int] = {}
        self.payloads: list[dict] = []
        self._E = np.zeros((0, dim), dtype=np.float32)
        for key, emb, payload in self.db.execute(
            "SELECT key, emb, payload FROM entries ORDER BY id"
        ):
            self._append(key, np.frombuffer(emb, dtype=np.float32), json.loads(payload))

    def _append(self, key: str, emb: np.ndarray, payload: dict) -> None:
        self.keys.setdefault(key, len(self.payloads))
        self.payloads.append(payload)
        self._E = np.vstack([self._E, emb.reshape(1, -1).astype(np.float32)])

    def __len__(self) -> int:
        return len(self.payloads)

    def lookup(self, prompt: str, emb: np.ndarray) -> tuple[dict, float, str] | None:
        """(payload, similarity, 'exact' | 'semantic') or None."""
        j = self.keys.get(prompt_key(prompt))
        if j is not None:
            return self.payloads[j], 1.0, "exact"
        if self.tau is None or not len(self):
            return None
        sims = self._E @ np.asarray(emb, dtype=np.float32)
        j = int(np.argmax(sims))
        if sims[j] >= self.tau:
            return self.payloads[j], float(sims[j]), "semantic"
        return None

    def store(self, prompt: str, emb: np.ndarray, payload: dict) -> None:
        key = prompt_key(prompt)
        emb = np.asarray(emb, dtype=np.float32)
        self.db.execute(
            "INSERT INTO entries (key, prompt, emb, payload, created) VALUES (?, ?, ?, ?, ?)",
            (key, prompt, emb.tobytes(), json.dumps(payload), time.time()),
        )
        self.db.commit()
        self._append(key, emb, payload)

    def close(self) -> None:
        self.db.close()


def simulate(prompts: list[str], embs: np.ndarray, groups: list[str], tau: float | None) -> dict:
    """Replay a stream in order against an empty cache that stores every miss.
    A hit is false when the served entry belongs to another answer group (another question,
    or a hard negative of it). Returns per-request outcomes and the rates."""
    keys: dict[str, int] = {}
    E = np.zeros((len(prompts), embs.shape[1]), dtype=np.float32)
    stored_groups: list[str] = []
    outcome = []
    for p, e, g in zip(prompts, embs, groups, strict=True):
        n = len(stored_groups)
        j = keys.get(p)
        kind = "exact" if j is not None else None
        if j is None and tau is not None and n:
            sims = E[:n] @ e
            jj = int(np.argmax(sims))
            if sims[jj] >= tau:
                j, kind = jj, "semantic"
        if j is None:
            keys.setdefault(p, n)
            E[n] = e
            stored_groups.append(g)
            outcome.append({"hit": False})
        else:
            outcome.append({"hit": True, "kind": kind, "false": stored_groups[j] != g})
    hits = [o for o in outcome if o["hit"]]
    return {
        "n": len(prompts),
        "hit_rate": len(hits) / len(prompts) if prompts else 0.0,
        "false_hit_rate": sum(o["false"] for o in hits) / len(prompts) if prompts else 0.0,
        "false_share_of_hits": sum(o["false"] for o in hits) / len(hits) if hits else 0.0,
        "exact_hits": sum(o["kind"] == "exact" for o in hits),
        "semantic_hits": sum(o["kind"] == "semantic" for o in hits),
        "outcome": outcome,
    }

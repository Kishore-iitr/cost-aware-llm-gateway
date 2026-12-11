"""Run one tier over a list of items: generate, grade, log.

Shared by the pilot (scripts/run_pilot.py) and the full labeling run (scripts/label_tier.py),
so both use the same prompt, extractor, grader and run-record format. Every tier is a local
Ollama model; nothing here calls a paid service.

Progress is appended to data/partial/<tag>_<split>.jsonl after every item, so a run can stop
(crash, time limit, end of a Kaggle session) and resume; errored items are retried on resume.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import DATA, ROOT
from .clients import Completion
from .data import items_sha256
from .grade import grade_item
from .prompts import messages, template_info
from .runlog import (
    git_sha,
    make_run_id,
    package_versions,
    python_version,
    utc_now,
    write_json,
    write_jsonl,
)
from .tiers import Tier


class Incomplete(RuntimeError):
    """The run stopped at its time limit; progress is kept in the checkpoint file."""


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def gpu_name() -> str | None:
    """Name of the first NVIDIA GPU (e.g. 'Tesla T4'), for the run record."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        ).stdout.strip()
        return out.splitlines()[0].strip() if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def add_usage(total: dict, usage: dict) -> dict:
    for k, v in usage.items():
        if isinstance(v, int | float):
            total[k] = total.get(k, 0) + v
    return total


def _pct(xs: list[float], q: float) -> float | None:
    return float(np.percentile(xs, q)) if xs else None


def token_stats(rows: list[dict], key: str) -> dict:
    # None = not reported (thinking tokens of thinking tiers): left out, not counted as 0
    xs = [r["usage"][key] for r in rows if r.get("usage") and r["usage"].get(key) is not None]
    if not xs:
        return {}
    return {
        "mean": float(np.mean(xs)),
        "p50": _pct(xs, 50),
        "p90": _pct(xs, 90),
        "max": float(max(xs)),
        "n": len(xs),
    }


def summarize(rows: list[dict]) -> dict:
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None and not r.get("error")]
    m = {
        "n": len(rows),
        "accuracy": float(np.mean([r["correct"] for r in rows])) if rows else None,
        "n_correct": int(sum(r["correct"] for r in rows)),
        "accuracy_by_source": {
            s: float(np.mean([r["correct"] for r in v])) for s, v in sorted(by_src.items())
        },
        "n_by_source": {s: len(v) for s, v in sorted(by_src.items())},
        "no_answer_rate": float(np.mean([r["pred"] is None for r in rows])) if rows else None,
        "extract_methods": dict(Counter(r["method"] for r in rows)),
        "n_errors": sum(1 for r in rows if r.get("error")),
        "n_refusals": sum(1 for r in rows if r.get("stop_reason") == "refusal"),
        "n_max_tokens_stops": sum(
            1 for r in rows if r.get("stop_reason") in ("max_tokens", "length")
        ),
        "cost_usd": float(sum(r["cost_usd"] for r in rows)),
        "cost_per_1k_usd": float(1000 * np.mean([r["cost_usd"] for r in rows])) if rows else None,
        "latency_p50_s": _pct(lat, 50),
        "latency_p95_s": _pct(lat, 95),
        "tokens": {
            k: token_stats(rows, k) for k in ("input_tokens", "output_tokens", "thinking_tokens")
        },
        "tokens_by_source": {
            s: {k: token_stats(v, k) for k in ("input_tokens", "output_tokens", "thinking_tokens")}
            for s, v in sorted(by_src.items())
        },
    }
    return m


def make_row(item: dict, comp: Completion) -> dict:
    g = grade_item(item, comp.text)
    return {
        "id": item["id"],
        "source": item["source"],
        "stratum": item["stratum"],
        "gold": item["gold"],
        "pred": g.pred,
        "correct": bool(g.correct),
        "method": g.method,
        "grade_note": g.note,
        "stop_reason": comp.stop_reason,
        "usage": comp.usage,
        "cost_usd": 0.0,  # local model: no API cost (compute cost = GPU-seconds, M2/M3)
        "latency_s": comp.latency_s,
        "error": comp.error,
        "request_id": comp.request_id,
        "meta": comp.meta,
        "text": comp.text,
    }


def partial_path(tag: str, split: str) -> Path:
    """Checkpoint file of a labeling run (append-only JSONL)."""
    return DATA / "partial" / f"{tag}_{split}.jsonl"


def _load_done(partial: Path) -> dict[str, dict]:
    done = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):  # errored rows (timeouts, server down) are retried
                    done[r["id"]] = r
    return done


def _run_local(
    client, items: list[dict], partial: Path, workers: int = 1, stop_at: float | None = None
) -> list[dict]:
    """Generate with an append-only checkpoint. `workers` > 1 sends parallel requests to the
    same Ollama server (set OLLAMA_NUM_PARALLEL to match). `stop_at` (unix time): start no new
    item after it, finish the ones in flight, then raise Incomplete."""
    done = _load_done(partial)
    todo = [it for it in items if it["id"] not in done]
    partial.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with (
        open(partial, "a", encoding="utf-8", newline="\n") as f,
        tqdm(desc=client.tier.id, initial=len(done), total=len(items)) as bar,
        ThreadPoolExecutor(max_workers=workers) as ex,
    ):

        def work(it: dict) -> None:
            row = make_row(it, client.complete(messages(it)))
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                done[it["id"]] = row
                bar.update(1)

        queue, running = list(todo), set()
        while queue or running:
            while queue and len(running) < workers and (stop_at is None or time.time() < stop_at):
                running.add(ex.submit(work, queue.pop(0)))
            if not running:
                break  # time is up and nothing is in flight
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                fut.result()  # re-raise worker exceptions
    missing = [it["id"] for it in items if it["id"] not in done]
    if missing:
        raise Incomplete(
            f"stopped at the time limit with {len(items) - len(missing)}/{len(items)} items done; "
            f"progress is in {partial}. Re-run the same command to resume."
        )
    return [done[it["id"]] for it in items]


def run_system(
    system: Tier,
    items: list[dict],
    *,
    out_dir: Path,
    dataset_name: str,
    split: str,
    description: str = "",
    notes: str = "",
    run_tag: str | None = None,
    extra_config: dict | None = None,
    hardware: str | None = None,
    workers: int = 1,
    stop_at: float | None = None,
) -> dict:
    if system.provider != "ollama":
        raise ValueError(f"{system.id}: only local Ollama tiers are supported")
    from .clients.ollama import OllamaTier

    run_id = make_run_id(run_tag or system.id)
    started, t0 = utc_now(), time.perf_counter()
    client = OllamaTier(system)
    config = {
        "system": system.to_dict(),
        "prompt_template": template_info(),
        "mode": "local",
        "workers": workers,
        "ollama": {"version": client.version(), "installed_digest": client.digest()},
        **(extra_config or {}),
    }
    if system.ollama_digest and config["ollama"]["installed_digest"] != system.ollama_digest:
        raise RuntimeError(
            f"installed {system.model} digest {config['ollama']['installed_digest']} != "
            f"config {system.ollama_digest}"
        )
    partial = partial_path(run_tag or system.id, split)
    n_resumed = len(_load_done(partial))  # done in earlier sessions (not in duration_s)
    rows = _run_local(client, items, partial, workers=workers, stop_at=stop_at)
    errored = [r["id"] for r in rows if r.get("error")]
    if errored:
        raise RuntimeError(
            f"{len(errored)} items errored (first: {errored[0]}: "
            f"{next(r['error'] for r in rows if r.get('error'))}). Progress is kept in "
            f"{partial}; re-run the same command to retry them. No run JSON was written."
        )

    usage: dict = {}
    for r in rows:
        add_usage(usage, r["usage"] or {})
    metrics = summarize(rows)
    per_item = out_dir / f"{run_id}.items.jsonl"
    record = {
        "run_id": run_id,
        "system_id": system.id,
        "description": description
        or f"{system.id}: {system.model}, thinking {'on' if system.think else 'off'}",
        "config": config,
        "git_sha": git_sha(ROOT),
        "dataset": {
            "name": dataset_name,
            "split": split,
            "n": len(items),
            "sha256": items_sha256(items),
        },
        "metrics": metrics,
        "per_item_file": _rel(per_item),
        "usage": usage,
        "cost_usd": 0.0,
        "hardware": hardware or f"{gpu_name() or 'unknown GPU'} (Ollama)",
        "software": {
            "python": python_version(),
            **package_versions(["httpx", "math-verify", "datasets"]),
        },
        "started_at": started,
        "duration_s": time.perf_counter() - t0,  # this session only
        "items_from_earlier_sessions": n_resumed,
        "notes": notes,
    }
    write_jsonl(per_item, rows)
    write_json(out_dir / f"{run_id}.json", record)
    return record

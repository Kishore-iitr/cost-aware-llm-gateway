"""Run one system (a tier or a baseline) over a list of items: generate, grade, log.

Shared by the pilot (scripts/run_pilot.py) and the full labeling run (M2), so both use the
same prompt, extractor, grader and run-record format.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import DATA, ROOT
from .clients import Completion
from .data import items_sha256
from .grade import grade_item
from .pricing import add_usage, cost_usd, pricing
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

BATCH_STATE_DIR = DATA / "batches"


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


def paid_cost_cap(system: Tier, items: list[dict], batch: bool) -> tuple[int, float]:
    """Upper bound for a paid run: every reply uses all max_tokens; input ~ chars/3 (rough)."""
    from .prompts import render

    p = pricing()["models"][system.model]
    disc = pricing()["batch_discount"] if batch else 1.0
    in_tok = sum(len(render(it)) // 3 for it in items)
    cap = (in_tok * p["input"] + len(items) * system.max_tokens * p["output"]) / 1e6 * disc
    return in_tok, cap


def _pct(xs: list[float], q: float) -> float | None:
    return float(np.percentile(xs, q)) if xs else None


def token_stats(rows: list[dict], key: str) -> dict:
    xs = [r["usage"].get(key, 0) for r in rows if r.get("usage")]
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


def make_row(item: dict, comp: Completion, model: str, batch: bool) -> dict:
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
        "cost_usd": cost_usd(model, comp.usage, batch=batch) if comp.usage else 0.0,
        "latency_s": comp.latency_s,
        "error": comp.error,
        "request_id": comp.request_id,
        "meta": comp.meta,
        "text": comp.text,
    }


def _run_local(client, items: list[dict], partial: Path, model: str) -> list[dict]:
    """Sequential local generation with an append-only checkpoint (resumable)."""
    done = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):  # errored rows (timeouts, server down) are retried
                    done[r["id"]] = r
    todo = [it for it in items if it["id"] not in done]
    partial.parent.mkdir(parents=True, exist_ok=True)
    with open(partial, "a", encoding="utf-8", newline="\n") as f:
        for it in tqdm(todo, desc=client.tier.id, initial=len(done), total=len(items)):
            row = make_row(it, client.complete(messages(it)), model, batch=False)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done[it["id"]] = row
    return [done[it["id"]] for it in items]


def _run_live(client, items: list[dict], model: str, workers: int) -> list[dict]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        comps = list(
            tqdm(
                ex.map(lambda it: client.complete(messages(it)), items),
                total=len(items),
                desc=client.tier.id,
            )
        )
    return [make_row(it, c, model, batch=False) for it, c in zip(items, comps, strict=True)]


def _run_batch(
    client, items: list[dict], run_id: str, resume_state: Path | None, poll_s: float
) -> tuple[list[dict], dict]:
    if resume_state:
        state = json.loads(resume_state.read_text(encoding="utf-8"))
        batch_id = state["batch_id"]
        print(f"  resuming batch {batch_id}")
    else:
        state_file = BATCH_STATE_DIR / f"{run_id}.json"
        batch_id = client.submit_batch([(it["id"], messages(it)) for it in items], state_file)
        state = json.loads(state_file.read_text(encoding="utf-8"))
        print(f"  submitted batch {batch_id} ({len(items)} requests); state: {state_file}")
    batch = client.wait_batch(batch_id, poll_s=poll_s)
    results = client.collect_batch(batch_id, state["custom_ids"])
    missing = Completion(None, None, error="missing from batch results")
    rows = [
        make_row(it, results.get(it["id"], missing), client.tier.model, batch=True) for it in items
    ]
    info = {
        "batch_id": batch_id,
        "created_at": str(batch.created_at),
        "ended_at": str(batch.ended_at),
        "request_counts": batch.request_counts.model_dump(),
    }
    return rows, info


def run_system(
    system: Tier,
    items: list[dict],
    *,
    out_dir: Path,
    dataset_name: str,
    split: str,
    mode: str = "batch",
    description: str = "",
    notes: str = "",
    run_tag: str | None = None,
    resume_state: Path | None = None,
    live_workers: int = 4,
    poll_s: float = 30.0,
    extra_config: dict | None = None,
    hardware: str | None = None,
) -> dict:
    run_id = make_run_id(run_tag or system.id)
    started, t0 = utc_now(), time.perf_counter()
    config = {
        "system": system.to_dict(),
        "prompt_template": template_info(),
        "mode": mode,
        **(extra_config or {}),
    }
    batch_info = None

    if system.provider == "ollama":
        from .clients.ollama import OllamaTier

        client = OllamaTier(system)
        config["ollama"] = {"version": client.version(), "installed_digest": client.digest()}
        if system.ollama_digest and config["ollama"]["installed_digest"] != system.ollama_digest:
            raise RuntimeError(
                f"installed {system.model} digest "
                f"{config['ollama']['installed_digest']} != config "
                f"{system.ollama_digest}"
            )
        config["mode"] = "local"
        partial = DATA / "partial" / f"{run_tag or system.id}_{split}.jsonl"
        rows = _run_local(client, items, partial, system.model)
        errored = [r["id"] for r in rows if r.get("error")]
        if errored:
            raise RuntimeError(
                f"{len(errored)} items errored (first: {errored[0]}: "
                f"{next(r['error'] for r in rows if r.get('error'))}). Progress is kept in "
                f"{partial}; re-run the same command to retry them. No run JSON was written."
            )
        hardware = hardware or f"{gpu_name() or 'unknown GPU'} (Ollama)"
    else:
        from .clients.claude import ClaudeTier

        client = ClaudeTier(system)
        if mode == "batch":
            rows, batch_info = _run_batch(client, items, run_id, resume_state, poll_s)
        elif mode == "live":
            rows = _run_live(client, items, system.model, live_workers)
        else:
            raise ValueError(mode)
        hardware = hardware or "API"

    usage: dict = {}
    for r in rows:
        add_usage(usage, r["usage"] or {})
    metrics = summarize(rows)
    per_item = out_dir / f"{run_id}.items.jsonl"
    record = {
        "run_id": run_id,
        "system_id": system.id,
        "description": description
        or f"{system.id}: {system.model}" + (f", effort {system.effort}" if system.effort else ""),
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
        "cost_usd": metrics["cost_usd"],
        "batch": batch_info,
        "hardware": hardware,
        "software": {
            "python": python_version(),
            **package_versions(["anthropic", "httpx", "math-verify", "datasets"]),
        },
        "started_at": started,
        "duration_s": time.perf_counter() - t0,
        "notes": notes,
    }
    write_jsonl(per_item, rows)
    write_json(out_dir / f"{run_id}.json", record)
    return record

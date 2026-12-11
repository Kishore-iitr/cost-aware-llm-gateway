"""M6: latency and load benchmark against the running gateway (laptop) -> results/runs.

    uv run scripts/serve.py --no-cache            # terminal 1 (cache off: every request is real)
    uv run scripts/bench_latency.py               # terminal 2

1. per tier: requests forced to one tier (model=<tier>), one at a time -> end-to-end p50/p95
2. auto: routed requests at concurrency 1 and 4 -> p50/p95 latency, gateway overhead
   (x-overhead-ms: time not spent waiting for Ollama: embedding, cache, router, logging),
   throughput and tier mix
Prompts are test items in a fixed hash order (different items per block, so nothing repeats).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

import httpx
import numpy as np

from llmrouter import CONFIGS, DATA
from llmrouter.data import hash_key, load_frozen
from llmrouter.label import gpu_name
from llmrouter.prompts import render
from llmrouter.records import write_eval_run
from llmrouter.runlog import utc_now
from llmrouter.tiers import load_systems, tier_ids


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else None


async def one(client, prompt: str, model: str, quality: float | None) -> dict:
    headers = {} if quality is None else {"x-quality": str(quality)}
    t0 = time.perf_counter()
    r = await client.post(
        "/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": prompt}]},
        headers=headers,
    )
    wall = (time.perf_counter() - t0) * 1000
    h = r.headers
    return {
        "status": r.status_code,
        "model": model,
        "client_ms": wall,
        "latency_ms": float(h.get("x-latency-ms", "nan")),
        "overhead_ms": float(h.get("x-overhead-ms", "nan")),
        "tier": h.get("x-tier"),
        "routed_tier": h.get("x-routed-tier"),
        "cache": h.get("x-cache"),
        "escalated": h.get("x-escalated") == "1",
        "gpu_s": float(h.get("x-gpu-seconds", "nan")),
    }


async def block(client, prompts, model, quality, concurrency) -> tuple[list[dict], float]:
    sem = asyncio.Semaphore(concurrency)

    async def run(p):
        async with sem:
            return await one(client, p, model, quality)

    t0 = time.perf_counter()
    rows = await asyncio.gather(*[run(p) for p in prompts])
    return list(rows), time.perf_counter() - t0


def stats(rows: list[dict], wall_s: float) -> dict:
    ok = [r for r in rows if r["status"] == 200 and r["cache"] in ("miss", "off")]
    lat = [r["client_ms"] for r in ok]
    ovh = [r["overhead_ms"] for r in ok]
    tiers = [r["tier"] for r in ok]
    return {
        "n": len(rows),
        "n_ok_uncached": len(ok),
        "latency_p50_ms": pct(lat, 50),
        "latency_p95_ms": pct(lat, 95),
        "overhead_p50_ms": pct(ovh, 50),
        "overhead_p95_ms": pct(ovh, 95),
        "throughput_rps": len(ok) / wall_s if wall_s else None,
        "tier_mix": {t: tiers.count(t) / len(tiers) for t in sorted(set(tiers))} if tiers else {},
        "escalation_rate": float(np.mean([r["escalated"] for r in ok])) if ok else None,
    }


async def main_async(args) -> int:
    started, t0 = utc_now(), time.perf_counter()
    test = load_frozen("test", DATA, CONFIGS / "splits.lock.json")
    pool = sorted(test, key=lambda it: hash_key("latency", it["id"]))
    systems = load_systems()
    cursor = 0

    def take(n):
        nonlocal cursor
        out = pool[cursor : cursor + n]
        cursor += n
        return out

    results, rows_all, used = {"per_tier": {}, "auto": {}}, [], []
    async with httpx.AsyncClient(base_url=args.url, timeout=None) as client:
        health = (await client.get("/health")).json()
        print("gateway:", health)
        for t in args.tiers:
            n = args.n_think if systems[t].think else args.n_tier
            items = take(n)
            used += items
            rows, wall = await block(client, [render(it) for it in items], t, None, 1)
            results["per_tier"][t] = stats(rows, wall)
            rows_all += [{"block": f"tier:{t}", **r} for r in rows]
            print(t, results["per_tier"][t])
        for c in args.concurrency:
            items = take(args.n_auto)
            used += items
            rows, wall = await block(client, [render(it) for it in items], "auto", args.quality, c)
            results["auto"][str(c)] = stats(rows, wall)
            rows_all += [{"block": f"auto:c{c}", **r} for r in rows]
            print(f"auto c={c}", results["auto"][str(c)])

    auto1 = results["auto"].get("1") or next(iter(results["auto"].values()), {})
    metrics = {
        **results,
        "overhead_p95_ms": auto1.get("overhead_p95_ms"),
        "overhead_p50_ms": auto1.get("overhead_p50_ms"),
        "gateway_health": health,
    }
    rec = write_eval_run(
        "latency-bench",
        "end-to-end latency per tier and routed under load, gateway overhead (laptop)",
        used,
        metrics,
        rows_all,
        {
            "url": args.url,
            "n_tier": args.n_tier,
            "n_think": args.n_think,
            "n_auto": args.n_auto,
            "concurrency": args.concurrency,
            "quality": args.quality,
        },
        split="test",
        hardware=f"{gpu_name() or 'unknown GPU'} (laptop, Ollama + gateway)",
        started_at=started,
        duration_s=time.perf_counter() - t0,
        notes="latency only; accuracy is not scored here",
    )
    print(f"wrote {rec['run_id']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--tiers", nargs="+", default=tier_ids())
    ap.add_argument("--n-tier", type=int, default=10, help="requests per thinking-off tier")
    ap.add_argument("--n-think", type=int, default=5, help="requests per thinking tier (slow)")
    ap.add_argument("--n-auto", type=int, default=20, help="routed requests per concurrency")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--quality", type=float, help="x-quality for routed requests (default: none)")
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())

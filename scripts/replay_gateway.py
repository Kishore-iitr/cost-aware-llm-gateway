"""M5: replay the cache traffic through the real gateway app -> results/runs/<id>_R+E+C.json.

    uv run scripts/replay_gateway.py --split test
    uv run scripts/replay_gateway.py --split test --offline      # labels only, no Ollama calls

Every request goes through the same FastAPI app as scripts/serve.py (in-process, over ASGI):
cache (tau from results/router/cache.json, chosen on val) -> router -> 3-sample check. The
backend answers from the tier labels: a base item's reply for (tier, seed) is the labeled one.
Paraphrases and hard negatives have no labels, so their replies are generated live with the
same tier settings through Ollama (laptop or Kaggle) and kept in
data/partial/replay-live_<split>.jsonl, so a re-run reuses them.

Each ordering starts from an empty cache. The same requests without the cache (R+E) are the
comparison. False hit = a hit served from another answer group (src/llmrouter/replay.py).
Accuracy counts requests with a known gold (math hard negatives have none).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv

from llmrouter import DATA
from llmrouter.cache import SemanticCache
from llmrouter.clients import Completion
from llmrouter.clients.ollama import OllamaTier
from llmrouter.data import file_sha256
from llmrouter.embed import Embedder, cached_encode
from llmrouter.experiment import ROUTER_FILE, gateway_config, load_setup
from llmrouter.gateway import create_app
from llmrouter.gateway.app import resolve_tau
from llmrouter.gateway.usage import UsageLog
from llmrouter.grade import grade_item
from llmrouter.prompts import render
from llmrouter.records import write_eval_run
from llmrouter.replay import ORDERINGS, ordering
from llmrouter.router import RouterModel
from llmrouter.runlog import utc_now


class LabelBackend:
    """Answers from the tier labels; unlabeled (item, system) pairs are generated live once."""

    def __init__(self, labels, by_prompt: dict[str, dict], live_file: Path, offline: bool):
        self.labels, self.by_prompt, self.offline = labels, by_prompt, offline
        self.live_file = live_file
        self.live: dict[tuple[str, str], dict] = {}
        if live_file.exists():
            for line in live_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.live[(r["id"], r["system"])] = r
        self.counts = Counter()
        self.lock = asyncio.Lock()

    @staticmethod
    def _completion(row: dict) -> Completion:
        return Completion(
            row.get("text"),
            row.get("stop_reason"),
            row.get("usage") or {},
            row.get("latency_s"),
            meta=row.get("meta") or {},
        )

    async def complete(self, tier, messages, seed=None) -> Completion:
        item = self.by_prompt[messages[-1]["content"]]
        system = f"{tier.id}-s{seed}" if seed else tier.id
        rows = self.labels.rows.get(system)
        if rows and item["id"] in rows:
            self.counts["label"] += 1
            return self._completion(rows[item["id"]])
        key = (item["id"], system)
        if key in self.live:
            self.counts["live_reused"] += 1
            return self._completion(self.live[key])
        if self.offline:
            raise RuntimeError(f"no label for {key} and --offline was given")
        client = OllamaTier(tier)
        kwargs = {} if seed is None else {"seed": seed}
        comp = await asyncio.to_thread(client.complete, messages, **kwargs)
        if comp.error:
            return comp
        row = {
            "id": item["id"],
            "system": system,
            "text": comp.text,
            "stop_reason": comp.stop_reason,
            "usage": comp.usage,
            "latency_s": comp.latency_s,
            "meta": comp.meta,
        }
        async with self.lock:
            self.live[key] = row
            with open(self.live_file, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.counts["live_new"] += 1
        return comp


class LookupEmbedder:
    """Precomputed embeddings of the replay prompts (same model and revision)."""

    def __init__(self, base: Embedder, prompts: list[str]):
        self.base, self.dim = base, base.dim
        self.table = dict(zip(prompts, cached_encode(base, prompts), strict=True))

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack(
            [self.table[t] if t in self.table else self.base.encode([t])[0] for t in texts]
        )

    def info(self) -> dict:
        return self.base.info()


async def run_stream(app, stream: list[dict]) -> list[dict]:
    out, source_group = [], {}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway", timeout=None) as c:
        for pos, r in enumerate(stream):
            item = r["item"]
            resp = await c.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": render(item)}]},
            )
            body = resp.json()
            row = {
                "pos": pos,
                "req": r["req"],
                "type": r["type"],
                "group": r["group"],
                "item_id": item["id"],
                "status": resp.status_code,
            }
            if resp.status_code != 200:
                row["error"] = body.get("error", {}).get("message")
                out.append(row)
                continue
            g = body["gateway"]
            source_group[body["id"]] = r["group"]
            hit = g["cache"] in ("exact", "semantic")
            src = source_group.get(g.get("cache_source_id")) if hit else None
            text = body["choices"][0]["message"]["content"]
            correct = bool(grade_item(item, text).correct) if item.get("gold") is not None else None
            row.update(
                {
                    "cache": g["cache"],
                    "false_hit": (src != r["group"]) if hit else None,
                    "tier": g["tier"],
                    "served_by": "cache" if hit else g["served_by"],
                    "escalated": g["escalated"],
                    "gpu_s": g["gpu_seconds"],
                    "correct": correct,
                    "overhead_ms": g.get("overhead_ms"),
                }
            )
            out.append(row)
    return out


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == 200]
    hits = [r for r in ok if r["cache"] in ("exact", "semantic")]
    known = [r for r in ok if r["correct"] is not None]
    misses = [r for r in ok if r not in hits]
    by_type = {}
    for t in sorted({r["type"] for r in ok}):
        rs = [r for r in ok if r["type"] == t]
        kn = [r for r in rs if r["correct"] is not None]
        h = [r for r in rs if r["cache"] in ("exact", "semantic")]
        by_type[t] = {
            "n": len(rs),
            "hit_rate": len(h) / len(rs),
            "false_hits": sum(bool(r["false_hit"]) for r in h),
            "accuracy": float(np.mean([r["correct"] for r in kn])) if kn else None,
            "n_known_gold": len(kn),
        }
    return {
        "n": len(rows),
        "n_errors": len(rows) - len(ok),
        "hit_rate": len(hits) / len(ok) if ok else None,
        "false_hit_rate": sum(bool(r["false_hit"]) for r in hits) / len(ok) if ok else None,
        "exact_hits": sum(r["cache"] == "exact" for r in hits),
        "semantic_hits": sum(r["cache"] == "semantic" for r in hits),
        "accuracy": float(np.mean([r["correct"] for r in known])) if known else None,
        "n_known_gold": len(known),
        "gpu_s_per_1k": float(np.mean([r["gpu_s"] for r in ok]) * 1000) if ok else None,
        "escalation_rate_of_misses": float(np.mean([r["escalated"] for r in misses]))
        if misses
        else None,
        "served_by": dict(Counter(r["served_by"] for r in ok)),
        "by_type": by_type,
    }


async def main_async(args) -> int:
    started, t0 = utc_now(), time.perf_counter()
    cfg = gateway_config()
    setup = load_setup()
    router = RouterModel.load(ROUTER_FILE)
    revision = cfg["embedder"]["revision"] or router.meta["embedder"]["revision"]
    base_emb = Embedder(cfg["embedder"]["model"], revision)
    req_file = DATA / "replay" / f"{args.split}_requests.jsonl"
    reqs = [json.loads(x) for x in req_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    prompts = sorted({render(r["item"]) for r in reqs})
    by_prompt = {render(r["item"]): r["item"] for r in reqs}
    embedder = LookupEmbedder(base_emb, prompts)
    live_file = DATA / "partial" / f"replay-live_{args.split}.jsonl"
    live_file.parent.mkdir(parents=True, exist_ok=True)
    backend = LabelBackend(setup.labels, by_prompt, live_file, args.offline)
    tau = resolve_tau(cfg) if args.tau is None else args.tau
    if tau is None:
        print("no tau (results/router/cache.json missing): the cache serves exact repeats only")

    def app(with_cache: bool):
        cache = SemanticCache(None, embedder.dim, tau) if with_cache else False
        return create_app(
            cfg,
            router=router,
            embedder=embedder,
            backend=backend,
            cache=cache,
            usage=UsageLog(None),
            rates=setup.rates,
        )

    per_ordering, all_rows = [], []
    for seed in ORDERINGS:
        rows = await run_stream(app(True), ordering(reqs, seed))
        s = summarize(rows)
        per_ordering.append({"ordering": seed, **s})
        all_rows += [{"ordering": seed, **r} for r in rows]
        print(
            f"ordering {seed}: hit {s['hit_rate']:.3f}, false hit {s['false_hit_rate']:.4f}, "
            f"acc {s['accuracy']:.3f} (n {s['n_known_gold']}), {s['gpu_s_per_1k']:.0f} GPU-s/1k"
        )
    rows_nc = await run_stream(app(False), ordering(reqs, ORDERINGS[0]))
    nc = summarize(rows_nc)
    all_rows += [{"ordering": "no-cache", **r} for r in rows_nc]
    print(f"no cache: acc {nc['accuracy']:.3f}, {nc['gpu_s_per_1k']:.0f} GPU-s/1k")

    def mean(key):
        vals = [p[key] for p in per_ordering if p[key] is not None]
        return float(np.mean(vals)) if vals else None

    metrics = {
        "n_requests": len(reqs),
        "hit_rate": mean("hit_rate"),
        "false_hit_rate": mean("false_hit_rate"),
        "false_hit_rate_max": max(p["false_hit_rate"] for p in per_ordering),
        "accuracy": mean("accuracy"),
        "gpu_s_per_1k": mean("gpu_s_per_1k"),
        "orderings": per_ordering,
        "without_cache": nc,
        "gpu_s_saved_pct": (1 - mean("gpu_s_per_1k") / nc["gpu_s_per_1k"]) * 100
        if nc["gpu_s_per_1k"]
        else None,
        "backend_calls": dict(backend.counts),
    }
    rec = write_eval_run(
        "R+E+C" if args.split == "test" else f"R+E+C-{args.split}",
        "full gateway (cache + router + 3-sample check) on the cache traffic replay",
        [r["item"] for r in reqs if r["type"] == "base"],
        metrics,
        all_rows,
        {
            "tau": tau,
            "router_sha256": file_sha256(ROUTER_FILE),
            "requests_file_sha256": file_sha256(req_file),
            "escalation": cfg["escalation"],
            "embedder": base_emb.info(),
            "label_runs": setup.labels.run_ids,
            "live_replies_file": str(live_file.name),
        },
        split=args.split,
        dataset_name=f"replay-{args.split}",
        dataset_extra={"n_requests": len(reqs), "orderings": list(ORDERINGS)},
        hardware="gateway in-process; replies from tier labels + live Ollama for variants",
        started_at=started,
        duration_s=time.perf_counter() - t0,
    )
    print(f"wrote {rec['run_id']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--offline", action="store_true", help="fail instead of calling Ollama")
    ap.add_argument("--tau", type=float, help="override tau (val experiments only)")
    args = ap.parse_args()
    load_dotenv()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())

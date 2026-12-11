"""M5: cache hit rate and false-hit rate vs tau on a replay (embeddings only, no generation).

    uv run scripts/sweep_cache.py --split val     # chooses tau -> results/router/cache.json
    uv run scripts/sweep_cache.py --split test    # the same curve on test, for the chart only

Each ordering of the stream is replayed from an empty cache that stores every miss (the
gateway's rule). tau is chosen on val only: the highest mean hit rate whose false-hit rate is
<= 1% in every ordering (ties: the higher tau). The test sweep never changes tau.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from llmrouter import DATA, ROOT
from llmrouter.cache import simulate
from llmrouter.data import file_sha256
from llmrouter.embed import Embedder, cached_encode
from llmrouter.experiment import CACHE_FILE, ROUTER_FILE, gateway_config
from llmrouter.prompts import render
from llmrouter.records import write_eval_run
from llmrouter.replay import ORDERINGS, ordering
from llmrouter.router import RouterModel
from llmrouter.runlog import utc_now

MAX_FALSE_HIT = 0.01


def tau_grid() -> list[float | None]:
    return [None, *np.round(np.arange(0.80, 1.0001, 0.005), 3).tolist()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    args = ap.parse_args()
    started, t0 = utc_now(), time.perf_counter()

    req_file = DATA / "replay" / f"{args.split}_requests.jsonl"
    reqs = [json.loads(x) for x in req_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    cfg = gateway_config()
    revision = cfg["embedder"]["revision"]
    if revision is None and ROUTER_FILE.exists():
        revision = RouterModel.load(ROUTER_FILE).meta["embedder"]["revision"]
    emb = Embedder(cfg["embedder"]["model"], revision)

    unique = sorted({render(r["item"]) for r in reqs})
    vec = dict(zip(unique, cached_encode(emb, unique), strict=True))
    streams = []
    for seed in ORDERINGS:
        stream = ordering(reqs, seed)
        prompts = [render(r["item"]) for r in stream]
        streams.append((prompts, np.stack([vec[p] for p in prompts]), [r["group"] for r in stream]))

    curve = []
    for tau in tau_grid():
        per = []
        for prompts, vecs, groups in streams:
            s = simulate(prompts, vecs, groups, tau)
            s.pop("outcome")
            per.append(s)
        curve.append(
            {
                "tau": tau,
                "hit_rate": float(np.mean([p["hit_rate"] for p in per])),
                "false_hit_rate": float(np.mean([p["false_hit_rate"] for p in per])),
                "false_hit_rate_max": float(max(p["false_hit_rate"] for p in per)),
                "semantic_hits_mean": float(np.mean([p["semantic_hits"] for p in per])),
                "per_ordering": per,
            }
        )
        print(
            f"tau {tau}: hit {curve[-1]['hit_rate']:.3f}, false hit "
            f"{curve[-1]['false_hit_rate']:.4f} (max {curve[-1]['false_hit_rate_max']:.4f})"
        )

    ok = [c for c in curve if c["false_hit_rate_max"] <= MAX_FALSE_HIT]
    best = max(ok, key=lambda c: (c["hit_rate"], c["tau"] if c["tau"] is not None else -1))
    metrics = {
        "curve": curve,
        "max_false_hit_rate": MAX_FALSE_HIT,
        "chosen_tau": best["tau"] if args.split == "val" else None,
        "best_tau_on_this_split": best["tau"],
        "n_requests": len(reqs),
        "orderings": list(ORDERINGS),
    }
    rec = write_eval_run(
        f"cache-sweep-{args.split}",
        "semantic cache hit / false-hit rate vs tau (simulation on embeddings)",
        [r["item"] for r in reqs if r["type"] == "base"],
        metrics,
        [],
        {"embedder": emb.info(), "requests_file_sha256": file_sha256(req_file)},
        split=args.split,
        dataset_name=f"replay-{args.split}",
        dataset_extra={"n_requests": len(reqs)},
        started_at=started,
        duration_s=time.perf_counter() - t0,
        hardware="CPU (embeddings only)",
        notes="tau chosen here" if args.split == "val" else "chart only; tau comes from val",
    )
    print(f"wrote {rec['run_id']}; best tau on {args.split}: {best['tau']}")
    if args.split == "val":
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(
            json.dumps(
                {
                    "tau": best["tau"],
                    "chosen_on": "val",
                    "rule": f"highest hit rate with false-hit rate <= {MAX_FALSE_HIT} "
                    "in every ordering",
                    "run_id": rec["run_id"],
                    "val_hit_rate": best["hit_rate"],
                    "val_false_hit_rate": best["false_hit_rate"],
                    "embedder": emb.info(),
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"wrote {CACHE_FILE.relative_to(ROOT)} (tau = {best['tau']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

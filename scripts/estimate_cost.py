"""Full-labeling cost estimate from the pilot runs in results/pilot/.

    uv run scripts/estimate_cost.py

Per system and source: mean tokens per item from the pilot x the number of items to label
(T1-T3: all 1,500 pool items; B-opus-low: the 500 test items), at Batches API prices.
'high' uses mean + 2 standard errors per source (10 pilot items per source is a small sample).
T0 is free; its estimate is wall-clock hours on the laptop GPU.
Writes results/pilot/cost_estimate.md.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

from llmrouter import CONFIGS, RESULTS, ROOT
from llmrouter.pricing import pricing

PILOT = RESULTS / "pilot"


def latest_pilot_runs() -> dict[str, dict]:
    runs = {}
    for p in sorted(PILOT.glob("*_pilot-*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        runs[rec["system_id"]] = rec  # sorted by timestamp: the latest wins
    return runs


def per_item_rows(rec: dict) -> list[dict]:
    path = ROOT / rec["per_item_file"]
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def mean_se(xs: list[float]) -> tuple[float, float]:
    a = np.asarray(xs, dtype=float)
    se = a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return float(a.mean()), float(se)


def main() -> int:
    lock = json.loads((CONFIGS / "splits.lock.json").read_text(encoding="utf-8"))
    targets = {
        "T1": lock["counts"]["pool"],
        "T2": lock["counts"]["pool"],
        "T3": lock["counts"]["pool"],
        "B-opus-low": lock["counts"]["test"],
    }
    price = pricing()
    disc = price["batch_discount"]
    runs = latest_pilot_runs()
    lines = [
        "# Full-labeling cost estimate (from the pilot)",
        "",
        f"Prices: configs/pricing.yaml (checked {price['checked']}), Batches API = "
        f"{disc:.0%} of list price. Thinking tokens are inside output tokens.",
        "",
        "| System | Model, effort | Items | Mean in / out (thinking) tokens per item "
        "| Est. cost | High (mean+2SE) | Pilot acc | Max-token stops | Refusals |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    total, total_hi = 0.0, 0.0
    for sid, counts in targets.items():
        if sid not in runs:
            lines.append(f"| {sid} | (no pilot run) | {sum(counts.values())} | | | | | | |")
            continue
        rec = runs[sid]
        model = rec["config"]["system"]["model"]
        p = price["models"][model]
        rows = per_item_rows(rec)
        by_src = defaultdict(list)
        for r in rows:
            by_src[r["source"]].append(r)
        cost, cost_hi = 0.0, 0.0
        for src, n in counts.items():
            rs = [r for r in by_src[src] if r["usage"]]  # skip errored rows
            mi, si = mean_se([r["usage"]["input_tokens"] for r in rs])
            mo, so = mean_se([r["usage"]["output_tokens"] for r in rs])
            unit = (mi * p["input"] + mo * p["output"]) / 1e6 * disc
            unit_hi = ((mi + 2 * si) * p["input"] + (mo + 2 * so) * p["output"]) / 1e6 * disc
            cost += n * unit
            cost_hi += n * unit_hi
        m = rec["metrics"]
        tin = m["tokens"]["input_tokens"]["mean"]
        tout = m["tokens"]["output_tokens"]["mean"]
        tth = m["tokens"]["thinking_tokens"].get("mean", 0)
        effort = rec["config"]["system"].get("effort")
        lines.append(
            f"| {sid} | {model}, {effort} | {sum(counts.values())} | {tin:.0f} / {tout:.0f} "
            f"({tth:.0f}) | ${cost:.2f} | ${cost_hi:.2f} | {m['n_correct']}/{m['n']} "
            f"| {m['n_max_tokens_stops']} | {m['n_refusals']} |"
        )
        total += cost
        total_hi += cost_hi
    lines += ["", f"**Total paid labeling: ${total:.2f} (high ${total_hi:.2f}).**", ""]

    if "T0" in runs:
        rec = runs["T0"]
        rows = per_item_rows(rec)
        by_src = defaultdict(list)
        for r in rows[1:]:  # drop the first request (model load / warm-up)
            if r["latency_s"] is not None:
                by_src[r["source"]].append(r["latency_s"])
        secs = sum(np.mean(by_src[s]) * n for s, n in lock["counts"]["pool"].items())
        m = rec["metrics"]
        out_tok = sum(r["usage"].get("output_tokens", 0) for r in rows)
        eval_s = sum(r["meta"].get("eval_s", 0) for r in rows)
        lines += [
            f"T0 (local, $0): pilot accuracy {m['n_correct']}/{m['n']}, mean output "
            f"{m['tokens']['output_tokens']['mean']:.0f} tokens, decode speed "
            f"{out_tok / max(eval_s, 1e-9):.1f} tokens/s, est. {secs / 3600:.1f} h for all 1,500 "
            f"prompts (sequential, warm model). Speed depends on what else uses the GPU.",
            "",
        ]
    lines.append("Pilot accuracies are on 30 train items and are not results.")
    out = "\n".join(lines) + "\n"
    (PILOT / "cost_estimate.md").write_text(out, encoding="utf-8", newline="\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

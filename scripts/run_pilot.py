"""Pilot: 30 train prompts (10 per source) per system, to measure real token use before the
full labeling run. Results go to results/pilot/ (not results/runs/: a pilot is not a result).

    uv run scripts/run_pilot.py --systems T0                      # local, free
    uv run scripts/run_pilot.py --systems T1,T2,T3,B-opus-low     # dry run: plan + cost cap
    uv run scripts/run_pilot.py --systems T1,T2,T3,B-opus-low --submit   # paid: needs user OK

Paid systems run only with --submit. Default mode is the Message Batches API (50% price,
same path as the full labeling run); --mode live uses the Messages API.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict

from dotenv import load_dotenv

from llmrouter import DATA, RESULTS
from llmrouter.data import hash_key, read_jsonl
from llmrouter.label import run_system
from llmrouter.pricing import pricing
from llmrouter.prompts import render
from llmrouter.tiers import load_systems

PILOT_DIR = RESULTS / "pilot"


def pilot_items(per_source: int = 10) -> list[dict]:
    """Deterministic, spread-out picks from the TRAIN split (never val/test).
    GSM8K: first by hash. MATH-500: equal per level. MMLU-Pro: one per category, by hash."""
    train = read_jsonl(DATA / "splits" / "train.jsonl")
    by_src = defaultdict(list)
    for it in sorted(train, key=lambda it: hash_key("pilot", it["id"])):
        by_src[it["source"]].append(it)
    out = by_src["gsm8k"][:per_source]
    per_level = defaultdict(list)
    for it in by_src["math500"]:
        per_level[it["meta"]["level"]].append(it)
    k = per_source // len(per_level)
    out += [it for lvl in sorted(per_level) for it in per_level[lvl][:k]]
    seen, mmlu = set(), []
    for it in by_src["mmlu_pro"]:
        if it["stratum"] not in seen and len(mmlu) < per_source:
            seen.add(it["stratum"])
            mmlu.append(it)
    out += mmlu
    return out


def cost_cap(system, items, batch: bool) -> tuple[int, float]:
    """Upper bound: every response uses all max_tokens. Input tokens ~ chars/3 (rough)."""
    p = pricing()["models"][system.model]
    disc = pricing()["batch_discount"] if batch else 1.0
    in_tok = sum(len(render(it)) // 3 for it in items)
    cap = (in_tok * p["input"] + len(items) * system.max_tokens * p["output"]) / 1e6 * disc
    return in_tok, cap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="T0", help="comma list from configs/models.yaml")
    ap.add_argument("--per-source", type=int, default=10)
    ap.add_argument("--mode", choices=["batch", "live"], default="batch")
    ap.add_argument("--submit", action="store_true", help="actually call the paid API")
    ap.add_argument("--poll-s", type=float, default=30.0)
    args = ap.parse_args()

    load_dotenv()
    systems = load_systems()
    items = pilot_items(args.per_source)
    wanted = [s.strip() for s in args.systems.split(",") if s.strip()]
    counts = Counter(it["source"] for it in items)
    print(f"pilot items: {len(items)} from train ({dict(sorted(counts.items()))})")

    total_cap = 0.0
    for sid in wanted:
        system = systems[sid]
        if system.provider == "anthropic" and not args.submit:
            in_tok, cap = cost_cap(system, items, batch=args.mode == "batch")
            total_cap += cap
            print(
                f"[dry run] {sid}: {system.model} effort={system.effort} "
                f"max_tokens={system.max_tokens} mode={args.mode}: ~{in_tok} input tokens; "
                f"cost cap ${cap:.2f} if every reply hit max_tokens"
            )
            continue
        print(f"running {sid} ({system.model})")
        rec = run_system(
            system,
            items,
            out_dir=PILOT_DIR,
            dataset_name="router-pool pilot",
            split="train",
            mode=args.mode,
            run_tag=f"pilot-{sid}",
            description=f"PILOT {sid}: {system.model}"
            + (f", effort {system.effort}" if system.effort else ""),
            notes="Pilot on 30 train items to measure tokens and cost. Not a result.",
            poll_s=args.poll_s,
        )
        m = rec["metrics"]
        out_t = m["tokens"]["output_tokens"]
        print(
            f"  {sid}: acc {m['n_correct']}/{m['n']}, no-answer {m['no_answer_rate']:.2f}, "
            f"errors {m['n_errors']}, refusals {m['n_refusals']}, "
            f"max-token stops {m['n_max_tokens_stops']}, mean output tokens "
            f"{out_t.get('mean', 0):.0f}, cost ${rec['cost_usd']:.4f}, "
            f"p50 latency {m['latency_p50_s'] or 0:.1f}s -> {rec['run_id']}"
        )
    if total_cap:
        print(f"[dry run] total cap ${total_cap:.2f}. Re-run with --submit after the user's OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

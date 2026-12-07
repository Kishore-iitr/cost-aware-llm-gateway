"""Pilot: 30 train prompts (10 per source) per tier, to measure reply length, speed and
extraction before a full labeling run. Results go to results/pilot/ (not results/runs/: a pilot
is not a result). Free: every tier is a local Ollama model.

    uv run scripts/run_pilot.py --systems qwen4b
    uv run scripts/run_pilot.py --systems qwen1.7b,qwen1.7b-think,qwen4b-think
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict

from dotenv import load_dotenv

from llmrouter import DATA, RESULTS
from llmrouter.data import hash_key, read_jsonl
from llmrouter.label import run_system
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="qwen4b", help="comma list from configs/models.yaml")
    ap.add_argument("--per-source", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1, help="parallel requests to Ollama")
    args = ap.parse_args()

    load_dotenv()  # OLLAMA_BASE_URL from .env, if set
    systems = load_systems()
    items = pilot_items(args.per_source)
    wanted = [s.strip() for s in args.systems.split(",") if s.strip()]
    counts = Counter(it["source"] for it in items)
    print(f"pilot items: {len(items)} from train ({dict(sorted(counts.items()))})")

    for sid in wanted:
        system = systems[sid]
        print(f"running {sid} ({system.model}, thinking {'on' if system.think else 'off'})")
        rec = run_system(
            system,
            items,
            out_dir=PILOT_DIR,
            dataset_name="router-pool pilot",
            split="train",
            run_tag=f"pilot-{sid}",
            description=f"PILOT {sid}: {system.model}, thinking {'on' if system.think else 'off'}",
            notes="Pilot on 30 train items to measure reply length and speed. Not a result.",
            workers=args.workers,
        )
        m = rec["metrics"]
        out_t = m["tokens"]["output_tokens"]
        print(
            f"  {sid}: acc {m['n_correct']}/{m['n']}, no-answer {m['no_answer_rate']:.2f}, "
            f"errors {m['n_errors']}, length stops {m['n_max_tokens_stops']}, "
            f"mean output tokens {out_t.get('mean', 0):.0f} (max {out_t.get('max', 0):.0f}), "
            f"p50 latency {m['latency_p50_s'] or 0:.1f}s -> {rec['run_id']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

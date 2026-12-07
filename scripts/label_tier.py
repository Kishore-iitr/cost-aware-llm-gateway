"""M2: label one tier on the frozen prompt pool (same harness as the pilot). Free: local Ollama.

    uv run scripts/label_tier.py --system qwen4b                    # laptop GPU or Kaggle
    uv run scripts/label_tier.py --system qwen4b --limit 10         # smoke check -> results/smoke
    uv run scripts/label_tier.py --system qwen4b-think --workers 4 --stop-at 1765150000

Tiers label all 1,500 pool items (train + val + test: the router trains on train, picks its
operating point on val, and is scored on test). The split files are checked against
configs/splits.lock.json before anything runs.

Resumable: progress is appended to data/partial/<tag>_<split>.jsonl and a re-run skips finished
items (errored items are retried). --workers N sends N requests at once to one Ollama server
(start it with OLLAMA_NUM_PARALLEL=N). --stop-at (unix time) stops starting new items after
that time, for Kaggle's 12 h session limit.

Exit codes: 0 done (run JSON written), 3 stopped at --stop-at (resume later), 1 error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from llmrouter import CONFIGS, DATA, RESULTS, ROOT
from llmrouter.data import hash_key, load_frozen
from llmrouter.label import Incomplete, run_system
from llmrouter.tiers import load_systems, tier_ids

EXIT_STOPPED = 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help=f"one of {', '.join(tier_ids())}")
    ap.add_argument("--split", default="pool", help="pool | train | val | test")
    ap.add_argument("--limit", type=int, help="first N items in hash order (smoke check)")
    ap.add_argument("--out-dir", help="default results/runs (results/smoke with --limit)")
    ap.add_argument("--hardware", help="override the hardware string in the run record")
    ap.add_argument("--workers", type=int, default=1, help="parallel requests to Ollama")
    ap.add_argument("--stop-at", type=float, help="unix time: start no new items after it")
    args = ap.parse_args()

    load_dotenv()  # OLLAMA_BASE_URL from .env, if set
    system = load_systems()[args.system]
    items = load_frozen(args.split, DATA, CONFIGS / "splits.lock.json")

    tag = args.system
    if args.limit:
        items = sorted(items, key=lambda it: hash_key("smoke", it["id"]))[: args.limit]
        tag = f"smoke-{args.system}"
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS / ("smoke" if args.limit else "runs")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    print(
        f"{args.system}: {system.model}, thinking {'on' if system.think else 'off'}, "
        f"on {args.split} ({len(items)} items), {args.workers} worker(s) -> {out_dir}"
    )
    try:
        rec = run_system(
            system,
            items,
            out_dir=out_dir,
            dataset_name="router-pool",
            split=args.split,
            run_tag=tag,
            hardware=args.hardware,
            workers=args.workers,
            stop_at=args.stop_at,
            notes="smoke check, not a result" if args.limit else "",
        )
    except Incomplete as e:
        print(f"{args.system}: {e}")
        return EXIT_STOPPED
    m = rec["metrics"]
    print(
        f"{rec['run_id']}: acc {m['n_correct']}/{m['n']} {m['accuracy_by_source']}, "
        f"no-answer {m['no_answer_rate']:.3f}, errors {m['n_errors']}, "
        f"length stops {m['n_max_tokens_stops']}, mean output tokens "
        f"{m['tokens']['output_tokens'].get('mean', 0):.0f}, "
        f"{rec['duration_s'] / 3600:.2f} h this session, {rec['hardware']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

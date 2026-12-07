"""M2: label one system on the frozen prompt pool (same harness as the pilot).

    uv run scripts/label_tier.py --system T0                        # local GPU or Kaggle; free
    uv run scripts/label_tier.py --system T0 --limit 10             # smoke check -> results/smoke
    uv run scripts/label_tier.py --system T1                        # paid: dry run, prints cost cap
    uv run scripts/label_tier.py --system T1 --submit               # paid: needs the user's OK
    uv run scripts/label_tier.py --system T1 --resume-batch data/batches/<run_id>.json

Tiers T0-T3 label all 1,500 pool items (train + val + test: the router trains on train, picks
its operating point on val, and is scored on test). B-opus-low labels the 500 test items only.
The split files are checked against configs/splits.lock.json before anything runs.

T0 is resumable: progress is appended to data/partial/<tag>_<split>.jsonl and a re-run skips
finished items (errored items are retried). Paid systems use the Message Batches API by
default; the batch id is saved to data/batches/ right after submission.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from llmrouter import CONFIGS, DATA, RESULTS, ROOT
from llmrouter.data import hash_key, load_frozen
from llmrouter.label import paid_cost_cap, run_system
from llmrouter.tiers import load_systems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help="T0, T1, T2, T3 or B-opus-low")
    ap.add_argument(
        "--split", help="pool | train | val | test (default: pool for tiers, test for baselines)"
    )
    ap.add_argument("--mode", choices=["batch", "live"], default="batch")
    ap.add_argument("--submit", action="store_true", help="actually call the paid API")
    ap.add_argument("--resume-batch", help="state file of a submitted batch, to collect it")
    ap.add_argument("--limit", type=int, help="first N items in hash order (smoke check)")
    ap.add_argument("--out-dir", help="default results/runs (results/smoke with --limit)")
    ap.add_argument("--hardware", help="override the hardware string in the run record")
    ap.add_argument("--poll-s", type=float, default=60.0)
    args = ap.parse_args()

    load_dotenv()
    systems = load_systems()
    system = systems[args.system]
    is_baseline = not args.system.startswith("T")
    split = args.split or ("test" if is_baseline else "pool")
    items = load_frozen(split, DATA, CONFIGS / "splits.lock.json")

    tag = args.system
    if args.limit:
        items = sorted(items, key=lambda it: hash_key("smoke", it["id"]))[: args.limit]
        tag = f"smoke-{args.system}"
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS / ("smoke" if args.limit else "runs")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    print(
        f"{args.system}: {system.model}"
        + (f", effort {system.effort}" if system.effort else "")
        + f" on {split} ({len(items)} items) -> {out_dir}"
    )

    if system.provider == "anthropic" and not (args.submit or args.resume_batch):
        in_tok, cap = paid_cost_cap(system, items, batch=args.mode == "batch")
        print(
            f"[dry run] ~{in_tok} input tokens; cost cap ${cap:.2f} if every reply used all "
            f"{system.max_tokens} tokens ({args.mode} prices). Nothing was sent. "
            f"Re-run with --submit after the user's OK."
        )
        return 0

    rec = run_system(
        system,
        items,
        out_dir=out_dir,
        dataset_name="router-pool",
        split=split,
        mode=args.mode,
        run_tag=tag,
        resume_state=Path(args.resume_batch) if args.resume_batch else None,
        poll_s=args.poll_s,
        hardware=args.hardware,
        notes="smoke check, not a result" if args.limit else "",
    )
    m = rec["metrics"]
    print(
        f"{rec['run_id']}: acc {m['n_correct']}/{m['n']} {m['accuracy_by_source']}, "
        f"no-answer {m['no_answer_rate']:.3f}, errors {m['n_errors']}, refusals "
        f"{m['n_refusals']}, max-token stops {m['n_max_tokens_stops']}, "
        f"cost ${rec['cost_usd']:.2f}, {rec['duration_s'] / 3600:.2f} h, {rec['hardware']}"
    )
    if m["n_errors"]:
        print(
            "Some requests errored (see the per-item file). Before M3, resubmit those items "
            "and record it in the Progress log."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

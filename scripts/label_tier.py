"""M2: label one tier on the frozen prompt pool (same harness as the pilot). Free: local Ollama.

    uv run scripts/label_tier.py --system qwen4b                    # laptop GPU or Kaggle
    uv run scripts/label_tier.py --system qwen4b --limit 10         # smoke check -> results/smoke
    uv run scripts/label_tier.py --system qwen4b-think --workers 4 --stop-at 1765150000 --hub-sync
    uv run scripts/label_tier.py --system qwen1.7b --seed 1         # extra sample (escalation, M4)

Tiers label all 1,500 pool items (train + val + test: the router trains on train, picks its
operating point on val, and is scored on test). The split files are checked against
configs/splits.lock.json before anything runs.

Resumable: progress is appended to data/partial/<tag>_<split>.jsonl and a re-run skips finished
items (errored items are retried). --workers N sends N requests at once to one Ollama server
(start it with OLLAMA_NUM_PARALLEL=N). --stop-at (unix time) stops starting new items after
that time, for Kaggle's 12 h session limit. --hub-sync pushes the checkpoint to the private HF
repo every --sync-min minutes and the run files when done (src/llmrouter/hub.py).
--seed N relabels a tier with sampling seed N as system "<tier>-sN" (the 3-sample escalation
check uses seeds 0, 1, 2 of the thinking-off tiers).

Exit codes: 0 done or skipped, 3 stopped at --stop-at (resume later), 1 error.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from dotenv import load_dotenv

from llmrouter import CONFIGS, DATA, RESULTS, ROOT, hub
from llmrouter.data import hash_key, load_frozen
from llmrouter.label import Incomplete, partial_path, run_system
from llmrouter.tiers import load_systems, tier_ids

EXIT_STOPPED = 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help=f"one of {', '.join(tier_ids())}")
    ap.add_argument("--seed", type=int, help="sampling seed for an extra sample (system <tier>-sN)")
    ap.add_argument("--split", default="pool", help="pool | train | val | test")
    ap.add_argument("--limit", type=int, help="first N items in hash order (smoke check)")
    ap.add_argument("--out-dir", help="default results/runs (results/smoke with --limit)")
    ap.add_argument("--hardware", help="override the hardware string in the run record")
    ap.add_argument("--workers", type=int, default=1, help="parallel requests to Ollama")
    ap.add_argument("--stop-at", type=float, help="unix time: start no new items after it")
    ap.add_argument("--skip-if-done", action="store_true", help="exit 0 if a run JSON exists")
    ap.add_argument("--hub-sync", action="store_true", help="push progress to the private HF repo")
    ap.add_argument("--sync-min", type=float, default=10.0, help="minutes between pushes")
    args = ap.parse_args()

    load_dotenv()  # OLLAMA_BASE_URL / HF_TOKEN from .env, if set
    system = load_systems()[args.system]
    if args.seed is not None:
        system = dataclasses.replace(
            system, id=f"{system.id}-s{args.seed}", options={**system.options, "seed": args.seed}
        )
    items = load_frozen(args.split, DATA, CONFIGS / "splits.lock.json")

    tag = system.id
    if args.limit:
        items = sorted(items, key=lambda it: hash_key("smoke", it["id"]))[: args.limit]
        tag = f"smoke-{system.id}"
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS / ("smoke" if args.limit else "runs")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    done = sorted(out_dir.glob(f"*_{tag}.json"))
    if args.skip_if_done and done:
        print(f"{tag}: already done ({done[-1].name}); skipping")
        return 0

    print(
        f"{system.id}: {system.model}, thinking {'on' if system.think else 'off'}, seed "
        f"{system.options.get('seed')}, on {args.split} ({len(items)} items), "
        f"{args.workers} worker(s) -> {out_dir}"
    )
    syncer, repo_id = None, None
    if args.hub_sync:
        repo_id = hub.runs_repo()
        ckpt = partial_path(tag, args.split)
        syncer = hub.PeriodicPush(ckpt, f"partial/{ckpt.name}", repo_id, args.sync_min * 60)
        syncer.start()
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
        print(f"{system.id}: {e}")
        return EXIT_STOPPED
    finally:
        if syncer:
            syncer.stop()  # final checkpoint push, also after errors or the time limit
    if repo_id:
        for p in (out_dir / f"{rec['run_id']}.json", out_dir / f"{rec['run_id']}.items.jsonl"):
            hub.push_file(p, f"results/{out_dir.name}/{p.name}", repo_id, f"run {rec['run_id']}")
        print(f"pushed {rec['run_id']} to https://huggingface.co/datasets/{repo_id}")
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

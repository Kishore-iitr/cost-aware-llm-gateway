"""Re-grade stored replies with the current grader. No model calls; replies are never changed.

    uv run scripts/regrade.py --check                       # every run in results/runs: report only
    uv run scripts/regrade.py                               # rewrite them
    uv run scripts/regrade.py results/pilot/<run_id>.json   # specific run files

For each run it rewrites pred / correct / method / grade_note in the per-item JSONL, recomputes
the metrics in the run JSON, and appends an entry to the run JSON's "regrades" list: date, git
sha of the grader, accuracy before and after, and every item whose verdict changed. Refuses to
write with uncommitted code changes, so the recorded sha is the grader that was used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llmrouter import CONFIGS, DATA, RESULTS, ROOT
from llmrouter.data import load_frozen, read_jsonl
from llmrouter.grade import grade_item
from llmrouter.label import summarize
from llmrouter.runlog import git_sha, utc_now, write_json, write_jsonl


def regrade(run_path: Path, write: bool, sha: str) -> tuple[int, int, list[dict]]:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    items_path = ROOT / run["per_item_file"]
    rows, original = read_jsonl(items_path), read_jsonl(items_path)
    lock = CONFIGS / "splits.lock.json"
    split_items = {it["id"]: it for it in load_frozen(run["dataset"]["split"], DATA, lock)}
    before = sum(r["correct"] for r in rows)
    changed = []
    for r in rows:
        if r.get("error"):
            continue  # no reply to grade
        g = grade_item(split_items[r["id"]], r["text"])
        new = {"pred": g.pred, "correct": bool(g.correct), "method": g.method, "grade_note": g.note}
        if new["correct"] != r["correct"]:
            changed.append(
                {
                    "id": r["id"],
                    "before": r["correct"],
                    "after": new["correct"],
                    "pred": g.pred,
                    "grade_note": g.note,
                }
            )
        r.update(new)
    after = sum(r["correct"] for r in rows)
    if write and rows != original:  # any verdict, prediction, rule or note changed
        run["metrics"].update(summarize(rows))
        run.setdefault("regrades", []).append(
            {
                "at": utc_now(),
                "git_sha": sha,
                "n_correct_before": before,
                "n_correct_after": after,
                "changed": changed,
            }
        )
        write_jsonl(items_path, rows)
        write_json(run_path, run)
    return before, after, changed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "runs", nargs="*", type=Path, help="run JSON files (default: results/runs/*.json)"
    )
    ap.add_argument("--check", action="store_true", help="report changes, write nothing")
    args = ap.parse_args()

    runs = args.runs or sorted((RESULTS / "runs").glob("*.json"))
    sha = git_sha(ROOT)
    if not args.check and sha.endswith("-dirty"):
        print(f"Refusing: uncommitted changes ({sha}). Commit the grader first, or use --check.")
        return 1
    for p in runs:
        before, after, changed = regrade(p, write=not args.check, sha=sha)
        print(f"{p.name}: correct {before} -> {after}, {len(changed)} verdicts changed")
        for c in changed:
            print(
                f"  {c['id']}: {c['before']} -> {c['after']} ({c['grade_note']}) pred={c['pred']!r}"
            )
    print("(check only: nothing written)" if args.check else f"grader git sha {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

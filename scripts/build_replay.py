"""M5: build the cache replay requests for a split -> data/replay/<split>_requests.jsonl.

    uv run scripts/build_replay.py --split val
    uv run scripts/build_replay.py --split test

Needs data/replay/paraphrases_<split>.jsonl (scripts/make_paraphrases.py, spot-checked).
Hard negatives and repeats are made here, deterministically (see src/llmrouter/replay.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from llmrouter import CONFIGS, DATA
from llmrouter.data import file_sha256, load_frozen
from llmrouter.replay import COUNTS, build_requests, hard_negatives, paraphrase_item


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    args = ap.parse_args()

    counts = COUNTS[args.split]
    items = load_frozen(args.split, DATA, CONFIGS / "splits.lock.json")
    by_id = {it["id"]: it for it in items}
    para_file = DATA / "replay" / f"paraphrases_{args.split}.jsonl"
    if not para_file.exists():
        print(f"{para_file} missing: run scripts/make_paraphrases.py --split {args.split} first")
        return 1
    rows = [json.loads(x) for x in para_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    paras = [paraphrase_item(by_id[r["variant_of"]], r["question"]) for r in rows]
    paras = paras[: counts["paraphrases"]]
    if len(paras) < counts["paraphrases"]:
        print(f"only {len(paras)}/{counts['paraphrases']} paraphrases; make the rest first")
        return 1
    negs = hard_negatives(items, counts["hard_negatives"])
    reqs = build_requests(items, paras, negs, counts["repeats"])

    out = DATA / "replay" / f"{args.split}_requests.jsonl"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(reqs):
            f.write(json.dumps({"req": i, **r}, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {out} ({len(reqs)} requests: {dict(Counter(r['type'] for r in reqs))})")
    print(
        f"paraphrases file sha256 {file_sha256(para_file)[:16]}, requests {file_sha256(out)[:16]}"
    )
    kinds = Counter(h["meta"]["hard_negative"] for h in negs)
    print(f"hard negatives: {dict(kinds)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

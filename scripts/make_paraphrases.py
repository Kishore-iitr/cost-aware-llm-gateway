"""M5: paraphrase replay questions locally with Qwen3-4B (tier qwen4b, thinking off). Free.

    uv run scripts/make_paraphrases.py --split val      # 60 paraphrases
    uv run scripts/make_paraphrases.py --split test     # 150 paraphrases

Writes data/replay/paraphrases_<split>.jsonl (resumable) and prints them for a spot check:
read them before building the replay; delete a bad line and re-run to replace it.
Only the question is rewritten (multiple-choice options stay as they are). A math paraphrase
must keep exactly the same numbers; a rewrite that fails a check is retried with seeds 1, 2,
then the next candidate item is used.
"""

from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

from llmrouter import CONFIGS, DATA
from llmrouter.clients.ollama import OllamaTier
from llmrouter.data import load_frozen
from llmrouter.replay import COUNTS, numbers_kept, paraphrase_candidates
from llmrouter.tiers import load_systems

PROMPT = """Rewrite the question below in different words. Keep every number, name, \
mathematical expression and condition exactly the same. Do not solve it, do not add hints, and \
do not add or remove information. Output only the rewritten question.

Question:
{question}"""


def check(item: dict, text: str | None) -> str | None:
    """Reason the rewrite is rejected, or None if it passes."""
    if not text or len(text.strip()) < 10:
        return "empty"
    t = text.strip()
    if t == item["question"].strip():
        return "unchanged"
    if "\\boxed" in t or "answer is" in t.lower():
        return "contains an answer"
    if item["kind"] == "math" and not numbers_kept(item["question"], t):
        return "numbers changed"
    if len(t) > 3 * len(item["question"]) + 200:
        return "too long"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--n", type=int, help="default: the replay count for the split")
    ap.add_argument("--tier", default="qwen4b")
    args = ap.parse_args()
    load_dotenv()

    n = args.n or COUNTS[args.split]["paraphrases"]
    tier = load_systems()[args.tier]
    client = OllamaTier(tier)
    items = load_frozen(args.split, DATA, CONFIGS / "splits.lock.json")
    out = DATA / "replay" / f"paraphrases_{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["variant_of"]] = r
    tried_bad = set()
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for it in paraphrase_candidates(items):
            if len(done) >= n:
                break
            if it["id"] in done or it["id"] in tried_bad:
                continue
            msgs = [{"role": "user", "content": PROMPT.format(question=it["question"].strip())}]
            for seed in (0, 1, 2):
                comp = client.complete(msgs, seed=seed)
                if comp.error:
                    print(f"{it['id']}: {comp.error}; stopping (re-run to resume)")
                    return 1
                reason = check(it, comp.text)
                if reason is None:
                    row = {
                        "variant_of": it["id"],
                        "source": it["source"],
                        "kind": it["kind"],
                        "question_original": it["question"],
                        "question": comp.text.strip(),
                        "seed": seed,
                        "tier": tier.to_dict(),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    done[it["id"]] = row
                    print(f"[{len(done)}/{n}] {it['id']} (seed {seed})")
                    break
                print(f"{it['id']} seed {seed}: rejected ({reason})")
            else:
                tried_bad.add(it["id"])
    print(f"\n{len(done)} paraphrases in {out}. Spot-check them:")
    for r in list(done.values())[:10]:
        print(f"\n--- {r['variant_of']}\nORIGINAL: {r['question_original'][:300]}")
        print(f"REWRITE:  {r['question'][:300]}")
    return 0 if len(done) >= n else 1


if __name__ == "__main__":
    sys.exit(main())

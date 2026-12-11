"""Cache traffic replay (M5): request streams with exact repeats, paraphrases and hard negatives.

Per split (test numbers from PROJECT.md; val is scaled to its 200 items):
    base           every item once                        test 500  val 200
    repeats        the same prompt again                  test 250  val 100
    paraphrases    same question in other words (Qwen3-4B) test 150  val  60
    hard negatives same problem, different answer          test 100  val  40
Each stream (1,000 requests on test) is replayed in 2 random orders, each from an empty cache.

Answer groups decide false hits: a base item, its repeats and its paraphrase share one group;
each hard negative is its own group. A cache hit served from another group is a false hit.

Hard negatives are made programmatically:
    multiple choice  the options are shuffled so the correct letter moves (gold known)
    math             one number in the question is changed (new gold unknown: a served answer
                     is counted as wrong, and the item is left out of accuracy)
"""

from __future__ import annotations

import re

import numpy as np

from .data import LETTERS, hash_key

COUNTS = {
    "test": {"repeats": 250, "paraphrases": 150, "hard_negatives": 100},
    "val": {"repeats": 100, "paraphrases": 60, "hard_negatives": 40},
}
ORDERINGS = (0, 1)

_INT = re.compile(r"(?<![\d.])\d+(?![\d])")
_ANY_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def pick(items: list[dict], n: int, salt: str) -> list[dict]:
    """n items in a fixed hash order (no randomness that depends on the run)."""
    return sorted(items, key=lambda it: hash_key(salt, it["id"]))[:n]


def shuffle_options(item: dict, seed: int = 0) -> dict:
    """Same question, options reordered so the correct letter changes."""
    opts = list(item["options"])
    g = LETTERS.index(item["gold"])
    rng = np.random.default_rng(int(hash_key(f"hn{seed}", item["id"])[:8], 16))
    while True:
        perm = [int(i) for i in rng.permutation(len(opts))]
        if perm.index(g) != g:
            break
    return {
        **item,
        "id": f"{item['id']}~hn",
        "options": [opts[i] for i in perm],
        "gold": LETTERS[perm.index(g)],
        "variant": "hard_negative",
        "variant_of": item["id"],
        "meta": {**(item.get("meta") or {}), "hard_negative": "options_shuffled", "perm": perm},
    }


def perturb_number(item: dict, seed: int = 0) -> dict | None:
    """Same problem with one integer changed (+1..+3). None if the question has no integer."""
    q = item["question"]
    found = [m for m in _INT.finditer(q) if int(m.group(0)) >= 1]
    if not found:
        return None
    rng = np.random.default_rng(int(hash_key(f"num{seed}", item["id"])[:8], 16))
    m = found[int(rng.integers(len(found)))]
    new = str(int(m.group(0)) + int(rng.integers(1, 4)))
    return {
        **item,
        "id": f"{item['id']}~hn",
        "question": q[: m.start()] + new + q[m.end() :],
        "gold": None,
        "variant": "hard_negative",
        "variant_of": item["id"],
        "meta": {
            **(item.get("meta") or {}),
            "hard_negative": "number_changed",
            "changed": [m.group(0), new, m.start()],
        },
    }


def hard_negatives(items: list[dict], n: int) -> list[dict]:
    out = []
    for it in pick(items, len(items), "hardneg"):
        v = shuffle_options(it) if it["kind"] == "mcq" else perturb_number(it)
        if v is not None:
            out.append(v)
        if len(out) == n:
            break
    return out


def paraphrase_candidates(items: list[dict]) -> list[dict]:
    """Items in the order make_paraphrases.py tries them (it stops at the target count)."""
    return pick(items, len(items), "paraphrase")


def paraphrase_item(item: dict, question: str) -> dict:
    return {
        **item,
        "id": f"{item['id']}~para",
        "question": question,
        "variant": "paraphrase",
        "variant_of": item["id"],
    }


def numbers_kept(original: str, rewritten: str) -> bool:
    """A paraphrase of a math problem must keep exactly the same numbers."""
    return sorted(_ANY_NUMBER.findall(original)) == sorted(_ANY_NUMBER.findall(rewritten))


def build_requests(
    items: list[dict], paraphrases: list[dict], negatives: list[dict], n_repeats: int
) -> list[dict]:
    """The unordered request list: [{"type", "group", "item"}]."""
    reqs = [{"type": "base", "group": it["id"], "item": it} for it in items]
    reqs += [
        {"type": "repeat", "group": it["id"], "item": it} for it in pick(items, n_repeats, "repeat")
    ]
    reqs += [{"type": "paraphrase", "group": p["variant_of"], "item": p} for p in paraphrases]
    reqs += [{"type": "hard_negative", "group": h["id"], "item": h} for h in negatives]
    return reqs


def ordering(requests: list[dict], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [requests[i] for i in rng.permutation(len(requests))]

"""Prompt pool (GSM8K + MATH-500 + MMLU-Pro), splits by source item id, and hashing.

Every item is one source item, so splitting items = splitting by source item id.
All sampling is hash-ordered (sha256 of seed + id), so it does not depend on library RNGs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

LETTERS = "ABCDEFGHIJ"


def hash_key(seed: int | str, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


# ---------------------------------------------------------------- source rows -> items


def gsm8k_gold(answer_field: str) -> str:
    """GSM8K solutions end with '#### <number>'."""
    m = re.search(r"####\s*(.+?)\s*$", answer_field.strip())
    if not m:
        raise ValueError(f"no #### answer in: {answer_field[-80:]!r}")
    return m.group(1).replace(",", "").strip()


def gsm8k_item(idx: int, row: dict) -> dict:
    return {
        "id": f"gsm8k-test-{idx:04d}",
        "source": "gsm8k",
        "kind": "math",
        "stratum": "all",
        "question": row["question"],
        "options": None,
        "gold": gsm8k_gold(row["answer"]),
        "meta": {"source_index": idx},
    }


def math500_item(row: dict) -> dict:
    uid = row["unique_id"]  # e.g. "test/precalculus/807.json"
    return {
        "id": "math500-" + uid.removesuffix(".json"),
        "source": "math500",
        "kind": "math",
        "stratum": f"L{row['level']}|{row['subject']}",
        "question": row["problem"],
        "options": None,
        "gold": row["answer"],
        "meta": {"unique_id": uid, "level": int(row["level"]), "subject": row["subject"]},
    }


def mmlu_pro_item(row: dict) -> dict:
    options = list(row["options"])
    letter = row["answer"]
    if LETTERS.index(letter) != int(row["answer_index"]) or int(row["answer_index"]) >= len(
        options
    ):
        raise ValueError(f"inconsistent answer in MMLU-Pro {row['question_id']}")
    return {
        "id": f"mmlupro-{row['question_id']}",
        "source": "mmlu_pro",
        "kind": "mcq",
        "stratum": row["category"],
        "question": row["question"],
        "options": options,
        "gold": letter,
        "meta": {
            "question_id": int(row["question_id"]),
            "category": row["category"],
            "src": row["src"],
        },
    }


# ---------------------------------------------------------------- sampling and splits


def sample_uniform(items: list[dict], n: int, seed: int) -> list[dict]:
    if n > len(items):
        raise ValueError(f"asked for {n} of {len(items)} items")
    return sorted(items, key=lambda it: hash_key(seed, it["id"]))[:n]


def sample_equal_per_stratum(items: list[dict], n: int, seed: int) -> list[dict]:
    """Equal share per stratum; the first (n mod k) strata in sorted order get one extra."""
    by = defaultdict(list)
    for it in items:
        by[it["stratum"]].append(it)
    strata = sorted(by)
    base, extra = divmod(n, len(strata))
    out = []
    for i, s in enumerate(strata):
        out += sample_uniform(by[s], base + (1 if i < extra else 0), seed)
    return out


def split_quotas(n: int, totals: dict[str, int]) -> dict[str, int]:
    """A source with n items gets round(n * share) of each split; train takes the rest."""
    grand = sum(totals.values())
    q = {k: round(n * v / grand) for k, v in totals.items() if k != "train"}
    q["train"] = n - sum(q.values())
    return q


def interleave_assign(n: int, quotas: dict[str, int]) -> list[str]:
    """Assign positions 0..n-1 to splits so every prefix is as close to proportional as possible.

    Applied to items sorted by (stratum, hash), this stratifies each split across strata.
    Ties go to the split listed first in `quotas`.
    """
    assert sum(quotas.values()) == n, (quotas, n)
    counts = dict.fromkeys(quotas, 0)
    out = []
    for i in range(n):
        best = max(quotas, key=lambda k: quotas[k] * (i + 1) / n - counts[k])
        counts[best] += 1
        out.append(best)
    assert counts == quotas
    return out


def make_splits(pool: list[dict], totals: dict[str, int], seed: int) -> dict[str, list[dict]]:
    order = ["test", "val", "train"]
    totals = {k: totals[k] for k in order}
    if sum(totals.values()) != len(pool):
        raise ValueError(f"split sizes {totals} != pool size {len(pool)}")
    out = {k: [] for k in order}
    by_source = defaultdict(list)
    for it in pool:
        by_source[it["source"]].append(it)
    for src in sorted(by_source):
        items = sorted(by_source[src], key=lambda it: (it["stratum"], hash_key(seed, it["id"])))
        quotas = split_quotas(len(items), totals)
        for it, split in zip(items, interleave_assign(len(items), quotas), strict=True):
            out[split].append(it)
    for k in out:
        out[k].sort(key=lambda it: it["id"])
    got = {k: len(v) for k, v in out.items()}
    if got != totals:
        raise ValueError(f"rounding gave {got}, wanted {totals}")
    return out


# ---------------------------------------------------------------- files and hashes


def canonical_line(item: dict) -> str:
    return json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def items_sha256(items: list[dict]) -> str:
    h = hashlib.sha256()
    for it in sorted(items, key=lambda it: it["id"]):
        h.update((canonical_line(it) + "\n").encode("utf-8"))
    return h.hexdigest()


def write_jsonl(path: Path, items: list[dict]) -> str:
    """Write items sorted by id in canonical form; return the file's sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(items, key=lambda it: it["id"])
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(canonical_line(it) + "\n")
    return file_sha256(path)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen(split: str, data_dir: Path, lock_path: Path) -> list[dict]:
    """Items of a frozen split ('train', 'val', 'test') or the whole 'pool', after checking
    their sha256 against the committed lock. Raises if the data does not match."""
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    names = ["train", "val", "test"] if split == "pool" else [split]
    items = []
    for name in names:
        part = read_jsonl(Path(data_dir) / "splits" / f"{name}.jsonl")
        if items_sha256(part) != lock["sha256"][name]:
            raise ValueError(f"data/splits/{name}.jsonl does not match the frozen lock")
        items += part
    items.sort(key=lambda it: it["id"])
    if split == "pool" and items_sha256(items) != lock["sha256"]["pool"]:
        raise ValueError("pool does not match the frozen lock")
    return items

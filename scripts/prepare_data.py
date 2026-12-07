"""Build the 1,500-prompt pool and freeze the 800/200/500 splits.

    uv run scripts/prepare_data.py            # build, write data/, write configs/splits.lock.json
    uv run scripts/prepare_data.py --check    # rebuild and verify against the committed lock

Outputs (data/ is gitignored; the lock with ids and hashes is committed):
    data/processed/pool.jsonl
    data/splits/{train,val,test}.jsonl
    configs/splits.lock.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from datasets import load_dataset

from llmrouter import CONFIGS, DATA, load_yaml
from llmrouter.data import (
    gsm8k_item,
    items_sha256,
    make_splits,
    math500_item,
    mmlu_pro_item,
    sample_equal_per_stratum,
    sample_uniform,
    write_jsonl,
)

LOCK = CONFIGS / "splits.lock.json"


def load_source(name: str, cfg: dict) -> list[dict]:
    kwargs = {"revision": cfg["revision"], "split": cfg["split"]}
    if cfg.get("config"):
        ds = load_dataset(cfg["repo"], cfg["config"], **kwargs)
    else:
        ds = load_dataset(cfg["repo"], **kwargs)
    if name == "gsm8k":
        return [gsm8k_item(i, row) for i, row in enumerate(ds)]
    if name == "math500":
        return [math500_item(row) for row in ds]
    if name == "mmlu_pro":
        return [mmlu_pro_item(row) for row in ds]
    raise ValueError(name)


def build(cfg: dict) -> tuple[list[dict], dict[str, list[dict]], dict]:
    seed = cfg["seed"]
    pool, source_sizes = [], {}
    for name, scfg in cfg["sources"].items():
        items = load_source(name, scfg)
        ids = [it["id"] for it in items]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate ids in {name}")
        source_sizes[name] = len(items)
        if name == "mmlu_pro":
            picked = sample_equal_per_stratum(items, scfg["n"], seed)
        else:
            picked = sample_uniform(items, scfg["n"], seed)
        pool += picked
    splits = make_splits(pool, cfg["splits"], seed)
    return pool, splits, source_sizes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify against the lock, write nothing")
    ap.add_argument(
        "--force", action="store_true", help="overwrite a lock with a different test set"
    )
    args = ap.parse_args()

    cfg = load_yaml("data.yaml")
    pool, splits, source_sizes = build(cfg)

    paths = {"pool": DATA / "processed" / "pool.jsonl"}
    paths.update({k: DATA / "splits" / f"{k}.jsonl" for k in splits})
    hashes = {"pool": items_sha256(pool)} | {k: items_sha256(v) for k, v in splits.items()}

    lock = {
        "description": "Prompt pool and frozen splits for 02-llm-router. "
        "Test is frozen: tune on val only.",
        "data_config": cfg,
        "source_sizes": source_sizes,
        "counts": {
            k: dict(sorted(Counter(it["source"] for it in v).items()))
            for k, v in {"pool": pool, **splits}.items()
        },
        "files": {k: str(p.relative_to(DATA.parent)).replace("\\", "/") for k, p in paths.items()},
        "sha256": hashes,
        "ids": {k: [it["id"] for it in v] for k, v in splits.items()},
    }

    if args.check:
        old = json.loads(LOCK.read_text(encoding="utf-8"))
        ok = old["sha256"] == hashes and old["ids"] == lock["ids"]
        print("lock matches" if ok else "LOCK MISMATCH")
        for k in hashes:
            print(f"  {k:5s} {hashes[k][:16]}  lock {old['sha256'].get(k, '')[:16]}")
        return 0 if ok else 1

    write_lock = True
    if LOCK.exists() and not args.force:
        old = json.loads(LOCK.read_text(encoding="utf-8"))
        if old["sha256"] != hashes or old["ids"] != lock["ids"]:
            print(
                "Refusing: the rebuilt pool/splits differ from the frozen lock "
                "(configs/splits.lock.json). Nothing was written. Use --force to re-freeze."
            )
            for k in hashes:
                print(f"  {k:5s} {hashes[k][:16]}  lock {old['sha256'].get(k, '')[:16]}")
            return 1
        write_lock = False  # data matches the lock: write the data files, keep the lock as is

    for k, p in paths.items():
        sha = write_jsonl(p, pool if k == "pool" else splits[k])
        assert sha == hashes[k], k
        print(
            f"wrote {p.relative_to(DATA.parent)}  n={len(pool if k == 'pool' else splits[k])}"
            f"  sha256={sha[:16]}"
        )
    if write_lock:
        LOCK.write_text(
            json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"wrote {LOCK.relative_to(CONFIGS.parent)}")
    else:
        print(f"matches {LOCK.relative_to(CONFIGS.parent)} (lock unchanged)")
    print(json.dumps(lock["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

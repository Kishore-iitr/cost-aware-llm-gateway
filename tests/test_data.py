"""Pool construction, splits and the frozen-split lock."""

import json
from collections import Counter

import pytest

from llmrouter import CONFIGS, DATA
from llmrouter.data import (
    file_sha256,
    gsm8k_gold,
    interleave_assign,
    items_sha256,
    load_frozen,
    make_splits,
    mmlu_pro_item,
    read_jsonl,
    sample_equal_per_stratum,
    split_quotas,
    write_jsonl,
)


def fake_pool():
    pool = []
    for i in range(400):
        pool.append({"id": f"gsm8k-test-{i:04d}", "source": "gsm8k", "stratum": "all"})
    for i in range(500):
        pool.append({"id": f"math500-{i}", "source": "math500", "stratum": f"L{i % 5 + 1}"})
    for i in range(600):
        pool.append({"id": f"mmlupro-{i}", "source": "mmlu_pro", "stratum": f"c{i % 14}"})
    return pool


def test_gsm8k_gold():
    assert gsm8k_gold("blah\n#### 1,234") == "1234"
    assert gsm8k_gold("x\n####-5") == "-5"
    with pytest.raises(ValueError):
        gsm8k_gold("no marker")


def test_mmlu_pro_item_checks_answer_index():
    row = {
        "question_id": 1,
        "question": "q",
        "options": ["a", "b", "c"],
        "answer": "B",
        "answer_index": 1,
        "category": "law",
        "src": "x",
    }
    assert mmlu_pro_item(row)["gold"] == "B"
    with pytest.raises(ValueError):
        mmlu_pro_item({**row, "answer_index": 2})


def test_split_quotas_and_interleave():
    q = split_quotas(400, {"test": 500, "val": 200, "train": 800})
    assert q == {"test": 133, "val": 53, "train": 214}
    order = interleave_assign(15, {"test": 5, "val": 2, "train": 8})
    assert Counter(order) == {"test": 5, "val": 2, "train": 8}
    # every prefix stays close to proportional (stratification property)
    for i in range(1, 16):
        assert abs(order[:i].count("test") - 5 * i / 15) < 1.0 + 1e-9


def test_make_splits_sizes_disjoint_deterministic():
    pool = fake_pool()
    a = make_splits(pool, {"train": 800, "val": 200, "test": 500}, seed=1)
    b = make_splits(list(reversed(pool)), {"train": 800, "val": 200, "test": 500}, seed=1)
    assert {k: len(v) for k, v in a.items()} == {"test": 500, "val": 200, "train": 800}
    ids = [it["id"] for v in a.values() for it in v]
    assert len(ids) == len(set(ids)) == 1500
    assert {k: [it["id"] for it in v] for k, v in a.items()} == {
        k: [it["id"] for it in v] for k, v in b.items()
    }  # input order does not matter
    test_src = Counter(it["source"] for it in a["test"])
    assert test_src == {"gsm8k": 133, "math500": 167, "mmlu_pro": 200}
    levels = Counter(it["stratum"] for it in a["test"] if it["source"] == "math500")
    assert max(levels.values()) - min(levels.values()) <= 1  # stratified


def test_sample_equal_per_stratum():
    pool = [it for it in fake_pool() if it["source"] == "mmlu_pro"]
    picked = sample_equal_per_stratum(pool, 100, seed=3)
    counts = Counter(it["stratum"] for it in picked)
    assert len(picked) == 100 and set(counts.values()) <= {7, 8}


def test_load_frozen_checks_hashes(tmp_path):
    split_items = make_splits(fake_pool(), {"train": 800, "val": 200, "test": 500}, seed=1)
    for name, items in split_items.items():
        write_jsonl(tmp_path / "splits" / f"{name}.jsonl", items)
    pool = [it for v in split_items.values() for it in v]
    lock = {"sha256": {k: items_sha256(v) for k, v in split_items.items()}}
    lock["sha256"]["pool"] = items_sha256(pool)
    (tmp_path / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
    assert len(load_frozen("pool", tmp_path, tmp_path / "lock.json")) == 1500
    assert len(load_frozen("test", tmp_path, tmp_path / "lock.json")) == 500
    tampered = split_items["val"][:-1] + [{**split_items["val"][-1], "gold": "changed"}]
    write_jsonl(tmp_path / "splits" / "val.jsonl", tampered)
    with pytest.raises(ValueError):
        load_frozen("val", tmp_path, tmp_path / "lock.json")
    with pytest.raises(ValueError):
        load_frozen("pool", tmp_path, tmp_path / "lock.json")


LOCK = CONFIGS / "splits.lock.json"


@pytest.mark.skipif(not LOCK.exists(), reason="no split lock yet")
def test_lock_is_consistent():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    assert {k: len(v) for k, v in lock["ids"].items()} == {"train": 800, "val": 200, "test": 500}
    all_ids = [i for v in lock["ids"].values() for i in v]
    assert len(set(all_ids)) == 1500  # no item in two splits


@pytest.mark.skipif(not (DATA / "splits" / "test.jsonl").exists(), reason="data not built")
def test_frozen_files_match_lock():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        path = DATA / "splits" / f"{split}.jsonl"
        assert file_sha256(path) == lock["sha256"][split], f"{split} changed since freezing"
        items = read_jsonl(path)
        assert items_sha256(items) == lock["sha256"][split]
        assert [it["id"] for it in items] == lock["ids"][split]

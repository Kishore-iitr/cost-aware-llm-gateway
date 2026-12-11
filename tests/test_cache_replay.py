"""Semantic cache rules, replay construction (hard negatives, groups), report helpers, hub sync."""

import numpy as np

from llmrouter import hub
from llmrouter.cache import SemanticCache, simulate
from llmrouter.data import LETTERS
from llmrouter.replay import (
    build_requests,
    hard_negatives,
    numbers_kept,
    ordering,
    paraphrase_item,
    perturb_number,
    shuffle_options,
)
from llmrouter.report import bullet_template, fill, missing


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- cache


def test_cache_exact_then_semantic(tmp_path):
    c = SemanticCache(tmp_path / "c.sqlite", dim=2, tau=0.95)
    assert c.lookup("q1", unit([1, 0])) is None
    c.store("q1", unit([1, 0]), {"answer": 1})
    assert c.lookup("q1", unit([0, 1]))[2] == "exact"  # same text: exact, whatever the vector
    hit = c.lookup("q1 reworded", unit([1, 0.1]))
    assert hit is not None and hit[2] == "semantic" and hit[0] == {"answer": 1}
    assert c.lookup("other", unit([1, 1])) is None  # cosine 0.707 < tau
    c.close()
    again = SemanticCache(tmp_path / "c.sqlite", dim=2, tau=0.95)  # persisted
    assert len(again) == 1 and again.lookup("q1", unit([0, 1]))[0] == {"answer": 1}


def test_cache_tau_none_is_exact_only():
    c = SemanticCache(None, dim=2, tau=None)
    c.store("q1", unit([1, 0]), {"a": 1})
    assert c.lookup("q1 again", unit([1, 0])) is None
    assert c.lookup("q1", unit([1, 0])) is not None


def test_simulate_counts_false_hits_by_group():
    prompts = ["a", "a", "a'", "a~hn", "b"]
    embs = np.stack([unit([1, 0]), unit([1, 0]), unit([1, 0.05]), unit([1, 0.02]), unit([0, 1])])
    groups = ["A", "A", "A", "HN", "B"]
    s = simulate(prompts, embs, groups, tau=0.99)
    assert [o["hit"] for o in s["outcome"]] == [False, True, True, True, False]
    assert s["exact_hits"] == 1 and s["semantic_hits"] == 2
    assert s["false_hit_rate"] == 1 / 5  # the hard negative hit a's entry
    exact_only = simulate(prompts, embs, groups, tau=None)
    assert exact_only["hit_rate"] == 1 / 5 and exact_only["false_hit_rate"] == 0


# ---------------------------------------------------------------- replay


MCQ = {
    "id": "mmlupro-1",
    "kind": "mcq",
    "source": "mmlu_pro",
    "question": "Pick one",
    "options": ["w", "x", "y", "z"],
    "gold": "C",
    "meta": {},
}
MATH = {
    "id": "gsm8k-test-0001",
    "kind": "math",
    "source": "gsm8k",
    "question": "Tom has 3 apples and buys 12 more. How many?",
    "gold": "15",
    "meta": {},
}


def test_shuffle_options_moves_gold_and_keeps_answer_text():
    hn = shuffle_options(MCQ)
    assert hn["gold"] != MCQ["gold"]
    assert hn["options"][LETTERS.index(hn["gold"])] == "y"
    assert sorted(hn["options"]) == sorted(MCQ["options"])
    assert hn["id"] == "mmlupro-1~hn" and hn["variant_of"] == "mmlupro-1"
    assert shuffle_options(MCQ) == hn  # deterministic


def test_perturb_number_changes_one_number():
    hn = perturb_number(MATH)
    assert hn["gold"] is None and hn["question"] != MATH["question"]
    old, new, _ = hn["meta"]["changed"]
    assert int(new) - int(old) in (1, 2, 3)
    assert perturb_number({**MATH, "question": "No numbers here"}) is None


def test_requests_and_groups():
    items = [MCQ, MATH]
    para = paraphrase_item(MATH, "Tom holds 3 apples, then gets 12 more. Total?")
    negs = hard_negatives(items, 2)
    reqs = build_requests(items, [para], negs, n_repeats=1)
    types = [r["type"] for r in reqs]
    assert types.count("base") == 2 and types.count("repeat") == 1
    groups = {r["type"]: r["group"] for r in reqs if r["item"]["id"].startswith("gsm8k")}
    assert groups["paraphrase"] == "gsm8k-test-0001"
    assert all(r["group"] == r["item"]["id"] for r in reqs if r["type"] == "hard_negative")
    o0, o1 = ordering(reqs, 0), ordering(reqs, 1)
    assert sorted(map(id, o0)) == sorted(map(id, reqs)) and o0 == ordering(reqs, 0)
    assert len(o1) == len(reqs)


def test_numbers_kept():
    assert numbers_kept("3 apples and 12 pears", "12 pears plus 3 apples")
    assert not numbers_kept("3 apples and 12 pears", "3 apples and 13 pears")


# ---------------------------------------------------------------- report helpers


def test_bullets_fill_only_known_values():
    md = "# X\n\n## Resume bullets (filled in)\n\n- A {a}% and {b} pts.\n- C {c}.\n\n## Next\n- no"
    t = bullet_template(md)
    assert t == ["- A {a}% and {b} pts.", "- C {c}."]
    out = [fill(x, {"a": "71.2", "b": None}) for x in t]
    assert out[0] == "- A 71.2% and {b} pts."
    assert missing(" ".join(out)) == ["b", "c"]


# ---------------------------------------------------------------- hub sync


def test_periodic_push_pushes_on_stop_and_survives_errors(monkeypatch, tmp_path):
    calls = []

    def fake_push(local, path_in_repo, repo_id, message="sync"):
        calls.append(path_in_repo)
        if len(calls) == 1:
            raise RuntimeError("network down")

    monkeypatch.setattr(hub, "push_file", fake_push)
    f = tmp_path / "x.jsonl"
    f.write_text("{}\n")
    p = hub.PeriodicPush(f, "partial/x.jsonl", "me/repo", every_s=3600).start()
    p._push()  # a failed push is printed, not raised
    p.stop()  # final push
    assert calls == ["partial/x.jsonl", "partial/x.jsonl"]

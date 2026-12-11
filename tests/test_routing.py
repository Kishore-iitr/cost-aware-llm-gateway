"""Cost model, decision rule, quality mapping, evaluation maths, answer keys (no models)."""

import numpy as np
import pytest

from llmrouter.consistency import agree, answer_key, infer_kind
from llmrouter.cost import base_tier, gpu_seconds, row_gpu_seconds
from llmrouter.evaluate import (
    auroc,
    bootstrap_ci,
    brier,
    cost_matched_mixture,
    escalation_stats,
    oracle,
    paired_bootstrap,
    pick_operating_point,
    sweep,
    system_metrics,
    take,
    upper_hull,
)
from llmrouter.prompts import render
from llmrouter.router import RouterModel, choose, interp_lambda, lambda_grid, quality_table

# ---------------------------------------------------------------- cost


def test_gpu_seconds():
    rates = {"prefill_s_per_token": 0.001, "decode_s_per_token": 0.02}
    assert gpu_seconds(rates, 100, 50) == pytest.approx(0.1 + 1.0)
    assert gpu_seconds(rates, None, None) == 0.0
    row = {"usage": {"input_tokens": 10, "output_tokens": 5}}
    assert row_gpu_seconds(row, rates) == pytest.approx(0.01 + 0.1)


def test_base_tier():
    assert base_tier("qwen4b-s1") == "qwen4b"
    assert base_tier("qwen1.7b-s2") == "qwen1.7b"
    assert base_tier("qwen4b-think") == "qwen4b-think"
    assert base_tier("qwen4b") == "qwen4b"


# ---------------------------------------------------------------- decision rule


def test_choose_lambda_moves_to_cheaper_tiers():
    P = np.array([[0.5, 0.6, 0.7, 0.9]])
    costs = np.array([1.0, 2.0, 10.0, 30.0])
    assert choose(P, costs, 0.0)[0] == 3
    assert choose(P, costs, 1.0)[0] == 0
    # 0.9 - 30 l vs 0.7 - 10 l: equal at l = 0.01 -> just above picks the cheaper
    assert choose(P, costs, 0.0101)[0] == 2


def test_choose_ties_go_to_cheaper():
    P = np.array([[0.8, 0.8]])
    assert choose(P, np.array([5.0, 1.0]), 0.0)[0] == 1
    assert choose(P, np.array([1.0, 5.0]), 0.0)[0] == 0


def test_lambda_grid_starts_at_zero_and_increases():
    g = lambda_grid()
    assert g[0] == 0 and np.all(np.diff(g) > 0)


def test_quality_table_monotone_and_ends():
    lams = np.array([0.0, 0.1, 0.2, 0.3])
    costs = np.array([10.0, 6.0, 3.0, 1.0])
    t = quality_table(lams, costs, n=5)
    assert t[0] == [0.0, 0.3]  # q = 0 -> cheapest point
    assert t[-1] == [1.0, 0.0]  # q = 1 -> lambda 0
    assert all(a[1] >= b[1] for a, b in zip(t, t[1:], strict=False))
    assert interp_lambda(t, 2.0) == 0.0 and interp_lambda(t, -1) == 0.3


def test_router_json_roundtrip(tmp_path):
    m = RouterModel(
        ["a", "b"],
        np.zeros(3),
        np.ones(3),
        np.array([[1.0, 0, 0], [0, 1.0, 0]]),
        np.array([0.0, 0.5]),
        np.array([1.0, 3.0]),
        lambda_op=0.05,
        quality_table=[[0.0, 0.2], [1.0, 0.0]],
        meta={"x": 1},
    )
    m.save(tmp_path / "r.json")
    m2 = RouterModel.load(tmp_path / "r.json")
    X = np.array([[0.3, -0.2, 9.0]])
    assert np.allclose(m.proba(X), m2.proba(X))
    assert m2.lam_for_quality(None) == 0.05
    assert m2.lam_for_quality(0.0) == pytest.approx(0.2)
    assert m2.decision_costs(escalation=True).tolist() == [1.0, 3.0]  # no R+E costs: fallback


def test_fit_weights_learns_a_separable_tier():
    pytest.importorskip("sklearn")
    from llmrouter.router import fit_weights, select_C

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    Y = np.stack([X[:, 0] > 0, np.ones(200, bool)], axis=1)  # tier 2: always correct
    C, scores = select_C(X[:150], Y[:150], X[150:], Y[150:], grid=(0.1, 1.0))
    mean, scale, W, b = fit_weights(X, Y, C)
    m = RouterModel(["a", "b"], mean, scale, W, b, np.array([1.0, 2.0]))
    P = m.proba(X)
    assert auroc(Y[:, 0], P[:, 0]) > 0.95
    assert np.allclose(P[:, 1], P[0, 1]) and P[0, 1] > 0.99  # constant probability
    assert set(scores) == {"0.1", "1.0"}


# ---------------------------------------------------------------- evaluation maths


def test_auroc_and_brier():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert auroc([1, 1], [0.1, 0.2]) is None
    assert brier([1, 0], [1.0, 0.0]) == 0.0 and brier([1, 0], [0.0, 1.0]) == 1.0


def test_bootstrap_ci_contains_mean_and_paired_diff():
    x = np.r_[np.ones(60), np.zeros(40)]
    lo, hi = bootstrap_ci(x)
    assert lo < 0.6 < hi
    d = paired_bootstrap(np.ones(100), x)
    assert d["diff"] == pytest.approx(0.4) and d["ci_low"] > 0 and d["p_value"] < 0.05
    same = paired_bootstrap(x, x)
    assert same["diff"] == 0 and same["p_value"] == 1.0


def test_oracle_picks_cheapest_correct_else_cheapest():
    correct = np.array([[False, True, True], [False, False, False], [True, True, True]])
    cost = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 9.0], [7.0, 1.0, 2.0]])
    assert oracle(correct, cost).tolist() == [2, 1, 1]


def test_upper_hull_and_cost_matched_mixture():
    costs = [1.0, 2.0, 3.0, 10.0]
    accs = [0.5, 0.55, 0.8, 0.9]  # (2, 0.55) lies below the segment (1, .5) -> (3, .8)
    assert upper_hull(costs, accs) == [0, 2, 3]
    w = cost_matched_mixture(costs, accs, 2.0)
    assert w.tolist() == pytest.approx([0.5, 0.0, 0.5, 0.0])
    assert np.dot(w, costs) == pytest.approx(2.0)
    assert cost_matched_mixture(costs, accs, 0.5).tolist() == [1, 0, 0, 0]
    assert cost_matched_mixture(costs, accs, 99).tolist() == [0, 0, 0, 1]


def test_sweep_and_operating_point():
    P = np.array([[0.9, 0.95], [0.2, 0.9]])
    correct = np.array([[True, True], [False, True]])
    cost = np.array([[1.0, 10.0], [1.0, 10.0]])
    curve = sweep(P, np.array([1.0, 10.0]), correct, cost, [0.0, 0.05, 10.0])
    assert [p["accuracy"] for p in curve] == [1.0, 1.0, 0.5]
    assert [p["gpu_s_mean"] for p in curve] == [10.0, 5.5, 1.0]
    op, reached = pick_operating_point(curve, 1.0)
    assert reached and op["lambda"] == 0.05
    op, reached = pick_operating_point(curve, 1.1)
    assert not reached and op["accuracy"] == 1.0 and op["gpu_s_mean"] == 5.5


def test_escalation_stats():
    tiers = ["off", "think"]
    think = {"off": False, "think": True}
    choice = np.array([0, 0, 0, 1])
    correct = np.array([[True, True], [False, True], [False, True], [True, True]])
    escalated = np.array([[False, False], [True, False], [True, False], [False, False]])
    s = escalation_stats(choice, tiers, think, correct, escalated)
    assert s["n_thinking_off"] == 3 and s["precision"] == 1.0 and s["recall"] == 1.0
    assert take(correct, choice).tolist() == [True, False, False, True]


def test_system_metrics_mix_by_source():
    items = [{"source": "a"}, {"source": "a"}, {"source": "b"}]
    m = system_metrics(items, [1, 0, 1], [1.0, 2.0, 3.0], np.array([0, 1, 1]), ["x", "y"])
    assert m["accuracy"] == pytest.approx(2 / 3) and m["gpu_s_per_1k"] == pytest.approx(2000)
    assert m["tier_mix"] == {"x": pytest.approx(1 / 3), "y": pytest.approx(2 / 3)}
    assert m["tier_mix_by_source"]["a"] == {"x": 0.5, "y": 0.5}
    assert m["n_by_source"] == {"a": 2, "b": 1}


# ---------------------------------------------------------------- answer keys (escalation)


def test_infer_kind_from_rendered_prompts():
    mcq = {"kind": "mcq", "question": "Q?", "options": ["x", "y", "z"]}
    math = {"kind": "math", "question": "What is 1+1?"}
    assert infer_kind(render(mcq)) == ("mcq", 3)
    assert infer_kind(render(math)) == ("math", 0)


@pytest.mark.parametrize(
    "a, b",
    [
        ("so \\boxed{70000}", "\\boxed{70,000}"),
        ("\\boxed{\\frac{1}{2}}", "\\boxed{\\dfrac{1}{2}}"),
        ("\\boxed{0.5}", "\\boxed{0.50}"),
        ("\\boxed{30^\\circ}", "\\boxed{30}"),
        ("\\boxed{ x + 1 }", "\\boxed{x+1}"),
        ("\\boxed{\\text{(B)}}", "\\boxed{(B)}"),
    ],
)
def test_math_keys_equal(a, b):
    assert answer_key(a, "math") == answer_key(b, "math") is not None


def test_math_keys_differ_and_missing():
    assert answer_key("\\boxed{12}", "math") != answer_key("\\boxed{13}", "math")
    assert answer_key("no answer here", "math") is None


def test_mcq_keys_and_agree():
    k = [answer_key(t, "mcq", 4) for t in ("The answer is (B)", "Answer: B", "\\boxed{B}")]
    assert k == ["B", "B", "B"] and agree(k)
    assert not agree(["B", "C", "B"])
    assert not agree(["B", None, "B"])
    assert not agree([])

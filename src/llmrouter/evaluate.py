"""Evaluation maths for routing: curves, operating points, oracle, cost-matched random routing,
escalation effects, classifier quality and bootstrap confidence intervals.

Everything works on aligned arrays over the same items:
    correct (n_items, n_tiers) bool, cost (n_items, n_tiers) GPU-seconds, P (n_items, n_tiers).
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .consistency import agree, answer_key
from .router import choose

# ---------------------------------------------------------------- statistics


def bootstrap_ci(x, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of the mean."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a, b, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean of a - b over the same items, with a percentile CI and a two-sided p-value."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    p = 2 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0)))
    return {
        "diff": float(d.mean()),
        "ci_low": float(np.quantile(means, alpha / 2)),
        "ci_high": float(np.quantile(means, 1 - alpha / 2)),
        "p_value": min(p, 1.0),
        "n": int(len(d)),
    }


def auroc(y, s) -> float | None:
    """Area under the ROC curve (Mann-Whitney, ties averaged). None if y has one class."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


# ---------------------------------------------------------------- routing outcomes


def take(M: np.ndarray, choice: np.ndarray) -> np.ndarray:
    """M[i, choice[i]] for every item."""
    return M[np.arange(len(choice)), choice]


def sweep(P, dec_costs, correct, cost, lams) -> list[dict]:
    """The router's curve: accuracy and mean actual GPU-seconds for every lambda."""
    out = []
    K = correct.shape[1]
    for lam in lams:
        ch = choose(P, dec_costs, float(lam))
        out.append(
            {
                "lambda": float(lam),
                "accuracy": float(take(correct, ch).mean()),
                "gpu_s_mean": float(take(cost, ch).mean()),
                "mix": (np.bincount(ch, minlength=K) / len(ch)).tolist(),
            }
        )
    return out


def pick_operating_point(curve: list[dict], target_acc: float) -> tuple[dict, bool]:
    """Cheapest point with accuracy >= target (ties: higher accuracy). If none reaches the
    target, the most accurate point (ties: cheaper). Returns (point, reached)."""
    ok = [p for p in curve if p["accuracy"] >= target_acc - 1e-12]
    if ok:
        return min(ok, key=lambda p: (p["gpu_s_mean"], -p["accuracy"])), True
    return max(curve, key=lambda p: (p["accuracy"], -p["gpu_s_mean"])), False


def oracle(correct: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Per item: the cheapest tier that is correct; if none is, the cheapest tier."""
    masked = np.where(correct, cost, np.inf)
    ch = np.argmin(masked, axis=1)
    none = ~correct.any(axis=1)
    ch[none] = np.argmin(cost[none], axis=1)
    return ch


def upper_hull(costs, accs) -> list[int]:
    """Indices of the points on the upper-left concave frontier of (cost, accuracy), by cost."""
    pts = sorted(range(len(costs)), key=lambda i: (costs[i], -accs[i]))
    pareto = []
    for i in pts:
        if not pareto or accs[i] > accs[pareto[-1]]:
            pareto.append(i)
    hull: list[int] = []
    for i in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # drop b if it lies on or below the segment a -> i
            cross = (costs[b] - costs[a]) * (accs[i] - accs[a]) - (accs[b] - accs[a]) * (
                costs[i] - costs[a]
            )
            if cross >= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def cost_matched_mixture(costs, accs, target_cost: float) -> np.ndarray:
    """Weights of a random router over tiers whose expected cost equals `target_cost`: a mix of
    the two neighbouring tiers on the upper hull (the most accurate random mix at that cost)."""
    costs, accs = np.asarray(costs, dtype=float), np.asarray(accs, dtype=float)
    w = np.zeros(len(costs))
    hull = upper_hull(costs, accs)
    if target_cost <= costs[hull[0]]:
        w[hull[0]] = 1.0
        return w
    if target_cost >= costs[hull[-1]]:
        w[hull[-1]] = 1.0
        return w
    for i, j in zip(hull, hull[1:], strict=False):
        if costs[i] <= target_cost <= costs[j]:
            t = (target_cost - costs[i]) / (costs[j] - costs[i])
            w[i], w[j] = 1 - t, t
            return w
    raise AssertionError("unreachable")


# ---------------------------------------------------------------- escalation (R+E)


def sample_systems(tier: str, n: int = 3) -> list[str]:
    """Labeled systems of a tier's n samples: seed 0 is the tier run itself."""
    return [tier] + [f"{tier}-s{s}" for s in range(1, n)]


def escalation_matrices(labels, items, tiers, think, top, rates, correct, cost, n_samples=3):
    """Correctness and cost of each tier *with* the 3-sample check, per item.

    A thinking-off tier's answer is its seed-0 reply when its n samples agree, else the top
    tier's reply; its cost is all n samples, plus the top tier's reply when they disagree.
    Thinking tiers are unchanged. Returns (eff_correct, eff_cost, escalated) arrays."""
    ids = [it["id"] for it in items]
    k_top = tiers.index(top)
    eff_correct, eff_cost = correct.copy(), cost.copy()
    escalated = np.zeros(correct.shape, dtype=bool)
    for k, t in enumerate(tiers):
        if think[t]:
            continue
        systems = sample_systems(t, n_samples)
        esc = np.array(
            [
                not agree(
                    [
                        answer_key(
                            labels.row(s, it["id"])["text"],
                            it["kind"],
                            len(it["options"] or []),
                        )
                        for s in systems
                    ]
                )
                for it in items
            ]
        )
        sample_cost = labels.gpu_seconds(systems, ids, rates).sum(axis=1)
        eff_correct[:, k] = np.where(esc, correct[:, k_top], correct[:, k])
        eff_cost[:, k] = sample_cost + esc * cost[:, k_top]
        escalated[:, k] = esc
    return eff_correct, eff_cost, escalated


def escalation_stats(choice, tiers, think, correct, escalated) -> dict:
    """Precision/recall of the check on the requests routed to thinking-off tiers.
    precision = share of escalated answers whose seed-0 answer was wrong;
    recall = share of wrong seed-0 answers that were escalated."""
    off = np.array([not think[tiers[c]] for c in choice])
    if not off.any():
        return {"n_thinking_off": 0}
    seed0_ok = take(correct, choice)[off]
    esc = take(escalated, choice)[off]
    wrong = ~seed0_ok
    return {
        "n_thinking_off": int(off.sum()),
        "escalation_rate": float(esc.mean()),
        "precision": float((esc & wrong).sum() / esc.sum()) if esc.any() else None,
        "recall": float((esc & wrong).sum() / wrong.sum()) if wrong.any() else None,
        "n_escalated": int(esc.sum()),
        "n_seed0_wrong": int(wrong.sum()),
    }


# ---------------------------------------------------------------- per-system summaries


def system_metrics(items, correct_vec, cost_vec, choice=None, tiers=None) -> dict:
    """Accuracy and GPU-seconds per 1k requests (overall, per source, with bootstrap CIs),
    plus the tier mix when the system chooses tiers."""
    sources = np.array([it["source"] for it in items])
    correct_vec = np.asarray(correct_vec, dtype=float)
    cost_vec = np.asarray(cost_vec, dtype=float)
    lo, hi = bootstrap_ci(correct_vec)
    clo, chi = bootstrap_ci(cost_vec * 1000)
    m = {
        "n": len(items),
        "accuracy": float(correct_vec.mean()),
        "accuracy_ci95": [lo, hi],
        "gpu_s_per_1k": float(cost_vec.mean() * 1000),
        "gpu_s_per_1k_ci95": [clo, chi],
        "accuracy_by_source": {},
        "gpu_s_per_1k_by_source": {},
        "n_by_source": {},
    }
    for s in sorted(set(sources)):
        mask = sources == s
        m["accuracy_by_source"][s] = float(correct_vec[mask].mean())
        m["gpu_s_per_1k_by_source"][s] = float(cost_vec[mask].mean() * 1000)
        m["n_by_source"][s] = int(mask.sum())
    if choice is not None and tiers is not None:
        names = [tiers[c] for c in choice]
        m["tier_mix"] = {t: names.count(t) / len(names) for t in tiers}
        m["tier_mix_by_source"] = {
            s: {
                t: c / int((sources == s).sum())
                for t, c in Counter(
                    n for n, src in zip(names, sources, strict=True) if src == s
                ).most_common()
            }
            for s in sorted(set(sources))
        }
    return m

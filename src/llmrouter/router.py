"""The learned router: one logistic regression per tier, p_k = P(tier k answers correctly).

Decision rule: choose the tier k that maximizes  p_k - lambda * cost_k,  where cost_k is the
tier's expected GPU-seconds per request (mean over the train split) and lambda trades accuracy
for compute. lambda = 0 picks the most likely correct tier; a large lambda picks the cheapest.
The x-quality knob (0-1) maps to lambda through a table fitted on val.

The trained router is plain JSON (weights, feature scaling, costs, lambda, quality table): no
pickle, and inference needs only numpy. Training uses scikit-learn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def lambda_grid() -> np.ndarray:
    """0 plus a log grid in accuracy per GPU-second (tier costs span ~1-100+ s)."""
    return np.concatenate([[0.0], np.logspace(-6, 2, 161)])


def choose(P: np.ndarray, costs: np.ndarray, lam: float) -> np.ndarray:
    """Index of the chosen tier per row. Exact ties go to the cheaper tier."""
    order = np.argsort(costs, kind="stable")  # cheapest first; argmax keeps the first max
    score = P[:, order] - lam * np.asarray(costs)[order][None, :]
    return order[np.argmax(score, axis=1)]


def interp_lambda(table: list[list[float]], q: float) -> float:
    """lambda for quality q from a [[q, lambda], ...] table (q ascending), linear between rows."""
    qs = np.array([r[0] for r in table], dtype=float)
    lams = np.array([r[1] for r in table], dtype=float)
    return float(np.interp(min(max(q, 0.0), 1.0), qs, lams))


def quality_table(lams: np.ndarray, costs: np.ndarray, n: int = 21) -> list[list[float]]:
    """Map quality q in [0, 1] to lambda so that cost moves evenly from the cheapest point of the
    curve (q = 0) to the most expensive one (q = 1). `costs` = mean cost per lambda (on val)."""
    lams, costs = np.asarray(lams, dtype=float), np.asarray(costs, dtype=float)
    c_lo, c_hi = float(costs.min()), float(costs[0])  # lams[0] = 0 -> most expensive choice
    table = []
    for q in np.linspace(0.0, 1.0, n):
        target = c_lo + q * (c_hi - c_lo)
        ok = np.nonzero(costs <= target + 1e-12)[0]
        table.append([float(q), float(lams[ok[0]] if len(ok) else lams[-1])])
    # lambda must not increase with quality
    for i in range(len(table) - 2, -1, -1):
        table[i][1] = max(table[i][1], table[i + 1][1])
    return table


@dataclass
class RouterModel:
    tiers: list[str]
    mean: np.ndarray
    scale: np.ndarray
    W: np.ndarray  # (n_tiers, n_features)
    b: np.ndarray  # (n_tiers,)
    costs: np.ndarray  # expected GPU-seconds per request per tier (train mean)
    lambda_op: float = 0.0
    quality_table: list = field(default_factory=list)
    # R+E: thinking-off tiers cost 3 samples (+ qwen4b-think when they disagree)
    costs_escalation: np.ndarray | None = None
    lambda_op_escalation: float | None = None
    quality_table_escalation: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def proba(self, X: np.ndarray) -> np.ndarray:
        Z = ((np.asarray(X, dtype=float) - self.mean) / self.scale) @ self.W.T + self.b
        return 1.0 / (1.0 + np.exp(-Z))

    def decision_costs(self, escalation: bool = False) -> np.ndarray:
        if escalation and self.costs_escalation is not None:
            return self.costs_escalation
        return self.costs

    def lam_for_quality(self, q: float | None, escalation: bool = False) -> float:
        if escalation and self.costs_escalation is not None:
            table, op = self.quality_table_escalation, self.lambda_op_escalation
        else:
            table, op = self.quality_table, self.lambda_op
        if q is None or not table:
            return float(op or 0.0)
        return interp_lambda(table, q)

    def route(self, X: np.ndarray, lam: float, escalation: bool = False) -> np.ndarray:
        return choose(self.proba(X), self.decision_costs(escalation), lam)

    def to_dict(self) -> dict:
        def arr(a):
            return None if a is None else np.asarray(a, dtype=float).tolist()

        return {
            "tiers": self.tiers,
            "mean": arr(self.mean),
            "scale": arr(self.scale),
            "W": arr(self.W),
            "b": arr(self.b),
            "costs": arr(self.costs),
            "lambda_op": self.lambda_op,
            "quality_table": self.quality_table,
            "costs_escalation": arr(self.costs_escalation),
            "lambda_op_escalation": self.lambda_op_escalation,
            "quality_table_escalation": self.quality_table_escalation,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> RouterModel:
        def arr(a):
            return None if a is None else np.asarray(a, dtype=float)

        return cls(
            tiers=list(d["tiers"]),
            mean=arr(d["mean"]),
            scale=arr(d["scale"]),
            W=arr(d["W"]),
            b=arr(d["b"]),
            costs=arr(d["costs"]),
            lambda_op=float(d.get("lambda_op") or 0.0),
            quality_table=d.get("quality_table") or [],
            costs_escalation=arr(d.get("costs_escalation")),
            lambda_op_escalation=d.get("lambda_op_escalation"),
            quality_table_escalation=d.get("quality_table_escalation") or [],
            meta=d.get("meta") or {},
        )

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8", newline="\n"
        )

    @classmethod
    def load(cls, path: Path) -> RouterModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------- training (scikit-learn)


def _scaling(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return mean, scale


def fit_weights(X: np.ndarray, Y: np.ndarray, C: float, seed: int = 0):
    """Per-tier logistic regressions on standardized features. Y: (n, n_tiers) bool.
    A tier whose train labels are all one class gets a constant probability."""
    from sklearn.linear_model import LogisticRegression

    mean, scale = _scaling(X)
    Xs = (X - mean) / scale
    W = np.zeros((Y.shape[1], X.shape[1]))
    b = np.zeros(Y.shape[1])
    for k in range(Y.shape[1]):
        y = Y[:, k].astype(int)
        if y.min() == y.max():
            p = np.clip(y.mean(), 1e-3, 1 - 1e-3)
            b[k] = np.log(p / (1 - p))
            continue
        # sklearn >= 1.10 takes alpha = 1/C
        clf = LogisticRegression(alpha=1.0 / C, max_iter=5000, random_state=seed)
        clf.fit(Xs, y)
        W[k], b[k] = clf.coef_[0], clf.intercept_[0]
    return mean, scale, W, b


def log_loss(Y: np.ndarray, P: np.ndarray) -> float:
    P = np.clip(P, 1e-6, 1 - 1e-6)
    return float(-np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P)))


def select_C(X_tr, Y_tr, X_val, Y_val, grid=C_GRID) -> tuple[float, dict]:
    """C with the lowest mean val log-loss over the tiers."""
    scores = {}
    for C in grid:
        mean, scale, W, b = fit_weights(X_tr, Y_tr, C)
        P = 1 / (1 + np.exp(-(((X_val - mean) / scale) @ W.T + b)))
        scores[C] = log_loss(Y_val.astype(float), P)
    best = min(scores, key=scores.get)
    return best, {str(k): v for k, v in scores.items()}

"""M3 (+ R+E of M4): score every system on the frozen test split -> results/runs/*.json.

    uv run scripts/eval_routing.py

Uses the router fitted by scripts/train_router.py; nothing is tuned here (lambda, C and the
quality table were chosen on val). Systems, all on the same 500 test items:

  single-<tier>  each tier alone (single-qwen4b = B-nothink, single-qwen4b-think = reference)
  R              learned router at the val operating point (+ its curve over lambda)
  B-random       random tier choice with the router's cost: the most accurate random mix of
                 two neighbouring tiers on the upper hull (expected value per item)
  ORACLE         cheapest correct tier per item (uses test labels: upper bound only)
  R+E            R with the 3-sample check (needs the qwen*-s1/-s2 labels)

Cost = GPU-seconds of the labeled replies at the laptop rates (configs/speed.yaml).
"""

from __future__ import annotations

import sys
import time

import numpy as np

from llmrouter import ROOT
from llmrouter.data import file_sha256
from llmrouter.embed import Embedder
from llmrouter.evaluate import (
    auroc,
    brier,
    cost_matched_mixture,
    escalation_stats,
    oracle,
    sweep,
    system_metrics,
    take,
)
from llmrouter.experiment import ROUTER_FILE, gateway_config, load_setup, load_split
from llmrouter.records import write_eval_run
from llmrouter.router import RouterModel, choose, lambda_grid
from llmrouter.runlog import utc_now


def knob(P, model, correct, cost, escalation: bool) -> dict:
    """Accuracy and GPU-seconds per 1k at x-quality 0, 0.5 and 1."""
    out = {}
    for q in (0.0, 0.5, 1.0):
        lam = model.lam_for_quality(q, escalation)
        ch = choose(P, model.decision_costs(escalation), lam)
        out[str(q)] = {
            "lambda": lam,
            "accuracy": float(take(correct, ch).mean()),
            "gpu_s_per_1k": float(take(cost, ch).mean() * 1000),
        }
    return out


def main() -> int:
    started, t0 = utc_now(), time.perf_counter()
    cfg = gateway_config()
    setup = load_setup()
    model = RouterModel.load(ROUTER_FILE)
    if model.tiers != setup.tiers:
        raise ValueError(f"router tiers {model.tiers} != configs/models.yaml {setup.tiers}")
    revision = cfg["embedder"]["revision"] or model.meta["embedder"]["revision"]
    emb = Embedder(cfg["embedder"]["model"], revision)
    test = load_split("test", setup, emb)
    tiers, k_top, items = setup.tiers, setup.k_top, test.items
    P = model.proba(test.X)
    lams = lambda_grid()
    base_cfg = {
        "router_file": str(ROUTER_FILE.relative_to(ROOT)).replace("\\", "/"),
        "router_sha256": file_sha256(ROUTER_FILE),
        "label_runs": setup.labels.run_ids,
        "speed": {t: setup.rates[t] for t in tiers},
        "embedder": emb.info(),
        "choices_made_on": "val",
    }

    def write(system_id, description, metrics, rows, extra=None, notes=""):
        rec = write_eval_run(
            system_id,
            description,
            items,
            metrics,
            rows,
            {**base_cfg, **(extra or {})},
            notes=notes,
            started_at=started,
            duration_s=time.perf_counter() - t0,
        )
        m = rec["metrics"]
        print(f"{rec['run_id']}: acc {m['accuracy']:.3f}, {m['gpu_s_per_1k']:.0f} GPU-s per 1k")
        return rec

    # each tier alone
    for k, t in enumerate(tiers):
        desc = f"{t} alone" + (" (= B-nothink)" if t == "qwen4b" else "")
        desc += " (quality reference)" if t == setup.top else ""
        rows = [
            {
                "id": it["id"],
                "source": it["source"],
                "tier": t,
                "correct": bool(test.correct[i, k]),
                "gpu_s": float(test.cost[i, k]),
            }
            for i, it in enumerate(items)
        ]
        write(f"single-{t}", desc, system_metrics(items, test.correct[:, k], test.cost[:, k]), rows)

    top_acc = float(test.correct[:, k_top].mean())
    top_cost = float(test.cost[:, k_top].mean())

    # ORACLE
    och = oracle(test.correct, test.cost)
    o_correct, o_cost = take(test.correct, och), take(test.cost, och)
    write(
        "ORACLE",
        "cheapest correct tier per item (uses test labels; upper bound, not a policy)",
        system_metrics(items, o_correct, o_cost, och, tiers),
        [
            {
                "id": it["id"],
                "source": it["source"],
                "tier": tiers[och[i]],
                "correct": bool(o_correct[i]),
                "gpu_s": float(o_cost[i]),
            }
            for i, it in enumerate(items)
        ],
    )

    # R
    ch = choose(P, model.costs, model.lambda_op)
    r_correct, r_cost = take(test.correct, ch), take(test.cost, ch)
    curve = sweep(P, model.costs, test.correct, test.cost, lams)
    m = system_metrics(items, r_correct, r_cost, ch, tiers)
    match = [p for p in curve if p["accuracy"] >= top_acc - 1e-12]
    m.update(
        {
            "lambda": model.lambda_op,
            "reference_accuracy": top_acc,
            "reference_gpu_s_per_1k": top_cost * 1000,
            "cost_pct_of_reference": float(r_cost.mean() / top_cost * 100),
            "oracle_savings_captured_pct": float(
                (top_cost - r_cost.mean()) / (top_cost - o_cost.mean()) * 100
            )
            if top_cost > o_cost.mean()
            else None,
            "reaches_reference_accuracy_on_test": bool(r_correct.mean() >= top_acc),
            "curve_test": curve,
            "curve_test_note": "lambda sweep on test, for the chart; the operating point was "
            "chosen on val",
            "cost_to_match_reference_on_test_curve_gpu_s_per_1k": (
                min(p["gpu_s_mean"] for p in match) * 1000 if match else None
            ),
            "router_quality": {
                t: {
                    "auroc": auroc(test.correct[:, k], P[:, k]),
                    "brier": brier(test.correct[:, k], P[:, k]),
                    "mean_p": float(P[:, k].mean()),
                    "accuracy": float(test.correct[:, k].mean()),
                }
                for k, t in enumerate(tiers)
            },
            "quality_knob": knob(P, model, test.correct, test.cost, escalation=False),
        }
    )
    write(
        "R",
        "learned router (per-tier logistic regression on bge-small embeddings), val "
        "operating point",
        m,
        [
            {
                "id": it["id"],
                "source": it["source"],
                "tier": tiers[ch[i]],
                "correct": bool(r_correct[i]),
                "gpu_s": float(r_cost[i]),
                "p": {t: float(P[i, k]) for k, t in enumerate(tiers)},
            }
            for i, it in enumerate(items)
        ],
        {"lambda": model.lambda_op},
    )

    # B-random: cost-matched random mix of tiers
    w = cost_matched_mixture(test.cost.mean(axis=0), test.correct.mean(axis=0), r_cost.mean())
    b_correct, b_cost = test.correct.astype(float) @ w, test.cost @ w
    mb = system_metrics(items, b_correct, b_cost)
    mb["weights"] = {t: float(w[k]) for k, t in enumerate(tiers)}
    write(
        "B-random",
        "random tier choice matched to R's test cost (best random mix of two hull tiers; "
        "expected value per item)",
        mb,
        [
            {
                "id": it["id"],
                "source": it["source"],
                "correct": float(b_correct[i]),
                "gpu_s": float(b_cost[i]),
            }
            for i, it in enumerate(items)
        ],
        {"weights": mb["weights"], "matched_to": "R"},
    )

    # R+E
    if model.costs_escalation is None or test.eff_correct is None:
        print("R+E skipped: needs the qwen*-s1/-s2 labels and train_router.py run with them")
        return 0
    che = choose(P, model.costs_escalation, model.lambda_op_escalation)
    e_correct, e_cost = take(test.eff_correct, che), take(test.eff_cost, che)
    me = system_metrics(items, e_correct, e_cost, che, tiers)
    off = np.array([not setup.think[tiers[c]] for c in che])
    me.update(
        {
            "lambda": model.lambda_op_escalation,
            "escalation": escalation_stats(che, tiers, setup.think, test.correct, test.escalated),
            "thinking_off_accuracy_before": float(take(test.correct, che)[off].mean())
            if off.any()
            else None,
            "thinking_off_accuracy_after": float(e_correct[off].mean()) if off.any() else None,
            "reference_accuracy": top_acc,
            "reference_gpu_s_per_1k": top_cost * 1000,
            "cost_pct_of_reference": float(e_cost.mean() / top_cost * 100),
            "oracle_savings_captured_pct": float(
                (top_cost - e_cost.mean()) / (top_cost - o_cost.mean()) * 100
            )
            if top_cost > o_cost.mean()
            else None,
            "curve_test": sweep(P, model.costs_escalation, test.eff_correct, test.eff_cost, lams),
            "quality_knob": knob(P, model, test.eff_correct, test.eff_cost, escalation=True),
        }
    )
    write(
        "R+E",
        f"R + {setup.n_samples}-sample agreement check on thinking-off tiers (disagreement -> "
        f"{setup.top}), val operating point",
        me,
        [
            {
                "id": it["id"],
                "source": it["source"],
                "tier": tiers[che[i]],
                "escalated": bool(test.escalated[i, che[i]]),
                "seed0_correct": bool(test.correct[i, che[i]]),
                "correct": bool(e_correct[i]),
                "gpu_s": float(e_cost[i]),
            }
            for i, it in enumerate(items)
        ],
        {"lambda": model.lambda_op_escalation, "escalation": cfg["escalation"]},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

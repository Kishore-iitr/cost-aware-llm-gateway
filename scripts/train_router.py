"""M3: train the router on train, make every choice on val -> results/router/router.json.

    uv run scripts/train_router.py

Needs the four tier labeling runs in results/runs (M2) and configs/speed.yaml. The extra
samples (qwen1.7b-s1, -s2, qwen4b-s1, -s2) are optional: with them the R+E settings
(escalation-aware costs, operating point, quality table) are fitted too.

Choices, all on val (the test split is not loaded):
  C (regularization)  lowest mean val log-loss over the four tiers
  lambda_op           cheapest point of the val curve with val accuracy >= qwen4b-think's val
                      accuracy (if none reaches it: the most accurate point; reported)
  quality table       x-quality 0..1 -> lambda, with val cost moving evenly from the cheapest
                      to the most expensive point of the val curve
"""

from __future__ import annotations

import sys

import numpy as np

from llmrouter import ROOT
from llmrouter.embed import Embedder
from llmrouter.evaluate import pick_operating_point, sweep
from llmrouter.experiment import ROUTER_FILE, gateway_config, load_setup, load_split
from llmrouter.router import RouterModel, fit_weights, lambda_grid, quality_table, select_C
from llmrouter.runlog import git_sha, utc_now


def main() -> int:
    cfg = gateway_config()
    setup = load_setup()
    emb = Embedder(cfg["embedder"]["model"], cfg["embedder"]["revision"])
    train = load_split("train", setup, emb)
    val = load_split("val", setup, emb)
    tiers, k_top = setup.tiers, setup.k_top
    print(f"train {len(train.items)}, val {len(val.items)}, tiers {tiers}, embedder {emb.info()}")

    C, val_logloss = select_C(train.X, train.correct, val.X, val.correct)
    mean, scale, W, b = fit_weights(train.X, train.correct, C)
    costs = train.cost.mean(axis=0)
    model = RouterModel(tiers, mean, scale, W, b, costs)
    P_val = model.proba(val.X)
    lams = lambda_grid()

    target = float(val.correct[:, k_top].mean())
    curve = sweep(P_val, costs, val.correct, val.cost, lams)
    op, reached = pick_operating_point(curve, target)
    model.lambda_op = op["lambda"]
    model.quality_table = quality_table(lams, np.array([p["gpu_s_mean"] for p in curve]))
    val_report = {
        "C": C,
        "val_logloss_by_C": val_logloss,
        "reference_val_accuracy": target,
        "reference_val_gpu_s_mean": float(val.cost[:, k_top].mean()),
        "R": {**op, "reached_reference": reached},
        "curve": curve,
        "single_tiers": {
            t: {
                "accuracy": float(val.correct[:, k].mean()),
                "gpu_s_mean": float(val.cost[:, k].mean()),
            }
            for k, t in enumerate(tiers)
        },
    }

    if val.eff_correct is not None:
        model.costs_escalation = train.eff_cost.mean(axis=0)
        curve_e = sweep(P_val, model.costs_escalation, val.eff_correct, val.eff_cost, lams)
        op_e, reached_e = pick_operating_point(curve_e, target)
        model.lambda_op_escalation = op_e["lambda"]
        model.quality_table_escalation = quality_table(
            lams, np.array([p["gpu_s_mean"] for p in curve_e])
        )
        val_report["R+E"] = {**op_e, "reached_reference": reached_e}
        val_report["curve_escalation"] = curve_e
    else:
        print("no extra-sample labels (qwen*-s1/-s2): R+E settings not fitted")

    model.meta = {
        "trained_at": utc_now(),
        "git_sha": git_sha(ROOT),
        "features": "bge-small embedding of the rendered prompt + log1p(prompt chars)",
        "embedder": emb.info(),
        "label_runs": setup.labels.run_ids,
        "speed": {t: setup.rates[t] for t in tiers},
        "reference_tier": setup.top,
        "escalation": cfg["escalation"],
        "choices_made_on": "val",
        "val": val_report,
    }
    model.save(ROUTER_FILE)
    print(f"wrote {ROUTER_FILE}")
    print(f"C = {C}; lambda_op = {model.lambda_op:.3g} (reached reference on val: {reached})")
    print(
        f"val: R acc {op['accuracy']:.3f} at {op['gpu_s_mean']:.2f} GPU-s/request; "
        f"{setup.top} acc {target:.3f} at {val_report['reference_val_gpu_s_mean']:.2f}"
    )
    if "R+E" in val_report:
        e = val_report["R+E"]
        print(f"val: R+E acc {e['accuracy']:.3f} at {e['gpu_s_mean']:.2f} GPU-s/request")
    return 0


if __name__ == "__main__":
    sys.exit(main())

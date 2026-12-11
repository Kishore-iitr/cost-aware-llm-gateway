"""M6: results/summary.md, results/figures/*.png and results/resume_bullets.md from the run
records in results/runs (nothing is computed from anything else).

    uv run scripts/make_report.py

Paired comparisons use a bootstrap over the same 500 test items (10,000 resamples).
A resume bullet value that is missing, or whose claim does not hold, keeps its {placeholder}.
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from llmrouter import RESULTS, ROOT  # noqa: E402
from llmrouter.evaluate import paired_bootstrap  # noqa: E402
from llmrouter.report import bullet_template, fill, latest_runs, missing, per_item  # noqa: E402
from llmrouter.runlog import git_sha, utc_now  # noqa: E402
from llmrouter.tiers import tier_ids  # noqa: E402

FIG = RESULTS / "figures"
# categorical slots in fixed order (one per tier), text in neutral inks
TIER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
ROLES = {
    "R": "learned router (main result)",
    "R+E": "router + 3-sample check",
    "B-random": "random tiers, cost-matched to R",
    "ORACLE": "cheapest correct tier (upper bound)",
}


def pct(x, d=1):
    return None if x is None else f"{x * 100:.{d}f}"


def num(x, d=0):
    return None if x is None else f"{x:,.{d}f}"


def ci(m, key, scale=1.0, d=1):
    lo, hi = m.get(f"{key}_ci95") or (None, None)
    if lo is None:
        return ""
    return f" [{lo * scale:,.{d}f}, {hi * scale:,.{d}f}]"


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def frontier_chart(runs, tiers, path):
    r = runs.get("R")
    if not r:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.4))
    curve = r["metrics"]["curve_test"]
    ax.plot(
        [p["gpu_s_mean"] * 1000 for p in curve],
        [p["accuracy"] * 100 for p in curve],
        "-",
        color=TIER_COLORS[0],
        lw=2,
        label="router R (lambda sweep)",
    )
    if "R+E" in runs:
        ce = runs["R+E"]["metrics"]["curve_test"]
        ax.plot(
            [p["gpu_s_mean"] * 1000 for p in ce],
            [p["accuracy"] * 100 for p in ce],
            "--",
            color=TIER_COLORS[1],
            lw=2,
            label="router + 3-sample check (R+E)",
        )
    for t in tiers:
        rec = runs.get(f"single-{t}")
        if rec:
            m = rec["metrics"]
            ax.plot(m["gpu_s_per_1k"], m["accuracy"] * 100, "o", ms=8, color=INK2, mec="white")
            ax.annotate(
                t,
                (m["gpu_s_per_1k"], m["accuracy"] * 100),
                xytext=(6, -12),
                textcoords="offset points",
                color=INK,
                fontsize=8,
            )
    for sid, marker in (("B-random", "s"), ("ORACLE", "*")):
        rec = runs.get(sid)
        if rec:
            m = rec["metrics"]
            ax.plot(m["gpu_s_per_1k"], m["accuracy"] * 100, marker, ms=10, color=INK, mec="white")
            ax.annotate(
                sid,
                (m["gpu_s_per_1k"], m["accuracy"] * 100),
                xytext=(6, 4),
                textcoords="offset points",
                color=INK,
                fontsize=8,
            )
    m = r["metrics"]
    ax.plot(
        m["gpu_s_per_1k"], m["accuracy"] * 100, "o", ms=11, mfc="none", mec=TIER_COLORS[0], mew=2
    )
    ax.annotate(
        "R (val operating point)",
        (m["gpu_s_per_1k"], m["accuracy"] * 100),
        xytext=(6, 8),
        textcoords="offset points",
        color=INK,
        fontsize=8,
    )
    ax.set_xscale("log")
    ax.set_xlabel("GPU-seconds per 1k requests (laptop RTX 3050, log scale)", color=INK)
    ax.set_ylabel("accuracy on test (%)", color=INK)
    ax.set_title(
        f"Accuracy vs GPU time, 500 test prompts (n = {m['n']})", color=INK, fontsize=11, loc="left"
    )
    style(ax)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def tier_mix_chart(runs, tiers, path):
    r = runs.get("R")
    if not r or "tier_mix_by_source" not in r["metrics"]:
        return False
    mix = r["metrics"]["tier_mix_by_source"]
    sources = list(mix)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    left = np.zeros(len(sources))
    for k, t in enumerate(tiers):
        vals = np.array([mix[s].get(t, 0.0) * 100 for s in sources])
        ax.barh(
            sources,
            vals,
            left=left,
            color=TIER_COLORS[k],
            edgecolor="white",
            lw=2,
            height=0.6,
            label=t,
        )
        left += vals
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of requests (%)", color=INK)
    n = r["metrics"]["n_by_source"]
    ax.set_yticks(range(len(sources)), [f"{s} (n = {n[s]})" for s in sources])
    ax.set_title(
        "Tier chosen by the router, per dataset (test)", color=INK, fontsize=11, loc="left"
    )
    style(ax)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def escalation_chart(runs, path):
    e = runs.get("R+E")
    if not e or e["metrics"].get("thinking_off_accuracy_before") is None:
        return False
    m = e["metrics"]
    vals = [m["thinking_off_accuracy_before"] * 100, m["thinking_off_accuracy_after"] * 100]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(
        ["before check", "after check"],
        vals,
        color=[TIER_COLORS[0], TIER_COLORS[1]],
        width=0.5,
        edgecolor="white",
        lw=2,
    )
    for i, v in enumerate(vals):
        ax.annotate(
            f"{v:.1f}%",
            (i, v),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=9,
        )
    n = m["escalation"]["n_thinking_off"]
    ax.set_ylabel("accuracy (%)", color=INK)
    ax.set_ylim(0, 100)
    ax.set_title(
        f"Requests routed to thinking-off tiers (test, n = {n})", color=INK, fontsize=11, loc="left"
    )
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def cache_chart(sweeps, path):
    if not sweeps:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharex=True)
    for split, rec in sweeps.items():
        pts = [c for c in rec["metrics"]["curve"] if c["tau"] is not None]
        xs = [c["tau"] for c in pts]
        ls = "-" if split == "val" else "--"
        axes[0].plot(
            xs, [c["hit_rate"] * 100 for c in pts], ls, color=TIER_COLORS[0], lw=2, label=split
        )
        axes[1].plot(
            xs,
            [c["false_hit_rate"] * 100 for c in pts],
            ls,
            color=TIER_COLORS[1],
            lw=2,
            label=split,
        )
    tau = (sweeps.get("val") or {}).get("metrics", {}).get("chosen_tau")
    for ax, title in zip(axes, ("hit rate (%)", "false-hit rate (%)"), strict=True):
        if tau is not None:
            ax.axvline(tau, color=INK2, lw=1, ls=":")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("cosine threshold tau", color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    axes[1].axhline(1.0, color=INK2, lw=1)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def paired(runs, a, b, key="correct"):
    if a not in runs or b not in runs:
        return None
    ra, rb = per_item(runs[a]), per_item(runs[b])
    ids = sorted(set(ra) & set(rb))
    return paired_bootstrap([float(ra[i][key]) for i in ids], [float(rb[i][key]) for i in ids])


def main() -> int:
    runs_dir = RESULTS / "runs"
    tiers = tier_ids()
    runs = latest_runs(runs_dir, ("test",))
    sweeps = {
        s: rec
        for s in ("val", "test")
        if (rec := latest_runs(runs_dir, (s,)).get(f"cache-sweep-{s}"))
    }
    FIG.mkdir(parents=True, exist_ok=True)
    L = [
        "# Results summary",
        "",
        f"_Generated by `scripts/make_report.py` at {utc_now()} (git {git_sha(ROOT)}) from "
        "`results/runs/*.json`. Cost = GPU-seconds on the laptop RTX 3050 (tokens × measured "
        "rates, `configs/speed.yaml`). 95% CIs: bootstrap over items._",
        "",
    ]

    # main table
    ref = runs.get("single-qwen4b-think")
    rows = [
        (
            f"single-{t}",
            t
            + (" (= B-nothink)" if t == "qwen4b" else "")
            + (" (reference)" if t == "qwen4b-think" else ""),
        )
        for t in tiers
    ]
    rows += [(s, ROLES[s]) for s in ("B-random", "R", "R+E", "ORACLE")]
    L += [
        "## Test set (frozen, 500 prompts)",
        "",
        "| System | What | n | Accuracy % [95% CI] | GPU-s per 1k [95% CI] | Cost vs reference |",
        "|---|---|---|---|---|---|",
    ]
    for sid, what in rows:
        rec = runs.get(sid)
        if not rec:
            L.append(f"| {sid} | {what} | – | not run yet | | |")
            continue
        m = rec["metrics"]
        rel = f"{m['gpu_s_per_1k'] / ref['metrics']['gpu_s_per_1k'] * 100:.1f}%" if ref else ""
        L.append(
            f"| {sid} | {what} | {m['n']} | {pct(m['accuracy'])}{ci(m, 'accuracy', 100)} | "
            f"{num(m['gpu_s_per_1k'])}{ci(m, 'gpu_s_per_1k', 1, 0)} | {rel} |"
        )
    L.append("")

    # paired comparisons
    comps = [
        ("R", "single-qwen4b-think"),
        ("R", "B-random"),
        ("R", "single-qwen4b"),
        ("R+E", "R"),
        ("R+E", "single-qwen4b-think"),
    ]
    L += [
        "## Paired comparisons (same test items)",
        "",
        "| A vs B | Δ accuracy, pts [95% CI] | p | Δ GPU-s per 1k [95% CI] |",
        "|---|---|---|---|",
    ]
    deltas = {}
    for a, b in comps:
        d = paired(runs, a, b)
        if d is None:
            continue
        dc = paired(runs, a, b, "gpu_s")
        deltas[(a, b)] = (d, dc)
        L.append(
            f"| {a} vs {b} | {d['diff'] * 100:+.1f} [{d['ci_low'] * 100:+.1f}, "
            f"{d['ci_high'] * 100:+.1f}] | {d['p_value']:.3f} | {dc['diff'] * 1000:+,.0f} "
            f"[{dc['ci_low'] * 1000:+,.0f}, {dc['ci_high'] * 1000:+,.0f}] |"
        )
    L.append("")

    r = runs.get("R")
    if r:
        m = r["metrics"]
        L += [
            "## Router (R)",
            "",
            f"- Operating point chosen on val: lambda = {m['lambda']:.3g}.",
            f"- Accuracy {pct(m['accuracy'])}% vs reference {pct(m['reference_accuracy'])}% "
            f"(reaches it on test: {'yes' if m['reaches_reference_accuracy_on_test'] else 'no'}"
            f"), at {m['cost_pct_of_reference']:.1f}% of the reference's GPU time.",
            f"- Oracle savings captured: {num(m['oracle_savings_captured_pct'], 1)}%.",
            "- Tier mix: " + ", ".join(f"{t} {v * 100:.1f}%" for t, v in m["tier_mix"].items()),
            "",
            "| Tier | AUROC | Brier | mean p | accuracy |",
            "|---|---|---|---|---|",
        ]
        for t, q in m["router_quality"].items():
            L.append(
                f"| {t} | {num(q['auroc'], 3) or '–'} | {q['brier']:.3f} | {q['mean_p']:.3f} | "
                f"{q['accuracy']:.3f} |"
            )
        L.append("")
        knob_src = runs.get("R+E") or r
        L += [
            f"Quality knob ({knob_src['system_id']}, test):",
            "",
            "| x-quality | lambda | accuracy % | GPU-s per 1k |",
            "|---|---|---|---|",
        ]
        for q, v in knob_src["metrics"]["quality_knob"].items():
            L.append(
                f"| {q} | {v['lambda']:.3g} | {pct(v['accuracy'])} | {num(v['gpu_s_per_1k'])} |"
            )
        L.append("")

    e = runs.get("R+E")
    if e:
        es = e["metrics"]["escalation"]
        L += [
            "## Escalation (R+E)",
            "",
            f"- Requests routed to thinking-off tiers: {es['n_thinking_off']}; escalated "
            f"{pct(es.get('escalation_rate'))}%.",
            f"- Precision {pct(es.get('precision'))}% (escalated answers that were wrong), recall "
            f"{pct(es.get('recall'))}% (wrong thinking-off answers caught; "
            f"n wrong = {es.get('n_seed0_wrong')}).",
            f"- Thinking-off accuracy {pct(e['metrics']['thinking_off_accuracy_before'])}% → "
            f"{pct(e['metrics']['thinking_off_accuracy_after'])}% after the check.",
            "",
        ]

    c = runs.get("R+E+C")
    if c:
        m = c["metrics"]
        nc = m["without_cache"]
        L += [
            "## Cache (R+E+C, traffic replay on test)",
            "",
            f"- tau = {c['config']['tau']} (chosen on the val replay); {m['n_requests']} requests"
            f" × {len(m['orderings'])} orderings, each from an empty cache.",
            f"- Hit rate {pct(m['hit_rate'])}%, false-hit rate {pct(m['false_hit_rate'], 2)}% "
            f"(worst ordering {pct(m['false_hit_rate_max'], 2)}%).",
            f"- Accuracy {pct(m['accuracy'])}% vs {pct(nc['accuracy'])}% without the cache; "
            f"GPU-s per 1k {num(m['gpu_s_per_1k'])} vs {num(nc['gpu_s_per_1k'])}.",
            "",
            "| Request type | n | hit rate % | false hits | accuracy % |",
            "|---|---|---|---|---|",
        ]
        for t, v in m["orderings"][0]["by_type"].items():
            L.append(
                f"| {t} | {v['n']} | {pct(v['hit_rate'])} | {v['false_hits']} | "
                f"{pct(v['accuracy']) or '– (gold unknown)'} |"
            )
        L += ["", "_Per-type numbers: ordering 0._", ""]

    lat = runs.get("latency-bench")
    if lat:
        m = lat["metrics"]
        L += [
            "## Latency (laptop, live gateway)",
            "",
            "| Block | n | p50 s | p95 s | overhead p95 ms |",
            "|---|---|---|---|---|",
        ]
        for t, v in m["per_tier"].items():
            L.append(
                f"| {t} | {v['n_ok_uncached']} | {num((v['latency_p50_ms'] or 0) / 1000, 1)} | "
                f"{num((v['latency_p95_ms'] or 0) / 1000, 1)} | {num(v['overhead_p95_ms'], 1)} |"
            )
        for cc, v in m["auto"].items():
            L.append(
                f"| auto, concurrency {cc} | {v['n_ok_uncached']} | "
                f"{num((v['latency_p50_ms'] or 0) / 1000, 1)} | "
                f"{num((v['latency_p95_ms'] or 0) / 1000, 1)} | {num(v['overhead_p95_ms'], 1)} |"
            )
        L.append("")

    figs = {
        "frontier.png": frontier_chart(runs, tiers, FIG / "frontier.png"),
        "tier_mix.png": tier_mix_chart(runs, tiers, FIG / "tier_mix.png"),
        "escalation.png": escalation_chart(runs, FIG / "escalation.png"),
        "cache_tau.png": cache_chart(sweeps, FIG / "cache_tau.png"),
    }
    L += ["## Figures", ""] + [f"- `results/figures/{f}`" for f, ok in figs.items() if ok] + [""]
    (RESULTS / "summary.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(f"wrote results/summary.md; figures: {[f for f, ok in figs.items() if ok]}")

    # resume bullets
    values: dict[str, str | None] = {}
    notes = []
    if r and ref:
        m = r["metrics"]
        values["R_acc"] = pct(m["accuracy"])
        values["top_acc"] = pct(ref["metrics"]["accuracy"])
        values["cost_pct_of_top"] = num(m["cost_pct_of_reference"], 1)
        values["oracle_captured"] = num(m["oracle_savings_captured_pct"], 1)
        if not m["reaches_reference_accuracy_on_test"]:
            notes.append(
                "R is below the reference's test accuracy: bullet 1 says 'matching'; "
                "reword it before use."
            )
    if ("R", "B-random") in deltas:
        values["delta_vs_random"] = f"{deltas[('R', 'B-random')][0]['diff'] * 100:.1f}"
    if ("R", "single-qwen4b") in deltas and r and runs.get("single-qwen4b"):
        if r["metrics"]["gpu_s_per_1k"] <= runs["single-qwen4b"]["metrics"]["gpu_s_per_1k"]:
            values["delta_vs_nothink"] = f"{deltas[('R', 'single-qwen4b')][0]['diff'] * 100:.1f}"
        else:
            notes.append(
                "delta_vs_nothink left open: R costs more than B-nothink, so 'at equal "
                "or lower cost' does not hold."
            )
    if e:
        values["esc_recall"] = pct(e["metrics"]["escalation"].get("recall"))
    if c:
        values["hit_rate"] = pct(c["metrics"]["hit_rate"])
        values["false_hit"] = pct(c["metrics"]["false_hit_rate"], 2)
    if lat:
        values["overhead_p95"] = num(lat["metrics"].get("overhead_p95_ms"), 0)
    knob_src = runs.get("R+E") or r
    if knob_src:
        k = knob_src["metrics"]["quality_knob"]
        values["gpu_s_q0"] = num(k["0.0"]["gpu_s_per_1k"])
        values["gpu_s_q1"] = num(k["1.0"]["gpu_s_per_1k"])

    template = bullet_template((ROOT / "PROJECT.md").read_text(encoding="utf-8"))
    filled = [fill(b, values) for b in template]
    open_ = sorted({p for b in filled for p in missing(b)})
    out = ["# Resume bullets", "", "_Generated by `scripts/make_report.py` from results/runs._", ""]
    out += filled + [""]
    if open_:
        out += [f"_Still open (no run record yet): {', '.join(open_)}._", ""]
    out += [f"_Note: {n}_" for n in notes]
    (RESULTS / "resume_bullets.md").write_text(
        "\n".join(out) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote results/resume_bullets.md (open: {open_ or 'none'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

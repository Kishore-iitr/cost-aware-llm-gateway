"""M6: Gradio demo: one quality slider, live tier choice, GPU-seconds and latency.

    uv run scripts/serve.py          # terminal 1: the gateway (Ollama running)
    uv run scripts/demo.py           # terminal 2: opens http://127.0.0.1:7860

The slider sets the x-quality header (0 = cheapest, 1 = most accurate). The chart is the
router's val curve (accuracy vs GPU-seconds per 1k requests) with the point the slider maps to;
the panel shows what the gateway did for your prompt. Everything runs locally.
"""

from __future__ import annotations

import argparse

import gradio as gr
import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EXAMPLES = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in "
    "May. How many clips did Natalia sell altogether in April and May?",
    "Find the remainder when 2^100 is divided by 7.",
    "What is the capital of Australia?\n\nOptions:\nA. Sydney\nB. Melbourne\nC. Canberra\nD. Perth",
]


def make_ui(url: str):
    http = httpx.Client(base_url=url, timeout=None)
    info = http.get("/v1/router").json()
    val = info.get("val") or {}
    curve = (val.get("curve_escalation") if info.get("escalation") else None) or val.get("curve")
    curve = curve or []
    table = info.get("quality_table") or []
    totals = {"n": 0, "gpu_s": 0.0}

    def lam_for(q: float) -> float:
        if not table:
            return info.get("lambda_op") or 0.0
        return float(np.interp(q, [r[0] for r in table], [r[1] for r in table]))

    def chart(q: float):
        fig, ax = plt.subplots(figsize=(6, 3.6))
        if curve:
            xs = [p["gpu_s_mean"] * 1000 for p in curve]
            ys = [p["accuracy"] * 100 for p in curve]
            ax.plot(xs, ys, "-", color="#4C72B0", label="router (val)")
            lam = lam_for(q)
            j = int(np.argmin([abs(p["lambda"] - lam) for p in curve]))
            ax.plot([xs[j]], [ys[j]], "o", color="#DD8452", ms=10, label=f"x-quality {q:.2f}")
            ax.set_xscale("log")
        ax.set_xlabel("GPU-seconds per 1k requests (val)")
        ax.set_ylabel("accuracy % (val)")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout()
        return fig

    def ask(prompt: str, q: float):
        if not prompt.strip():
            return "", "Type a question.", chart(q)
        r = http.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": prompt}]},
            headers={"x-quality": f"{q:.2f}"},
        )
        if r.status_code != 200:
            return "", f"error {r.status_code}: {r.text[:300]}", chart(q)
        body, h = r.json(), r.headers
        totals["n"] += 1
        totals["gpu_s"] += float(h["x-gpu-seconds"])
        g = body["gateway"]
        p = g.get("p") or {}
        lines = [
            f"**tier**: {h['x-routed-tier']}"
            + (f" → escalated to **{h['x-tier']}**" if h["x-escalated"] == "1" else ""),
            f"**cache**: {h['x-cache']}",
            f"**GPU-seconds**: {float(h['x-gpu-seconds']):.2f}",
            f"**latency**: {float(h['x-latency-ms']) / 1000:.1f} s "
            f"(gateway overhead {float(h['x-overhead-ms']):.0f} ms)",
            "**p(correct)**: " + ", ".join(f"{t} {v:.2f}" for t, v in p.items()) if p else "",
            f"**session**: {totals['n']} requests, {totals['gpu_s']:.1f} GPU-seconds",
        ]
        return (
            body["choices"][0]["message"]["content"],
            "\n\n".join(x for x in lines if x),
            chart(q),
        )

    with gr.Blocks(title="Cost-aware LLM gateway") as ui:
        gr.Markdown(
            "# Cost-aware LLM gateway\nFour local tiers: Qwen3-1.7B / 4B × thinking off / on. "
            "Drag the slider to trade GPU time for accuracy."
        )
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(label="Question", lines=6)
                q = gr.Slider(0, 1, value=0.5, step=0.05, label="x-quality")
                go = gr.Button("Send", variant="primary")
                gr.Examples(EXAMPLES, inputs=prompt)
            with gr.Column():
                plot = gr.Plot(value=chart(0.5), label="cost / quality (val)")
                meta = gr.Markdown()
        answer = gr.Markdown(label="Answer")
        go.click(ask, [prompt, q], [answer, meta, plot])
        q.change(lambda v: chart(v), q, plot)
    return ui


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="gateway base URL")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    make_ui(args.url).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()

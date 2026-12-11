# Cost-aware LLM gateway (work in progress)

Routes each request across four free local tiers: Qwen3-1.7B and Qwen3-4B, each with thinking off and on (Ollama, 4-bit). Cost is GPU time; nothing paid. The spec and progress log are in [PROJECT.md](PROJECT.md); this README is written at the end, with numbers from `results/runs/` only.

## Run it (in order)

Nothing here costs money: local Ollama models, free Kaggle GPUs, a free private Hugging Face repo.

```powershell
uv sync                                                     # Python 3.12, locked dependencies
uv run scripts/prepare_data.py                              # frozen pool + splits (hash-checked)
```

1. **Labels (Kaggle, 2×T4):** add a Hugging Face token with write access as the Kaggle secret `HF_TOKEN`, then *Save & Run All* `notebooks/kaggle_label_tiers.ipynb`. Progress is pushed to your private HF repo; run it again until every job is done. Then, on the laptop (token in `.env`): `uv run scripts/hub_sync.py pull --remote results --local results`.
2. **Speed (laptop, GPU otherwise idle):** `uv run scripts/calibrate_speed.py` writes `configs/speed.yaml`.
3. **Router:** `uv run scripts/train_router.py` (train + val), then `uv run scripts/eval_routing.py` (test: each tier, R, B-random, ORACLE, R+E).
4. **Cache replay:** `uv run scripts/make_paraphrases.py --split val` and `--split test` (spot-check them), `uv run scripts/build_replay.py --split val` and `--split test`, `uv run scripts/sweep_cache.py --split val` (chooses τ), `uv run scripts/sweep_cache.py --split test` (chart only), `uv run scripts/replay_gateway.py --split test` (R+E+C).
5. **Gateway:** `uv run scripts/serve.py` (OpenAI-compatible at `http://127.0.0.1:8000/v1`, `x-quality` header 0–1). Latency: `uv run scripts/serve.py --no-cache` and `uv run scripts/bench_latency.py`. Demo: `uv run scripts/demo.py`.
6. **Report:** `uv run scripts/make_report.py` → `results/summary.md`, `results/figures/`, `results/resume_bullets.md`.

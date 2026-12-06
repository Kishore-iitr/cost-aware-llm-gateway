# Cost-aware LLM gateway (work in progress)

Routes each request across four model/reasoning-effort tiers (local Qwen3-4B, Claude Haiku 5.5 low/high effort, Claude Opus 5.5). The spec and progress log are in [PROJECT.md](PROJECT.md); this README is written at the end, with numbers from `results/runs/` only.

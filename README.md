# Cost-aware LLM gateway (work in progress)

Routes each request across four free local tiers: Qwen3-1.7B and Qwen3-4B, each with thinking off and on (Ollama, 4-bit). Cost is GPU time; nothing paid. The spec and progress log are in [PROJECT.md](PROJECT.md); this README is written at the end, with numbers from `results/runs/` only.

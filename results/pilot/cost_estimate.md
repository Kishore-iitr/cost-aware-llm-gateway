# Full-labeling cost estimate (from the pilot)

Prices: configs/pricing.yaml (checked 2026-12-06), Batches API = 50% of list price. Thinking tokens are inside output tokens.

| System | Model, effort | Items | Mean in / out (thinking) tokens per item | Est. cost | High (mean+2SE) | Pilot acc | Max-token stops | Refusals |
|---|---|---|---|---|---|---|---|---|
| T1 | (no pilot run) | 1500 | | | | | | |
| T2 | (no pilot run) | 1500 | | | | | | |
| T3 | (no pilot run) | 1500 | | | | | | |
| B-opus-low | (no pilot run) | 500 | | | | | | |

**Total paid labeling: $0.00 (high $0.00).**

T0 (local, $0): pilot accuracy 20/30, mean output 253 tokens, decode speed 5.5 tokens/s, est. 20.0 h for all 1,500 prompts (sequential, warm model). Speed depends on what else uses the GPU.

Pilot accuracies are on 30 train items and are not results.

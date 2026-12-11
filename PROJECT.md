# 02 · Cost-aware LLM gateway: routing across model size *and* reasoning (thinking on/off)

> **Changed 2026-12-07 (your decision: nothing paid).** The tiers were Claude Haiku 5.5 low/high and Claude Opus 5.5. They are now four free local Qwen3 tiers, and cost is compute (GPU-seconds) instead of dollars. Everything else (routing, oracle, escalation, quality knob, cache) is unchanged.

## Summary

An OpenAI-compatible gateway that picks, for every request, the cheapest **(model size, thinking on/off)** tier likely to answer correctly. There are four tiers, all free and local (Ollama, 4-bit): Qwen3-1.7B and Qwen3-4B, each with thinking off and on. All four run on the laptop's 4 GB GPU.

What makes it more than a basic router:

1. **Four tiers, including reasoning levels.** Most routers pick between two models. This one also routes over *whether the model thinks first*, which is the biggest compute lever on current reasoning models (thinking replies are many times longer).
2. **An oracle upper bound.** For every test prompt we know the cheapest tier that gets it right, so the result reads "the router captures X% of the savings that are possible at all", not just "it saved compute".
3. **A cheap second check for the thinking-off tiers.** When the router picks a thinking-off tier, the gateway samples it 3 times. If the answers disagree, the request escalates to Qwen3-4B with thinking on.
4. **One quality knob.** An `x-quality` header (0–1) moves the gateway along the cost-quality curve. The demo shows compute and accuracy changing live as you drag a slider.
5. **A semantic cache tested against adversarial near-duplicates.** The same question with changed numbers must *not* hit the cache.

Headline: *"matches Qwen3-4B-thinking accuracy at X% of its GPU time, and captures Y% of the oracle's possible savings."*

## Why this gets you hired

- LLM serving cost is a top concern for every company running LLMs. A gateway with routing, caching, measured savings and an explicit quality/cost knob is exactly what platform teams build. Compute-based cost is what self-hosting teams actually pay for.
- Shows backend engineering (FastAPI, async, OpenAI-compatible API), applied ML (calibrated per-tier classifiers, decision rules), and rigorous evaluation (oracle bound, cost-matched baselines, the "just turn thinking off" baseline).

## What you build

```
client (OpenAI SDK) ──> FastAPI /v1/chat/completions   [header x-quality: 0.0–1.0]
   1. semantic cache: bge-small embedding → nearest stored prompt; cosine ≥ τ_cache → cached answer
   2. router: embedding → per-tier logistic regression → p_k = P(tier k answers correctly)
              choose k maximizing  p_k − λ·cost_k,   λ = f(x-quality)  (mapping fitted on val)
   3. tiers (Ollama, Q4_K_M, all on the laptop GPU):
              qwen1.7b        Qwen3-1.7B, thinking off
              qwen4b          Qwen3-4B,   thinking off
              qwen1.7b-think  Qwen3-1.7B, thinking on
              qwen4b-think    Qwen3-4B,   thinking on   (quality reference)
   4. if a thinking-off tier is chosen: sample 3 answers; disagreement → escalate to qwen4b-think
   5. store in cache; log tier, escalation, tokens, GPU-seconds, latency
response headers: x-cache, x-tier, x-escalated, x-gpu-seconds, x-latency-ms
```

## Systems compared (500-prompt frozen test set)

| ID | System | Role |
|---|---|---|
| each tier | Each tier alone | Single-model baselines (`qwen4b-think` = quality reference) |
| B-nothink | = tier `qwen4b` alone (Qwen3-4B, thinking off for everything) | The simplest cost cut a team would try first. The router must beat it to be worth building. |
| B-random | Random tier choice, matched to the router's cost | Shows the router learned something |
| **R** | Learned router, λ swept → a curve; operating point chosen on val | Main result |
| R+E | R + 3-sample escalation | Improvement 2 |
| R+E+C | R+E + semantic cache, on the traffic replay | Full gateway |
| ORACLE | Cheapest tier that is correct, per prompt (uses test labels) | Upper bound, for the "share of possible savings" metric only |

## Metrics

| Metric | Definition |
|---|---|
| **Accuracy** | Auto-graded: final-number match (GSM8K), final answer equivalence (MATH-500), letter match (MMLU-Pro) |
| **Cost per request** | **GPU-seconds on the serving GPU** (laptop RTX 3050 4 GB): input tokens × prefill s/token + output tokens (thinking included) × decode s/token, with each tier's two rates measured sequentially on the laptop (`configs/speed.yaml`). Token counts come from the labeling runs. Reported per 1k requests. |
| **Cost to match qwen4b-think** | Lowest cost on the router curve with accuracy ≥ qwen4b-think's (headline) |
| **Oracle savings captured** | At qwen4b-think-level accuracy: (its cost − router cost) ÷ (its cost − oracle cost) |
| Tier mix | % of requests per tier at the chosen operating point |
| Router quality | Per-tier AUROC and calibration (Brier score) on test |
| Escalation precision / recall | Of escalated answers, % that were actually wrong; of wrong thinking-off answers, % caught |
| Latency | p50/p95 end-to-end per tier on the laptop; gateway overhead (cache + router) in ms |
| Cache hit rate / **false-hit rate** | On the replay; false hit = cached answer is wrong for the new question |
| Quality-knob range | GPU-seconds per 1k and accuracy at x-quality = 0, 0.5, 1 |

## Data

- **Prompt pool (1,500, stratified):** GSM8K test (400, `openai/gsm8k`), MATH-500 (all 500, `HuggingFaceH4/MATH-500`), MMLU-Pro (600 sampled across subjects, `TIGER-Lab/MMLU-Pro`). This gives a real spread from easy to hard.
- **Splits by source item id:** 800 train / 200 val / **500 test (frozen)**. All choices (λ mapping, τ_cache, operating point) are made on val.
- **Labels:** run all four tiers on all 1,500 prompts, on Kaggle's free T4 GPUs with the same Ollama version and model files as the laptop (`notebooks/kaggle_label_tiers.ipynb`). Runs are checkpointed, and the checkpoints and finished runs are pushed to a private Hugging Face repo (free) while the notebook works, so Run All resumes across Kaggle sessions. The two thinking-off tiers also get two extra samples each (seeds 1, 2) for the 3-sample check.
- **Speed calibration:** each tier's prefill and decode rates measured on the laptop, one request at a time, with nothing else on the GPU.
- **Cache traffic replay (1,500 requests):** the 500 test prompts × 2 orderings, plus:
  - 250 exact repeats;
  - 150 paraphrases (generated locally with Qwen3-4B, spot-checked);
  - 100 **hard negatives**: the same problem with changed numbers or options, where the cached answer would be wrong.

## Stack

FastAPI + uvicorn, httpx (async), Ollama (native `/api/chat`), sentence-transformers (`BAAI/bge-small-en-v1.5`), scikit-learn, SQLite cache store, numpy, an async load script, matplotlib, Gradio (quality-slider demo), pytest. **Nothing paid:** no API keys, no paid compute.

## Compute and cost

- **$0.** Labels on Kaggle (free, ~30 GPU-h/week, 2×T4, 12 h sessions); gateway, speed calibration, latency and demo on the laptop.
- The thinking tiers write long replies (budget 8,192 tokens, thinking included), so labeling them takes most of the Kaggle time and may need two sessions; the notebook pulls its progress back from the private HF repo and resumes.
- Qwen3-4B does not fit fully in 4 GB VRAM with a long context, so `qwen4b-think` is slow on the laptop. That is a real serving cost and shows up in its measured GPU-seconds.

## Milestones

| # | Milestone | Done when | Est. |
|---|---|---|---|
| M0 | Setup: uv project, git, layout from CLAUDE.md, Ollama models pulled, tier configs | `ollama run` works; tier config loads | 0.5 d |
| M1 | Prompt pool, answer extractors + graders (unit-tested on 30 hand cases), splits frozen | Splits hashed; graders tested | 2 d |
| M2 | Label all four tiers on Kaggle; speed calibration on the laptop | One run JSON per tier with per-item JSONL; `configs/speed.yaml` | 2 d (+ run time) |
| M3 | Per-tier router, λ sweep, B-random, oracle, frontier chart; choose the operating point on val | Frontier chart; R run JSON; oracle-savings metric | 2–3 d |
| M4 | Gateway service: tiers, decision rule, x-quality mapping, escalation (R+E), headers, usage logging, tests | `openai` client works through the gateway; R+E run JSON | 3 d |
| M5 | Semantic cache + replay + τ_cache sweep on val (false-hit ≤ 1%) | R+E+C run JSON; hit/false-hit chart | 2 d |
| M6 | Latency/load benchmark, Gradio quality-slider demo, README, charts | README "done" list checked | 2 d |

## Charts for the README

1. **Accuracy vs. GPU-seconds per 1k (log x-axis):** the router curve, the four tiers, B-random and ORACLE as points, with the chosen operating point marked. This is the headline chart.
2. Tier mix per dataset at the operating point (stacked bars: easy GSM8K mostly thinking-off tiers, hard MATH mostly thinking tiers).
3. Escalation: thinking-off accuracy before and after the 3-sample check.
4. Cache hit rate and false-hit rate vs. τ_cache.

## Resume bullets (filled in by `make_report.py`)

- Built an OpenAI-compatible LLM gateway that routes each request across 4 local model-size/reasoning tiers (Qwen3-1.7B and 4B, thinking off/on), matching the strongest tier's accuracy ({R_acc}% vs. {top_acc}%) at {cost_pct_of_top}% of its GPU time on a 500-prompt held-out benchmark.
- The learned router captures {oracle_captured}% of the oracle's possible savings and beats cost-matched random routing by {delta_vs_random} pts and the "thinking off for everything" baseline by {delta_vs_nothink} pts at equal or lower cost; a 3-sample self-consistency check catches {esc_recall}% of thinking-off errors.
- Semantic cache serves {hit_rate}% of replayed traffic with a {false_hit}% false-hit rate on adversarial near-duplicates; gateway overhead p95 {overhead_p95} ms; one `x-quality` knob spans {gpu_s_q0}–{gpu_s_q1} GPU-seconds per 1k requests.

## Pitfalls

- **Thinking tokens are compute.** Ollama's output token count includes thinking; leaving it out makes the thinking tiers look far too cheap.
- **Leakage:** split by source item id. Paraphrases and hard negatives come only from test items and are used only in the replay.
- **The oracle uses test labels.** It's an upper bound for reporting, never a decision rule.
- **Grader bugs move every number.** Unit-test the extractors (`\boxed{}`, "The answer is …", lone letters, units).
- Sampling is random (temperature > 0, fixed seed), and a different GPU or parallel requests can change individual samples. Label each tier once; note it in the README. Don't claim differences smaller than the CI.
- Speed rates come from the laptop with nothing else on the GPU; another job on the GPU (it is shared) makes every tier look slower. Ollama warm-up: drop the first requests when measuring.

## Out of scope

Paid APIs and paid compute, streaming responses, multi-tenant auth, Kubernetes, more than four tiers, online/bandit learning (a possible follow-up).

## Progress log

_(Claude appends here at the end of each session.)_

### 2026-12-06 — session 1: M0 done, M1 code done, splits frozen; paid pilot waiting

**Done**
- **M0:** uv project (Python 3.12.16, package `llmrouter`), own git repo, CLAUDE.md layout, `configs/models.yaml` (tiers + B-opus-low), `configs/pricing.yaml`, `configs/prompt.yaml`, `configs/data.yaml`, `.env.example`. Ollama 0.40.21 with `qwen3:4b-q4_K_M` pulled (digest `2bfd38a7daaf`); the T0 client checks this digest before every run.
- **Pool + splits (frozen):** `scripts/prepare_data.py` builds 1,500 prompts from pinned HF revisions (GSM8K 400 of 1,319 test; MATH-500 all 500; MMLU-Pro 600 = 42–43 per category × 14). Splits by source item id, stratified (MATH level × subject, MMLU category): train 800 / val 200 / test 500 (test = 133 GSM8K, 167 MATH, 200 MMLU-Pro). Lock with ids + sha256 in `configs/splits.lock.json`: test `bf79e51b0fdc9f60…`, val `af89e1cd79bf35cd…`, train `58d2591e2a098635…`, pool `0b5ad06331d11dd8…`. `--check` rebuilds from the pinned revisions and reproduced the same hashes.
- **Extractors + graders** (`extract.py`, `grade.py`), 103 pytest cases green, ruff clean. MATH-500: last `\boxed{}` (else "the answer is …") → normalized string match → else `math-verify` 0.9.0 equivalence. math-verify accepts all 500 MATH-500 gold answers against themselves and handles units, `\text{(B)}`, sets, intervals, mixed numbers. GSM8K: numeric match (boxed → "answer is" → `####` → last number). MMLU-Pro: letter (boxed → "answer is (X)" → "Answer: X" → lone letter); no "any capital letter" fallback, because "A" and "I" are words. Each item logs which rule fired.
- **Tier clients:** T0 = Ollama native `/api/chat` (`think:false`, `num_ctx` 4096, `num_predict` 3072, Qwen3's non-thinking sampling T=0.7 / top_p 0.8 / top_k 20, seed 0). The native API is used instead of `/v1` because it sets num_ctx/top_k per request and returns exact token counts. T1–T3 + B-opus-low = Claude Messages API (live) and Message Batches API, `anthropic` 2.17 (API version 2026-10-21), adaptive thinking, `output_config.effort` per tier, max_tokens 16,000, no system prompt. Usage per item: input, output, thinking (`output_tokens_details.thinking_tokens`), cache read/write; cost from `pricing.yaml` (batch = 50%).
- **Pilot tooling:** `scripts/run_pilot.py` (30 train items: 10 GSM8K, 2 per MATH level, 10 MMLU-Pro categories; paid systems run only with `--submit`), `scripts/estimate_cost.py` (turns pilot tokens into the full-labeling estimate, `results/pilot/cost_estimate.md`). Shared harness `src/llmrouter/label.py` writes run JSON + per-item JSONL for the pilot and later for M2. Pilot output goes to `results/pilot/`, never `results/runs/`.

**Decisions to note in the README later**
- The plain Ollama tag `qwen3:4b` now points to `qwen3:4b-thinking-2507`, which can't turn thinking off, so T0 uses `qwen3:4b-q4_K_M` (the original hybrid Qwen3-4B, as the spec says). *Recommendation for the user (not applied):* `qwen3:4b-instruct-2507-q4_K_M` is the newer non-thinking Qwen3-4B and should be stronger on math with thinking off. It's the same size, so swapping it in is a one-line config change, but it's your call.
- No server-side `fallbacks` on Claude requests: the Batches API rejects the parameter, and a fallback model would answer in place of the tier being measured. A refusal counts as "no answer" (wrong) and is counted in the run JSON. Say if you want fallbacks on the live gateway path (M4).
- math-verify's own timeouts need Unix signals / subprocesses, which don't work here (Windows), so it runs in a daemon thread with a 5 s limit; answers over 300 chars skip it.

**Paid pilot: not run.** There are no Claude credentials on this machine: `ANTHROPIC_API_KEY` isn't set and `ant` isn't installed. The pilot also needs your OK.
- Pilot = 30 prompts × {T1 Haiku low, T2 Haiku high, T3 Opus medium, B-opus-low}, Batches API. **Hard cap $9.86** (only if every reply used all 16,000 tokens). **Rough guess before measuring: about $1** (assumes ~2k output tokens per Opus-medium item). The real number comes from the pilot.
- After the pilot, `uv run scripts/estimate_cost.py` gives the full-labeling estimate (T1–T3 on 1,500 prompts + B-opus-low on the 500 test prompts, batch prices). The spec's rough expectation is ≈ $25–55 for the whole project.

**Open problems**
- **GPU is shared.** During this session another job (`scripts/p3_reconstruction.py`, Python 3.11, not part of this repo) held 2.1 GB of the 4 GB GPU. Ollama then put 58% of T0 on the CPU and ran at ~3.8 tokens/s, so the T0 pilot was stopped after 3 items (all 3 GSM8K correct, extracted from `\boxed{}`). Its checkpoint is in `data/partial/`; re-running the same command resumes. Measure T0 speed and run T0 labeling only when nothing else is using the GPU.
- Extractors are checked on real output for GSM8K only (3 items). MATH-500 and MMLU-Pro extraction on real model output still needs a look in the pilot (check `method` and `no_answer_rate` in the per-item files).

**Next steps**
1. You: set up credentials (`ant auth login`, or `ANTHROPIC_API_KEY=` in `02-llm-router\.env`), then OK the pilot cost (cap $9.86, expected about $1).
2. Run `uv run scripts/run_pilot.py --systems T1,T2,T3,B-opus-low --submit`, then `uv run scripts/estimate_cost.py`. Report the full-labeling estimate and stop for approval (M1's last item).
3. With the GPU free: `uv run scripts/run_pilot.py --systems T0` (free) for T0 speed and extractor checks on MATH/MMLU-Pro.
4. M2: labeling script (reuses `label.run_system`; T0 overnight, T1–T3 via Batches, B-opus-low on test).

### 2026-12-07 — session 1 (cont.): T0 pilot done; paid pilot still blocked on credentials

**Done**
- **T0 pilot (free, local)** on the 30 pilot train items → `results/pilot/20261207-122408_pilot-T0.json` (+ `.items.jsonl`). 20/30 correct (GSM8K 9/10, MATH-500 9/10, MMLU-Pro 2/10); no-answer rate 0; extraction rules used: boxed 20, "answer is" 10; mean output 253 tokens (max 1,050); 0 max-token stops. Pilot numbers on 30 train items, not results.
- Checked 3 wrong MMLU-Pro replies by hand: the extractor read the letter correctly and the model picked the wrong option. The low MMLU-Pro score is the model (10 options, brief answers), not the grader.
- **Harness fixes** found by the pilot: a level-5 MATH item hit the 600 s HTTP timeout while the GPU was shared. Local runs now retry errored rows on resume instead of keeping them, the Ollama timeout is 1,800 s, and `estimate_cost.py` skips errored rows and prints the measured decode speed.

**T0 speed on this laptop:** 5.5 tokens/s average over the pilot, because other jobs (`p3_reconstruction.py`, then `pytest tests/phase2/...`) were holding 1.2–2.1 GB of the 4 GB GPU. With the GPU free it was ~16 tokens/s, still with 36% of the model on the CPU (Ollama sizes the 4096-token context at 3.7 GB). At 5.5 tokens/s, labeling all 1,500 prompts would take ~20 h.

**Option raised by the user: run T0 labeling on Kaggle (T4, 16 GB).** This is valid if Kaggle runs the *same* model file and settings: Ollama with `qwen3:4b-q4_K_M` (digest `2bfd38a7daaf`, which the client checks), `think:false`, the same options and seed. Don't swap in fp16/vLLM: that would label a different model than the one the gateway serves. Latency/overhead (M6) and the live demo stay on the laptop, where the gateway runs. The run JSON records `hardware`. Needs: the repo reachable from Kaggle (GitHub push or a Kaggle dataset), internet on in the notebook, a thin notebook (install Ollama → pull model → `prepare_data.py --check` → labeling script), and possibly a lower `requires-python` if Kaggle's Python is older than 3.12.

**Still blocked:** paid pilot (no Claude credentials; needs your OK, cap $9.86, rough guess about $1). Then the full-labeling estimate and approval (end of M1).

**Next steps**
1. You: credentials (`ant auth login`, or `ANTHROPIC_API_KEY=` in `02-llm-router\.env`) + OK for the pilot.
2. `uv run scripts/run_pilot.py --systems T1,T2,T3,B-opus-low --submit` → `uv run scripts/estimate_cost.py` → report the full-labeling estimate and wait for approval.
3. M2: `scripts/label_tier.py` (wraps `label.run_system` for the 1,500 pool items) + a Kaggle notebook for T0 if you want to use Kaggle.

### 2026-12-07 — session 1 (cont.): M2 labeling script + Kaggle T0 notebook built; nothing labeled yet

**Done** (commit `bd4117e`)
- **`scripts/label_tier.py`** (M2): labels one system on a frozen split through the same `label.run_system` harness as the pilot. Defaults: T0–T3 on the 1,500-item pool, baselines (B-opus-low) on test. It loads splits with the new `data.load_frozen`, which checks every file's sha256 against `configs/splits.lock.json` and refuses on any mismatch. Paid systems only print a plan and cost cap unless `--submit` (or `--resume-batch <state file>` after an interrupted batch). `--limit N` makes a smoke run in `results/smoke/` (gitignored), never in `results/runs/`.
- **Paid-labeling dry runs (caps, not estimates: every reply at 16,000 tokens, batch prices):** T1 $6.01, T2 $6.01, T3 $240.53, B-opus-low $80.17. The real estimate comes from the paid pilot.
- **Smoke:** `label_tier.py --system T0 --limit 3` on the laptop: 3/3 rows written, `hardware` recorded as the GPU name from `nvidia-smi`. A smoke run, not a result.
- **`notebooks/kaggle_label_t0.ipynb`:** thin T4 runner. It gets the code (GitHub `REPO_URL`, or the source zip attached as a Kaggle dataset), runs `uv sync --frozen` (same lockfile, Python 3.12), installs Ollama **0.40.21** (the laptop's version), pulls `qwen3:4b-q4_K_M` (the client refuses any other digest than `2bfd38a7daaf`), rebuilds the data (`prepare_data.py` refuses if anything differs from the lock), runs pytest, repeats the 30-item T0 pilot as a check, labels all 1,500 pool items (checkpointed after every item, 3 attempts), and zips only the files written in that session into `t0_labels.zip`.
- **Source zip for Kaggle:** `data/kaggle/02-llm-router-src.zip` (gitignored), made with `git archive` from `bd4117e` with LF line endings plus a `SOURCE_COMMIT` file; `runlog.git_sha` reads that file when there's no `.git`, so the Kaggle run JSON records `bd4117edeedc-zip`. The notebook's code-discovery step was simulated locally on the zip; **the notebook itself has not run on Kaggle yet.**
- **Fixes:** `prepare_data.py` now refuses to write anything if the rebuilt pool or any split differs from the lock (`--force` to re-freeze) and never rewrites a matching lock; run files outside the repo get correct relative paths. 104 tests pass, ruff clean.

**Next steps**
1. You: run the notebook on Kaggle (it clones the public repo https://github.com/Kishore-iitr/cost-aware-llm-gateway, the `origin` of this repo; GPU T4 + Internet on → Save & Run All), download `t0_labels.zip`, unzip it into the repo root. Then Claude checks the run (n = 1,500, 0 errors, dataset sha256 = pool lock, model digest) and commits it.
2. You: Claude credentials (`ant auth login`, or `ANTHROPIC_API_KEY=` in `02-llm-router\.env`) + OK for the paid pilot (cap $9.86, rough guess about $1).
3. `run_pilot.py --systems T1,T2,T3,B-opus-low --submit` → `estimate_cost.py` → full-labeling estimate → your approval → `label_tier.py --system T1 --submit` (then T2, T3, B-opus-low).

### 2026-12-07 — session 1 (cont.): T0 labels done on Kaggle (M2, T0 part)

**Done**
- **T0 run `20261207-081635_T0`** (`results/runs/`): all 1,500 pool items, Kaggle Tesla T4, git `850d1b6` cloned from GitHub, Ollama 0.40.21, model digest `2bfd38a7daaf`, 7,809 s. From the run JSON: accuracy 1,082/1,500 = 0.721 (GSM8K 0.895, MATH-500 0.780, MMLU-Pro 0.557); no-answer rate 0.0073 (11 items); 0 errors; 10 max-token stops (8 MATH, 2 MMLU-Pro; none correct); mean output 250 tokens.
- From its per-item file, by split: train 581/800, val 142/200, **test 359/500** (GSM8K 115/133, MATH-500 126/167, MMLU-Pro 118/200).
- **Checks passed** (script in the session scratchpad, not committed): dataset sha256 = pool lock; ids and gold = the frozen pool; 0 errors; every metric in the run JSON recomputes from the rows; **re-grading all 1,500 replies on Windows gives the same verdict, prediction and rule as on Kaggle (Linux)**.
- **T4 check pilot `20261207-081003_pilot-T0`** (`results/pilot/`): same 30 train items as the laptop pilot; 22/30 on the T4 vs 20/30 on the laptop, same verdict on 26/30 (sampling at T=0.7 on different hardware).
- Kaggle run ids are in UTC; laptop run ids are in local time (IST).

**Open problem: 2 likely grader false negatives in MATH-500** (found by reading all wrong MATH-500 answers next to gold; the 42 wrong GSM8K answers are all real mistakes): `precalculus/452` (test) pred `\text{(E) Hyperbola}` vs gold `\text{(E)}`, and `prealgebra/1865` (train) pred `12^{\text{th}} \text{ grade}` vs gold `12`. Not fixed: changing what counts as correct is your call. If fixed, the grader change applies to every system and the stored replies get re-graded (no re-run); the T0 run would change by these 2 items. This review looked at test items, which must be said in the README if the grader changes.

**Next steps**
1. You: decide on the grader fix above.
2. You: Claude credentials + OK for the paid pilot (cap $9.86, rough guess about $1) → `estimate_cost.py` → approval → T1–T3 + B-opus-low labeling.

### 2026-12-07 — session 1 (cont.): grader fix (your OK) + T0 regrade

**Done**
- **Grader fix** (commit `65cffd8`, `src/llmrouter/grade.py`), MATH-500 only, same grader for every system: (1) ordinal suffixes right after a number (`12^{\text{th}}`, `12^{th}`, `12th`, …) are dropped before comparing, because math-verify read them as powers; a number followed by plain words gets the words as a `\text{}` unit, which math-verify already ignored. (2) When the gold is a single option letter (`\text{(E)}`; 3 MATH-500 items), the reply is graded on its one option letter (`(E) Hyperbola` → E); a reply naming two options is wrong. 13 new pytest cases (116 tests pass); all 500 MATH-500 golds still match themselves.
- **`scripts/regrade.py`**: re-grades stored replies with the current grader (no model calls), rewrites verdicts and metrics, and appends a `regrades` entry (date, grader sha, before/after, changed ids) to the run JSON. It refuses to write with uncommitted code. `--check` only reports.
- **T0 regraded** (`20261207-081635_T0`, grader `65cffd8`): 1,082 → **1,084/1,500 = 0.723** (MATH-500 0.780 → 0.784). Exactly the two flagged items flipped (wrong → right); one other row (`precalculus/819`) only changed its grade note. By split (from the per-item file): train 582/800, val 142/200, **test 360/500** (MATH-500 127/167). Both T0 pilots: no verdict changes (not rewritten).
- **Test-set disclosure (must go in the README):** the two cases were found by reading T0's wrong MATH-500 answers on the whole pool, which includes test items (`precalculus/452` is a test item). The fix is a grader correction applied to every system before any other system was labeled, not a tuning decision for any system.

**Next steps**
1. You: Claude credentials (`ant auth login`, or `ANTHROPIC_API_KEY=` in `02-llm-router\.env`) + OK for the paid pilot (cap $9.86, rough guess about $1).
2. `run_pilot.py --systems T1,T2,T3,B-opus-low --submit` → `estimate_cost.py` → full-labeling estimate → your approval → `label_tier.py --system T1 --submit` (then T2, T3, B-opus-low).

### 2026-12-07 — decision: nothing paid

**You decided: no paid services in this project** (no Claude API calls, no paid compute). Spent so far: $0; nothing paid has been called. This removes T1–T3 (Claude Haiku 5.5 low/high, Claude Opus 5.5) and B-opus-low as specified, so the paid pilot, `estimate_cost.py` and the paid labeling are cancelled. The harness, frozen splits, graders, Kaggle notebook and the T0 labels (Qwen3-4B, thinking off) are unaffected and reused.

**Proposed free redesign (waiting for your choice of models):** four tiers that all run locally on the laptop's 4 GB GPU, as a 2×2 of model size × reasoning, the same two axes as the original spec (model and effort): Qwen3-1.7B thinking off / on, Qwen3-4B thinking off (= current T0) / on. Labels on Kaggle T4 (free), live gateway on the laptop. "Cost" = measured GPU-seconds per request on a fixed GPU instead of dollars. Before any full labeling, a free 30-item pilot per new tier on Kaggle measures output length and time.

### 2026-12-07 — switched to free local tiers (your OK)

**Done**
- **Spec rewritten** (sections above the log): tiers `qwen1.7b`, `qwen4b`, `qwen1.7b-think`, `qwen4b-think` (Qwen3 {1.7B, 4B} Q4_K_M × thinking {off, on}, Ollama 0.40.21); cost = GPU-seconds on the laptop (input tokens × prefill s/token + output tokens × decode s/token, per-tier rates measured on the laptop → `configs/speed.yaml`, M2); B-opus-low replaced by B-nothink = tier `qwen4b`; paraphrases for the replay from Qwen3-4B; resume bullets rewritten with placeholders.
- **Config:** `configs/models.yaml` has the four tiers. Thinking tiers: Qwen3's thinking sampling (T 0.6, top_p 0.95, top_k 20, seed 0), `num_predict` 8,192 (thinking included), `num_ctx` 9,216. `qwen3:1.7b-q4_K_M` digest `8f68893c685c` (same file as the `qwen3:1.7b` already on the laptop; nothing downloaded).
- **Paid code removed:** Claude client, Batches/live paths, `pricing.py` + `pricing.yaml`, `estimate_cost.py` + `results/pilot/cost_estimate.md`, the `anthropic` dependency (lockfile updated), `ANTHROPIC_API_KEY` in `.env.example`. `tiers.py` accepts only Ollama tiers.
- **Harness:** thinking replies keep only the answer as `text`; Ollama's output token count includes thinking (it can't be split), so `thinking_tokens` is null for thinking tiers and the thinking length is kept as `meta.thinking_chars`. A reply cut off while thinking = no answer (wrong). `label_tier.py --workers N` (parallel requests to one Ollama server) and `--stop-at <unix time>` (exit code 3, resumable) for Kaggle's 12 h sessions; run JSON records `workers` and `items_from_earlier_sessions`. 118 tests pass (new fake-Ollama tests: thinking usage, cut-off reply, parallel checkpoint order, time-limit stop + resume, error retry). Ruff clean.
- **Renamed** run `20261207-081635_T0` → `20261207-081635_qwen4b` (same model and settings, checked against the config; `renamed_from` in the run JSON). Pilots keep their old `T0` names.
- **Smoke (laptop, 3 items each, not results):** all four tiers 3/3, 0 errors, 0 length stops. Mean output tokens: qwen1.7b 215, qwen1.7b-think 1,210, qwen4b 121, qwen4b-think 1,034. On the 4 GB GPU, qwen4b-think loads 47% on CPU at 9,216 context (qwen4b: 36% at 4,096); the 1.7B tiers run 100% on GPU.
- **Kaggle notebook** `notebooks/kaggle_label_tiers.ipynb` (replaces `kaggle_label_t0.ipynb`): clones the repo, one Ollama server per T4 with 4 parallel requests; GPU 0 labels `qwen1.7b` then `qwen1.7b-think`, GPU 1 labels `qwen4b-think`; stops starting items after 11 h; a second session resumes from the first one's output (attach it as input); outputs `tier_labels.zip`. Not yet run on Kaggle. Parallel requests can change individual samples compared with one-at-a-time runs (recorded as `workers`).

**Next steps**
1. Push to GitHub (the notebook clones it), then you run the notebook on Kaggle (GPU T4 x2, Internet on) and send `tier_labels.zip`; a second session may be needed for the thinking tiers.
2. Speed calibration on the laptop (GPU free): prefill/decode s/token per tier → `configs/speed.yaml`.
3. M3: router, λ sweep, B-random, oracle, frontier chart.

### 2026-12-11 — all code for M2 (rest) to M6 written; nothing run yet (your request)

You asked for every remaining code file now and to run them later, so **no pipeline script was run** and there are no new results. Only the unit tests and the linter ran: **166 tests pass, ruff clean.** Spent: $0.

**Kaggle persistence (your rule from project 01):** `src/llmrouter/hub.py` + `scripts/hub_sync.py` (check / push / pull, private HF dataset repo `<you>/cost-aware-llm-gateway-runs`). `label_tier.py --hub-sync` pushes the checkpoint every 10 min (and at a stop or error) and the run files when a tier finishes; `--skip-if-done`. The notebook needs a Kaggle secret `HF_TOKEN` with write access, pulls `results/` and `partial/` at the start (Run All resumes), and no longer makes a zip. It also labels the extra samples (`--seed 1/2` → systems `qwen1.7b-s1`, `-s2`, `qwen4b-s1`, `-s2`) on GPU 0 before `qwen1.7b-think`.

**New code, by milestone**
- **M2:** `scripts/calibrate_speed.py` (laptop, one request at a time, warm-up dropped, rates = ratio of sums of Ollama timings → `configs/speed.yaml` + a run record); `src/llmrouter/cost.py` (GPU-seconds; extra samples priced at their tier's rates).
- **M3:** `embed.py` (sentence-transformers bge-small-en-v1.5 on CPU, snapshot revision recorded, on-disk cache), `labels.py` (latest pool run per system, hash-checked), `router.py` (per-tier logistic regression, weights saved as JSON, numpy inference; argmax p_k − λ·cost_k, exact ties → cheaper), `evaluate.py` (curve, operating point, oracle, hull, cost-matched mix, escalation effects, AUROC/Brier, bootstrap and paired bootstrap), `experiment.py`, `records.py`. Scripts: `train_router.py` (train + val only), `eval_routing.py` (test: `single-<tier>`, `R`, `B-random`, `ORACLE`, `R+E`).
- **M4:** `src/llmrouter/gateway/` (FastAPI `/v1/chat/completions`, `/v1/models`, `/v1/router`, `/health`; x-quality; 3-sample check with seeds 0/1/2 run concurrently; headers x-cache, x-tier, x-routed-tier, x-escalated, x-gpu-seconds, x-latency-ms, x-overhead-ms; SQLite usage log), `configs/gateway.yaml`, `scripts/serve.py`. `consistency.py`: the answer keys used by both the gateway and the offline R+E evaluation.
- **M5:** `cache.py` (SQLite + numpy cosine, exact-repeat fast path; τ = null → exact only), `replay.py`, `scripts/make_paraphrases.py` (Qwen3-4B thinking off; a math paraphrase must keep the same numbers), `build_replay.py`, `sweep_cache.py` (τ chosen on val: highest hit rate with false-hit ≤ 1% in every ordering → `results/router/cache.json`), `replay_gateway.py` (the real app in-process over ASGI; base items answered from the labels, paraphrases and hard negatives generated live once and kept in `data/partial/replay-live_<split>.jsonl`).
- **M6:** `scripts/bench_latency.py` (per-tier and routed latency, overhead, concurrency 1 and 4), `scripts/demo.py` (Gradio slider + val curve), `scripts/make_report.py` (`results/summary.md` with 95% CIs and paired bootstrap, 4 figures, `results/resume_bullets.md`; a bullet value that is missing or whose claim fails stays a `{placeholder}`).
- Dependencies: `huggingface-hub` (main); groups `app` (fastapi, uvicorn, scikit-learn ≥ 1.10, sentence-transformers, matplotlib) and `demo` (gradio), on by default; the Kaggle notebook installs with `--no-group app --no-group demo`. `openai` in dev for the SDK test. `uv.lock` updated.

**Choices I made that you may want to change (none of them uses the test set)**
1. **R+E:** the same router, but its decision costs count the 3 samples plus the expected escalation (train means), and its λ is chosen again on val with the same rule as R.
2. **B-random:** the most accurate random mix of two neighbouring tiers on the upper hull with R's test cost (expected values per item, so no sampling noise). This is the strongest random baseline at that cost.
3. **Replay:** I read "the 500 test prompts × 2 orderings" as one stream of 1,000 requests (500 base + 250 exact repeats + 150 paraphrases + 100 hard negatives) replayed in 2 random orders, each from an empty cache. Counting the 500 base prompts twice would make half the stream exact repeats. The val replay is scaled (200 / 100 / 60 / 40) to choose τ. Hard negatives: MMLU-Pro options shuffled so the correct letter moves; math with one integer changed (+1 to +3). The new math gold is unknown, so any hit on it counts as false and it is left out of accuracy. A false hit is a hit served from another answer group.
4. **Cache:** only single-turn requests; the cache key and embedding come from the user message.
5. **Headline metrics:** the operating point comes from val. "Cost to match qwen4b-think on the test curve" is reported separately, as a reading of the chart.

**Next steps (in order; details in README "Run it")**
1. Push (your OK). Make a Hugging Face token with write access; add it as Kaggle secret `HF_TOKEN` and to `.env` on the laptop.
2. Kaggle: run `notebooks/kaggle_label_tiers.ipynb` (Run All again until every job is done), then `uv run scripts/hub_sync.py pull --remote results --local results` on the laptop; check and commit the label runs.
3. Laptop: `calibrate_speed.py` (GPU idle) → `train_router.py` → `eval_routing.py` → paraphrases (spot-check) → `build_replay.py` → `sweep_cache.py --split val` → `replay_gateway.py` → `serve.py` + `bench_latency.py` → `make_report.py`; README at the end (it must disclose the grader-fix test-set note from 2026-12-07).

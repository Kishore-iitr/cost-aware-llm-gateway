# 02 · Cost-aware LLM gateway: routing across models *and* reasoning effort

## Summary

An OpenAI-compatible gateway that picks, for every request, the cheapest **(model, reasoning-effort)** tier likely to answer correctly. There are four tiers: a free local 4-bit model on the laptop GPU, Claude Haiku 5.5 at low and at high effort, and Claude Opus 5.5.

What makes it more than a basic router:

1. **Four tiers, including effort levels.** Most routers pick between two models. This one also routes over *how hard a model thinks*, which is a real lever on current models.
2. **An oracle upper bound.** For every test prompt we know the cheapest tier that gets it right, so the result reads "the router captures X% of the savings that are possible at all", not just "it saved money".
3. **A free second check for the local tier.** When the router picks the local model, the gateway samples it 3 times. If the answers disagree, the request escalates to a paid tier. This uses only local GPU time.
4. **One quality knob.** An `x-quality` header (0–1) moves the gateway along the cost-quality curve. The demo shows cost and accuracy changing live as you drag a slider.
5. **A semantic cache tested against adversarial near-duplicates.** The same question with changed numbers must *not* hit the cache.

Headline: *"matches Claude Opus 5.5 accuracy at X% of its cost, and captures Y% of the oracle's possible savings."*

## Why this gets you hired

- LLM cost is a top concern for every company running LLMs. A gateway with routing, caching, measured savings and an explicit quality/cost knob is exactly what platform teams build.
- Shows backend engineering (FastAPI, async, OpenAI-compatible API), applied ML (calibrated per-tier classifiers, decision rules), and rigorous evaluation (oracle bound, cost-matched baselines, the "just lower the effort" baseline).

## What you build

```
client (OpenAI SDK) ──> FastAPI /v1/chat/completions   [header x-quality: 0.0–1.0]
   1. semantic cache: bge-small embedding → nearest stored prompt; cosine ≥ τ_cache → cached answer
   2. router: embedding → per-tier logistic regression → p_k = P(tier k answers correctly)
              choose k maximizing  p_k − λ·cost_k,   λ = f(x-quality)  (mapping fitted on val)
   3. tiers:  T0 local Qwen3-4B Q4_K_M (Ollama, thinking off)       $0
              T1 claude-haiku-5-5, effort low
              T2 claude-haiku-5-5, effort high
              T3 claude-opus-5-5,  effort medium (its default)
   4. if T0 chosen: sample 3 local answers; disagreement → escalate to the best paid tier
   5. store in cache; log tier, escalation, tokens, cost, latency
response headers: x-cache, x-tier, x-escalated, x-cost-usd, x-latency-ms
```

## Systems compared (500-prompt frozen test set)

| ID | System | Role |
|---|---|---|
| T0 … T3 | Each tier alone | Single-model baselines (T3 = quality reference) |
| B-opus-low | `claude-opus-5-5` at **low** effort, alone | The simplest cost cut a team would try first. The router must beat it to be worth building. |
| B-random | Random tier choice, matched to the router's cost | Shows the router learned something |
| **R** | Learned router, λ swept → a curve; operating point chosen on val | Main result |
| R+E | R + local 3-sample escalation | Improvement 2 |
| R+E+C | R+E + semantic cache, on the traffic replay | Full gateway |
| ORACLE | Cheapest tier that is correct, per prompt (uses test labels) | Upper bound, for the "share of possible savings" metric only |

## Metrics

| Metric | Definition |
|---|---|
| **Accuracy** | Auto-graded: final-number match (GSM8K, MATH-500), letter match (MMLU-Pro) |
| **Cost per 1k requests** | Logged usage × price, **including thinking tokens**; T0 = $0 marginal |
| **Cost to match T3** | Lowest cost on the router curve with accuracy ≥ T3's (headline) |
| **Oracle savings captured** | At T3-level accuracy: (T3 cost − router cost) ÷ (T3 cost − oracle cost) |
| Tier mix | % of requests per tier at the chosen operating point |
| Router quality | Per-tier AUROC and calibration (Brier score) on test |
| Escalation precision / recall | Of escalated local answers, % that were actually wrong; of wrong local answers, % caught |
| Latency | p50/p95 end-to-end per tier; gateway overhead (cache + router) in ms |
| Cache hit rate / **false-hit rate** | On the replay; false hit = cached answer is wrong for the new question |
| Quality-knob range | Cost per 1k and accuracy at x-quality = 0, 0.5, 1 |

## Data

- **Prompt pool (1,500, stratified):** GSM8K test (400, `openai/gsm8k`), MATH-500 (all 500, `HuggingFaceH4/MATH-500`), MMLU-Pro (600 sampled across subjects, `TIGER-Lab/MMLU-Pro`). This gives a real spread from easy to hard.
- **Splits by source item id:** 800 train / 200 val / **500 test (frozen)**. All choices (λ mapping, τ_cache, operating point) are made on val.
- **Labels:** run all four tiers on all 1,500 prompts.
  - T0 runs locally (overnight on the RTX 3050).
  - Paid tiers use the **Message Batches API**, which is 50% cheaper and fine because labeling isn't latency-sensitive.
  - Run B-opus-low on the test set only.
- **Cache traffic replay (1,500 requests):** the 500 test prompts × 2 orderings, plus:
  - 250 exact repeats;
  - 150 paraphrases (generated with `claude-haiku-5-5`, spot-checked);
  - 100 **hard negatives**: the same problem with changed numbers or options, where the cached answer would be wrong.

## Stack

FastAPI + uvicorn, httpx (async), Ollama (OpenAI-compatible at `http://localhost:11434/v1`), the `anthropic` SDK (Messages + Batches; load the `claude-api` skill before writing it), sentence-transformers (`BAAI/bge-small-en-v1.5`), scikit-learn, SQLite cache store, numpy, an async load script, matplotlib, Gradio (quality-slider demo), pytest.

## Compute and cost

- Laptop only. If Qwen3-4B is too slow on 4 GB, use Qwen3-1.7B (or project 01's model later) and record the change.
- **Pilot first:** run 30 prompts per paid tier, measure the real tokens (thinking included), and give the user a cost estimate for the full labeling before running it.
- Rough expectation with batch pricing: Haiku tiers ≈ $1–3 in total; Opus 5.5 (medium) on 1,500 prompts ≈ $20–40; B-opus-low on 500 test prompts ≈ $3–6; serving demos and the replay ≈ $2–5. **Total ≈ $25–55.**

## Milestones

| # | Milestone | Done when | Est. |
|---|---|---|---|
| M0 | Setup: uv project, git, layout from CLAUDE.md, Ollama model pulled, configs (tiers, prices) | `ollama run` works; tier config loads | 0.5 d |
| M1 | Prompt pool, answer extractors + graders (unit-tested on 30 hand cases), splits frozen; **pilot 30 prompts per paid tier → cost estimate → user approval** | Splits hashed; pilot tokens logged; user OK in the Progress log | 2 d |
| M2 | Label all tiers (T0 local; T1–T3 via Batches) + B-opus-low on test | One run JSON per tier with per-item JSONL | 2 d (+ run time) |
| M3 | Per-tier router, λ sweep, B-random, oracle, frontier chart; choose the operating point on val | Frontier chart; R run JSON; oracle-savings metric | 2–3 d |
| M4 | Gateway service: tiers, decision rule, x-quality mapping, local escalation (R+E), headers, usage logging, tests | `openai` client works through the gateway; R+E run JSON | 3 d |
| M5 | Semantic cache + replay + τ_cache sweep on val (false-hit ≤ 1%) | R+E+C run JSON; hit/false-hit chart | 2 d |
| M6 | Latency/load benchmark, Gradio quality-slider demo, README, charts | README "done" list checked | 2 d |

## Charts for the README

1. **Accuracy vs. cost per 1k (log x-axis):** the router curve, the four tiers, B-opus-low, B-random and ORACLE as points, with the chosen operating point marked. This is the headline chart.
2. Tier mix per dataset at the operating point (stacked bars: easy GSM8K mostly T0/T1, hard MATH mostly T2/T3).
3. Escalation: local accuracy before and after the 3-sample check.
4. Cache hit rate and false-hit rate vs. τ_cache.

## Resume bullets (filled in by `make_report.py`)

- Built an OpenAI-compatible LLM gateway that routes each request across 4 model/reasoning-effort tiers (local 4-bit model, Claude Haiku 5.5 low/high effort, Claude Opus 5.5), matching Opus accuracy ({R_acc}% vs. {T3_acc}%) at {cost_pct_of_T3}% of its cost on a 500-prompt held-out benchmark.
- The learned router captures {oracle_captured}% of the oracle's possible savings and beats cost-matched random routing by {delta_vs_random} pts and Opus-at-low-effort by {delta_vs_opus_low} pts at equal or lower cost; a free local self-consistency check catches {esc_recall}% of local-model errors.
- Semantic cache serves {hit_rate}% of replayed traffic with a {false_hit}% false-hit rate on adversarial near-duplicates; gateway overhead p95 {overhead_p95} ms; one `x-quality` knob spans ${cost_q0}–${cost_q1} per 1k requests.

## Pitfalls

- **Thinking tokens are output tokens.** Leaving them out makes the Haiku/Opus costs look far too low.
- **Leakage:** split by source item id. Paraphrases and hard negatives come only from test items and are used only in the replay.
- **The oracle uses test labels.** It's an upper bound for reporting, never a decision rule.
- **Grader bugs move every number.** Unit-test the extractors (`\boxed{}`, "The answer is …", lone letters, units).
- API answers vary from run to run (sampling parameters can't be set). Label each tier once; note it in the README. Don't claim differences smaller than the CI.
- Ollama warm-up: drop the first requests when measuring latency.

## Out of scope

Streaming responses, multi-tenant auth, Kubernetes, more than four tiers, online/bandit learning (a possible follow-up).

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

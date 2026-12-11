"""M2: measure each tier's prefill and decode speed on the laptop -> configs/speed.yaml.

    uv run scripts/calibrate_speed.py                      # all four tiers, 15 prompts each
    uv run scripts/calibrate_speed.py --tiers qwen1.7b qwen4b --n 9

Run on the laptop (the serving GPU) with nothing else on the GPU: close other GPU programs and
make sure no other Ollama model is loaded. Requests go one at a time with each tier's own
options (thinking, num_ctx, num_predict), so the rates include the CPU offload that
qwen4b-think needs in 4 GB. The first --warmup requests per tier load the model and are
dropped. Prompts: --n train items (equal per source, fixed hash order); never val or test.

Rates are ratios of sums over the measured requests (Ollama's own timings):
    prefill s/token = sum(prompt_eval_duration) / sum(prompt_eval_count)
    decode  s/token = sum(eval_duration) / sum(eval_count)     (thinking included)

Writes configs/speed.yaml (used by every cost number) and a record in results/runs.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

import numpy as np
import yaml
from dotenv import load_dotenv

from llmrouter import CONFIGS, DATA, RESULTS, ROOT
from llmrouter.clients.ollama import OllamaTier
from llmrouter.data import hash_key, items_sha256, load_frozen
from llmrouter.label import gpu_name
from llmrouter.prompts import messages
from llmrouter.runlog import (
    git_sha,
    make_run_id,
    package_versions,
    python_version,
    utc_now,
    write_json,
    write_jsonl,
)
from llmrouter.tiers import load_systems, tier_ids


def pick_items(n: int, warmup: int) -> list[dict]:
    """n + warmup train items, equal per source, fixed order."""
    train = load_frozen("train", DATA, CONFIGS / "splits.lock.json")
    by_src: dict[str, list[dict]] = {}
    for it in sorted(train, key=lambda it: hash_key("speed", it["id"])):
        by_src.setdefault(it["source"], []).append(it)
    total = n + warmup
    out, i = [], 0
    while len(out) < total:
        for src in sorted(by_src):
            if len(out) < total and i < len(by_src[src]):
                out.append(by_src[src][i])
        i += 1
    return out


def gpu_snapshot() -> str | None:
    try:
        return subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=tier_ids())
    ap.add_argument("--n", type=int, default=15, help="measured prompts per tier")
    ap.add_argument("--warmup", type=int, default=2, help="dropped prompts per tier")
    ap.add_argument("--no-write", action="store_true", help="don't overwrite configs/speed.yaml")
    args = ap.parse_args()
    load_dotenv()

    systems = load_systems()
    items = pick_items(args.n, args.warmup)
    run_id = make_run_id("speed-calibration")
    started, t_start = utc_now(), time.perf_counter()
    gpu_before = gpu_snapshot()
    print(f"GPU before: {gpu_before}  (should be idle)")

    rows, rates, ollama_info = [], {}, {}
    for tid in args.tiers:
        tier = systems[tid]
        client = OllamaTier(tier)
        digest = client.digest()
        if tier.ollama_digest and digest != tier.ollama_digest:
            print(f"{tid}: installed digest {digest} != config {tier.ollama_digest}; stopping")
            return 1
        ollama_info = {"version": client.version()}
        measured = []
        for i, it in enumerate(items):
            comp = client.complete(messages(it))
            if comp.error:
                print(f"{tid}: {it['id']}: {comp.error}; stopping")
                return 1
            row = {
                "tier": tid,
                "id": it["id"],
                "source": it["source"],
                "warmup": i < args.warmup,
                "input_tokens": comp.usage["input_tokens"],
                "output_tokens": comp.usage["output_tokens"],
                "prompt_eval_s": comp.meta["prompt_eval_s"],
                "eval_s": comp.meta["eval_s"],
                "load_s": comp.meta["load_s"],
                "latency_s": comp.latency_s,
                "stop_reason": comp.stop_reason,
            }
            rows.append(row)
            if not row["warmup"]:
                measured.append(row)
            print(
                f"{tid} {i + 1}/{len(items)} {'(warm-up) ' if row['warmup'] else ''}"
                f"in {row['input_tokens']} out {row['output_tokens']} "
                f"prefill {row['prompt_eval_s']:.2f}s decode {row['eval_s']:.1f}s"
            )
        n_in = sum(r["input_tokens"] for r in measured)
        n_out = sum(r["output_tokens"] for r in measured)
        rates[tid] = {
            "prefill_s_per_token": sum(r["prompt_eval_s"] for r in measured) / max(n_in, 1),
            "decode_s_per_token": sum(r["eval_s"] for r in measured) / max(n_out, 1),
            "n_requests": len(measured),
            "input_tokens": n_in,
            "output_tokens": n_out,
            "decode_s_per_token_p50_request": float(
                np.median([r["eval_s"] / max(r["output_tokens"], 1) for r in measured])
            ),
        }
        print(
            f"{tid}: prefill {1 / max(rates[tid]['prefill_s_per_token'], 1e-12):.0f} tok/s, "
            f"decode {1 / max(rates[tid]['decode_s_per_token'], 1e-12):.1f} tok/s"
        )

    hardware = f"{gpu_name() or 'unknown GPU'} (Ollama, laptop)"
    out_dir = RESULTS / "runs"
    per_item = out_dir / f"{run_id}.items.jsonl"
    record = {
        "run_id": run_id,
        "system_id": "speed-calibration",
        "description": "Prefill/decode seconds per token per tier, one request at a time",
        "config": {
            "tiers": {t: systems[t].to_dict() for t in args.tiers},
            "n": args.n,
            "warmup": args.warmup,
            "ollama": ollama_info,
            "gpu_before": gpu_before,
        },
        "git_sha": git_sha(ROOT),
        "dataset": {
            "name": "router-pool",
            "split": "train",
            "n": len(items),
            "sha256": items_sha256(items),
        },
        "metrics": {"rates": rates},
        "per_item_file": f"results/runs/{per_item.name}",
        "usage": {
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
        },
        "cost_usd": 0.0,
        "hardware": hardware,
        "software": {"python": python_version(), **package_versions(["httpx"])},
        "started_at": started,
        "duration_s": time.perf_counter() - t_start,
        "notes": "",
    }
    write_jsonl(per_item, rows)
    write_json(out_dir / f"{run_id}.json", record)
    print(f"wrote {out_dir / (run_id + '.json')}")
    if not args.no_write:
        old = {}
        if (CONFIGS / "speed.yaml").exists():
            old = yaml.safe_load((CONFIGS / "speed.yaml").read_text(encoding="utf-8")) or {}
        tiers = {**(old.get("tiers") or {}), **rates}
        speed = {
            "note": "Written by scripts/calibrate_speed.py; do not edit by hand.",
            "hardware": hardware,
            "ollama_version": ollama_info.get("version"),
            "run_ids": sorted({*(old.get("run_ids") or []), run_id}),
            "tiers": tiers,
        }
        (CONFIGS / "speed.yaml").write_text(
            yaml.safe_dump(speed, sort_keys=False), encoding="utf-8", newline="\n"
        )
        print(f"wrote {CONFIGS / 'speed.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

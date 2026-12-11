"""M4: run the gateway on the laptop (OpenAI-compatible, http://127.0.0.1:8000/v1).

    uv run scripts/serve.py                       # settings from configs/gateway.yaml
    uv run scripts/serve.py --no-cache --no-escalation --port 8001

Needs Ollama running with both Qwen3 models, results/router/router.json (train_router.py) and,
for GPU-second numbers at the calibrated rates, configs/speed.yaml (calibrate_speed.py).

Client example (no API key is checked; any string works):
    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
    r = client.chat.completions.with_raw_response.create(
        model="auto", messages=[{"role": "user", "content": "What is 17 * 23?"}],
        extra_headers={"x-quality": "0.5"})
    print(r.headers["x-tier"], r.headers["x-gpu-seconds"], r.parse().choices[0].message.content)
"""

from __future__ import annotations

import argparse

import uvicorn
from dotenv import load_dotenv

from llmrouter.experiment import gateway_config
from llmrouter.gateway import create_app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-escalation", action="store_true")
    ap.add_argument("--tau", type=float, help="override the cache threshold")
    ap.add_argument("--cache-db", help="override the cache file (e.g. a fresh one per run)")
    args = ap.parse_args()
    load_dotenv()

    cfg = gateway_config()
    if args.no_cache:
        cfg["cache"]["enabled"] = False
    if args.no_escalation:
        cfg["escalation"]["enabled"] = False
    if args.tau is not None:
        cfg["cache"]["tau"] = args.tau
    if args.cache_db:
        cfg["cache"]["db"] = args.cache_db
    app = create_app(cfg)
    gw = app.state.gateway
    print(
        f"tiers {gw.router.tiers}; escalation {'on' if gw.escalation else 'off'}; cache "
        f"{'off' if gw.cache is None else f'on (tau {gw.cache.tau}, {len(gw.cache)} entries)'}"
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

"""FastAPI app: POST /v1/chat/completions (OpenAI-compatible, non-streaming).

Per request:
  1. cache    single-turn requests only: exact repeat, else nearest stored prompt (cosine >= tau)
  2. router   model "auto": p_k from the embedding, tier = argmax p_k - lambda * cost_k, with
              lambda from the x-quality header (0-1; no header = the val operating point)
              model "<tier id>": that tier, no routing and no escalation
  3. tier     Ollama; a routed thinking-off tier is sampled 3 times (seeds 0, 1, 2) and the
              request escalates to qwen4b-think when the answers disagree
  4. store the answer in the cache; log tier, tokens, GPU-seconds and latency

Response headers: x-cache, x-tier (tier that wrote the answer), x-routed-tier, x-escalated,
x-gpu-seconds, x-latency-ms, x-overhead-ms (gateway time not spent waiting for Ollama).
Client sampling parameters (temperature, max_tokens, ...) are ignored: each tier has fixed
settings (configs/models.yaml), as in the evaluation.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .. import ROOT
from ..cache import SemanticCache
from ..consistency import agree, answer_key, infer_kind
from ..cost import base_tier, gpu_seconds
from ..embed import features
from ..experiment import CACHE_FILE, gateway_config
from ..router import RouterModel, choose
from ..tiers import load_systems
from .usage import UsageLog


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # [{"type": "text", "text": ...}, ...]
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else str(content)


def _error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def resolve_tau(cfg: dict) -> float | None:
    tau = (cfg.get("cache") or {}).get("tau")
    if tau is None and CACHE_FILE.exists():
        tau = json.loads(CACHE_FILE.read_text(encoding="utf-8")).get("tau")
    return tau


class Gateway:
    def __init__(self, cfg, router, embedder, backend, cache, usage, rates):
        self.cfg = cfg
        self.router = router
        self.embedder = embedder
        self.backend = backend
        self.cache = cache
        self.usage = usage
        self.rates = rates or {}
        self.systems = load_systems()
        esc = cfg.get("escalation") or {}
        self.escalation = bool(esc.get("enabled"))
        self.n_samples = int(esc.get("n_samples", 3))
        self.top = esc.get("escalate_to") or cfg.get("reference_tier")

    def gpu_s(self, tier_id: str, comp) -> float:
        u = comp.usage or {}
        rates = self.rates.get(base_tier(tier_id))
        if rates:
            return gpu_seconds(rates, u.get("input_tokens"), u.get("output_tokens"))
        meta = comp.meta or {}  # no calibration yet: Ollama's own timings
        return float(meta.get("prompt_eval_s", 0.0) + meta.get("eval_s", 0.0))

    async def handle(self, body: dict, quality: float | None) -> tuple[int, dict, dict]:
        t0 = time.perf_counter()
        model = body.get("model") or "auto"
        msgs = [
            {"role": m.get("role", "user"), "content": _text(m.get("content"))}
            for m in body.get("messages") or []
        ]
        users = [m for m in msgs if m["role"] == "user"]
        if not users:
            raise ValueError("messages must contain a user message")
        if body.get("stream"):
            raise ValueError("streaming is not supported")
        if model != "auto" and model not in self.router.tiers:
            raise ValueError(f"model must be 'auto' or one of {self.router.tiers}")
        prompt = users[-1]["content"]
        cacheable = self.cache is not None and len(msgs) == 1

        emb = (await asyncio.to_thread(self.embedder.encode, [prompt]))[0]
        if cacheable:
            hit = self.cache.lookup(prompt, emb)
            if hit is not None:
                payload, sim, kind = hit
                latency_ms = (time.perf_counter() - t0) * 1000
                resp = json.loads(json.dumps(payload))
                source_id = resp["id"]
                resp["id"] = f"chatcmpl-{uuid.uuid4().hex}"
                resp["created"] = int(time.time())
                resp["gateway"].update(
                    {
                        "cache": kind,
                        "cache_similarity": sim,
                        "cache_source_id": source_id,
                        "escalated": False,
                        "gpu_seconds": 0.0,
                        "calls": [],
                        "latency_ms": latency_ms,
                        "overhead_ms": latency_ms,
                    }
                )
                self.usage.log(
                    request_id=resp["id"],
                    model=model,
                    routed_tier=resp["gateway"]["tier"],
                    served_by=resp["model"],
                    escalated=0,
                    cache=kind,
                    quality=quality,
                    n_calls=0,
                    input_tokens=0,
                    output_tokens=0,
                    gpu_seconds=0.0,
                    latency_ms=latency_ms,
                    overhead_ms=latency_ms,
                )
                return 200, resp, self._headers(resp)

        lam, p = None, None
        if model == "auto":
            X = features(np.asarray(emb)[None, :], [prompt])
            P = self.router.proba(X)
            lam = self.router.lam_for_quality(quality, self.escalation)
            k = int(choose(P, self.router.decision_costs(self.escalation), lam)[0])
            tier_id = self.router.tiers[k]
            p = {t: float(P[0, i]) for i, t in enumerate(self.router.tiers)}
        else:
            tier_id = model
        tier = self.systems[tier_id]

        t_backend = time.perf_counter()
        calls: list[tuple[str, int | None, object]] = []
        escalated = False
        if model == "auto" and self.escalation and not tier.think:
            seeds = list(range(self.n_samples))
            samples = await asyncio.gather(
                *[self.backend.complete(tier, msgs, seed=s) for s in seeds]
            )
            calls += [(tier_id, s, c) for s, c in zip(seeds, samples, strict=True)]
            kind, n_opt = infer_kind(prompt)
            keys = [answer_key(c.text, kind, n_opt) for c in samples]
            if agree(keys):
                served_id, served = tier_id, samples[0]
            else:
                escalated = True
                served_id = self.top
                served = await self.backend.complete(self.systems[self.top], msgs)
                calls.append((self.top, None, served))
        else:
            served_id, served = tier_id, await self.backend.complete(tier, msgs)
            calls.append((tier_id, None, served))
        backend_ms = (time.perf_counter() - t_backend) * 1000

        gpu_total = sum(self.gpu_s(t, c) for t, _, c in calls)
        u = served.usage or {}
        resp = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": served_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": served.text or ""},
                    "finish_reason": "length" if served.stop_reason == "length" else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": int(u.get("input_tokens") or 0),
                "completion_tokens": int(u.get("output_tokens") or 0),
                "total_tokens": int((u.get("input_tokens") or 0) + (u.get("output_tokens") or 0)),
            },
            "gateway": {
                "tier": tier_id,
                "served_by": served_id,
                "escalated": escalated,
                "cache": "miss" if cacheable else "off",
                "quality": quality,
                "lambda": lam,
                "p": p,
                "gpu_seconds": gpu_total,
                "calls": [
                    {
                        "tier": t,
                        "seed": s,
                        "input_tokens": (c.usage or {}).get("input_tokens"),
                        "output_tokens": (c.usage or {}).get("output_tokens"),
                        "gpu_seconds": self.gpu_s(t, c),
                        "error": c.error,
                    }
                    for t, s, c in calls
                ],
            },
        }
        status = 200
        if served.error:
            status = 502
            resp = {"error": {"message": f"{served_id}: {served.error}", "type": "upstream_error"}}
        elif cacheable and served.text:
            self.cache.store(prompt, emb, resp)
        latency_ms = (time.perf_counter() - t0) * 1000
        overhead_ms = latency_ms - backend_ms
        if status == 200:
            resp["gateway"]["latency_ms"] = latency_ms
            resp["gateway"]["overhead_ms"] = overhead_ms
        self.usage.log(
            request_id=resp.get("id"),
            model=model,
            routed_tier=tier_id,
            served_by=served_id,
            escalated=int(escalated),
            cache="miss" if cacheable else "off",
            quality=quality,
            **{"lambda": lam},
            n_calls=len(calls),
            input_tokens=sum(int((c.usage or {}).get("input_tokens") or 0) for _, _, c in calls),
            output_tokens=sum(int((c.usage or {}).get("output_tokens") or 0) for _, _, c in calls),
            gpu_seconds=gpu_total,
            latency_ms=latency_ms,
            overhead_ms=overhead_ms,
            error=served.error,
        )
        headers = (
            self._headers(resp)
            if status == 200
            else {"x-tier": served_id, "x-latency-ms": f"{latency_ms:.1f}"}
        )
        return status, resp, headers

    @staticmethod
    def _headers(resp: dict) -> dict:
        g = resp["gateway"]
        return {
            "x-cache": g["cache"],
            "x-tier": g["served_by"],
            "x-routed-tier": g["tier"],
            "x-escalated": "1" if g["escalated"] else "0",
            "x-gpu-seconds": f"{g['gpu_seconds']:.4f}",
            "x-latency-ms": f"{g['latency_ms']:.1f}",
            "x-overhead-ms": f"{g['overhead_ms']:.2f}",
        }


def create_app(
    cfg: dict | None = None,
    *,
    router: RouterModel | None = None,
    embedder=None,
    backend=None,
    cache: SemanticCache | None | bool = True,
    usage: UsageLog | None = None,
    rates: dict | None = None,
) -> FastAPI:
    """Build the app. Anything not passed is loaded from configs/gateway.yaml (tests pass
    fakes). cache=False turns the cache off."""
    cfg = cfg or gateway_config()
    if router is None:
        router = RouterModel.load(ROOT / cfg["router"])
    if embedder is None:
        from ..embed import Embedder

        e = cfg["embedder"]
        embedder = Embedder(e["model"], e.get("revision") or router.meta["embedder"]["revision"])
    if backend is None:
        from .backend import OllamaBackend

        backend = OllamaBackend(cfg.get("ollama_base_url"))
    if cache is True:
        c = cfg.get("cache") or {}
        cache = (
            SemanticCache(ROOT / c["db"] if c.get("db") else None, embedder.dim, resolve_tau(cfg))
            if c.get("enabled")
            else None
        )
    elif cache is False:
        cache = None
    if usage is None:
        usage = UsageLog(ROOT / cfg["usage_db"] if cfg.get("usage_db") else None)
    if rates is None:
        try:
            from ..cost import load_rates

            rates = load_rates()
        except Exception:  # noqa: BLE001 - no calibration yet: Ollama timings are used
            rates = {}

    gw = Gateway(cfg, router, embedder, backend, cache, usage, rates)
    app = FastAPI(title="cost-aware LLM gateway", version="0.1.0")
    app.state.gateway = gw

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "tiers": router.tiers,
            "cache_entries": len(cache) if cache is not None else None,
            "cache_tau": cache.tau if cache is not None else None,
            "escalation": gw.escalation,
        }

    @app.get("/v1/models")
    async def models():
        ids = ["auto", *router.tiers]
        return {
            "object": "list",
            "data": [{"id": i, "object": "model", "owned_by": "local"} for i in ids],
        }

    @app.get("/v1/router")
    async def router_info():
        return {
            "tiers": router.tiers,
            "escalation": gw.escalation,
            "costs": router.decision_costs(gw.escalation).tolist(),
            "lambda_op": router.lambda_op_escalation if gw.escalation else router.lambda_op,
            "quality_table": router.quality_table_escalation
            if gw.escalation and router.quality_table_escalation
            else router.quality_table,
            "val": router.meta.get("val"),
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "body must be JSON")
        q = request.headers.get("x-quality")
        quality = None
        if q is not None:
            try:
                quality = float(q)
            except ValueError:
                return _error(400, "x-quality must be a number between 0 and 1")
            if not 0.0 <= quality <= 1.0:
                return _error(400, "x-quality must be a number between 0 and 1")
        try:
            status, resp, headers = await gw.handle(body, quality)
        except ValueError as e:
            return _error(400, str(e))
        return JSONResponse(resp, status_code=status, headers=headers)

    return app

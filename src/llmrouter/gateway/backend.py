"""Async Ollama backend for the gateway (same request body and reply parsing as labeling)."""

from __future__ import annotations

import os
import time

import httpx

from ..clients import Completion
from ..clients.ollama import build_payload, parse_response
from ..tiers import Tier


class OllamaBackend:
    def __init__(self, base_url: str | None = None, timeout_s: float = 1800.0):
        self.base_url = (
            base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
        ).rstrip("/")
        self.http = httpx.AsyncClient(timeout=timeout_s)

    async def complete(
        self, tier: Tier, messages: list[dict], seed: int | None = None
    ) -> Completion:
        overrides = {} if seed is None else {"seed": seed}
        t0 = time.perf_counter()
        try:
            r = await self.http.post(
                f"{self.base_url}/api/chat", json=build_payload(tier, messages, **overrides)
            )
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError) as e:
            return Completion(
                None,
                None,
                latency_s=time.perf_counter() - t0,
                error=f"{type(e).__name__}: {e}"[:300],
            )
        return parse_response(tier, data, time.perf_counter() - t0)

    async def aclose(self) -> None:
        await self.http.aclose()

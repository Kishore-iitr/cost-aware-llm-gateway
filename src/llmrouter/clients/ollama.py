"""Every tier: a local model through Ollama's native /api/chat.

The native API (not the /v1 OpenAI-compatible path) is used because it takes `think`,
`num_ctx` and `top_k` per request and returns exact token counts and timings.

With `think: true` the reply has a separate `thinking` field; only `content` (the answer) is
graded and stored. Ollama's `eval_count` covers thinking + answer and does not split them, so
`thinking_tokens` is None for thinking tiers (unknown), 0 for thinking-off tiers, and the
thinking length is kept as a character count in `meta`.
"""

from __future__ import annotations

import os
import time

import httpx

from ..tiers import Tier
from . import Completion


def build_payload(tier: Tier, messages: list[dict], **option_overrides) -> dict:
    """Request body for /api/chat (also used by the gateway's async backend)."""
    return {
        "model": tier.model,
        "messages": messages,
        "think": bool(tier.think),
        "stream": False,
        "keep_alive": "30m",
        "options": {**tier.options, **option_overrides},
    }


def parse_response(tier: Tier, data: dict, latency_s: float) -> Completion:
    """Turn an /api/chat reply into a Completion (token counts, timings, answer text)."""
    msg = data.get("message") or {}
    usage = {
        "input_tokens": int(data.get("prompt_eval_count") or 0),
        "output_tokens": int(data.get("eval_count") or 0),  # thinking included
        "thinking_tokens": None if tier.think else 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }
    ns = 1e-9
    meta = {
        "load_s": (data.get("load_duration") or 0) * ns,
        "prompt_eval_s": (data.get("prompt_eval_duration") or 0) * ns,
        "eval_s": (data.get("eval_duration") or 0) * ns,
    }
    thinking = msg.get("thinking") or ""
    if tier.think:
        meta["thinking_chars"] = len(thinking)
    elif thinking:
        meta["thinking_present"] = True  # should not happen with think=false
    content = msg.get("content") or None  # cut off while thinking -> no answer
    return Completion(content, data.get("done_reason"), usage, latency_s, meta=meta)


class OllamaTier:
    def __init__(self, tier: Tier, base_url: str | None = None, timeout_s: float = 1800.0):
        if tier.provider != "ollama":
            raise ValueError(tier)
        self.tier = tier
        self.base_url = (
            base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
        ).rstrip("/")
        self.http = httpx.Client(timeout=timeout_s)

    def payload(self, messages: list[dict], **option_overrides) -> dict:
        return build_payload(self.tier, messages, **option_overrides)

    def complete(self, messages: list[dict], **option_overrides) -> Completion:
        t0 = time.perf_counter()
        try:
            r = self.http.post(
                f"{self.base_url}/api/chat", json=self.payload(messages, **option_overrides)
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
        return parse_response(self.tier, data, time.perf_counter() - t0)

    def version(self) -> str | None:
        try:
            return self.http.get(f"{self.base_url}/api/version").json().get("version")
        except (httpx.HTTPError, ValueError):
            return None

    def digest(self) -> str | None:
        """Short digest of the installed model, to compare with configs/models.yaml."""
        try:
            for m in self.http.get(f"{self.base_url}/api/tags").json().get("models", []):
                if m.get("name") == self.tier.model or m.get("model") == self.tier.model:
                    return (m.get("digest") or "")[:12]
        except (httpx.HTTPError, ValueError):
            return None
        return None

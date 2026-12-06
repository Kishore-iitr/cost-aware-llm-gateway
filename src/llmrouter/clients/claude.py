"""T1-T3 (and B-opus-low): Claude through the Messages API (live) or Message Batches API.

Request shape is identical in both modes: adaptive thinking, `output_config.effort` from the
tier, no system prompt, no sampling parameters (the API rejects them), no server-side
`fallbacks` (the Batches API rejects it, and a fallback model would answer in the tier's place).

Usage is logged per item: input, output (includes thinking), thinking (breakdown), cache
read/write tokens. A refusal (`stop_reason == "refusal"`) is graded as "no answer".
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from ..tiers import Tier
from . import Completion

_CUSTOM_ID_RE = re.compile(r"[^A-Za-z0-9_-]")


def custom_id(item_id: str) -> str:
    """Batch custom_id must match ^[a-zA-Z0-9_-]{1,64}$."""
    cid = _CUSTOM_ID_RE.sub("_", item_id)
    if not 1 <= len(cid) <= 64:
        raise ValueError(f"cannot make a custom_id from {item_id!r}")
    return cid


def usage_dict(usage) -> dict:
    details = getattr(usage, "output_tokens_details", None)
    return {
        "input_tokens": int(usage.input_tokens or 0),
        "output_tokens": int(usage.output_tokens or 0),  # includes thinking tokens
        "thinking_tokens": int(getattr(details, "thinking_tokens", 0) or 0),
        "cache_read_tokens": int(usage.cache_read_input_tokens or 0),
        "cache_write_tokens": int(usage.cache_creation_input_tokens or 0),
    }


def completion_from_message(msg, latency_s: float | None = None) -> Completion:
    text = "".join(b.text for b in msg.content if b.type == "text")
    meta = {"model": msg.model}
    if msg.stop_reason == "refusal":
        details = getattr(msg, "stop_details", None)
        meta["refusal_category"] = getattr(details, "category", None)
        meta["raw_text"] = text
        text = None
    return Completion(
        text=text,
        stop_reason=msg.stop_reason,
        usage=usage_dict(msg.usage),
        latency_s=latency_s,
        request_id=getattr(msg, "_request_id", None) or msg.id,
        meta=meta,
    )


class ClaudeTier:
    def __init__(self, tier: Tier, client: anthropic.Anthropic | None = None):
        if tier.provider != "anthropic":
            raise ValueError(tier)
        self.tier = tier
        self._client = client

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or `ant auth login` profile
        return self._client

    def params(self, messages: list[dict]) -> MessageCreateParamsNonStreaming:
        return MessageCreateParamsNonStreaming(
            model=self.tier.model,
            max_tokens=self.tier.max_tokens,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.tier.effort},
        )

    # ------------------------------------------------------------ live (Messages API)

    def complete(self, messages: list[dict]) -> Completion:
        t0 = time.perf_counter()
        try:
            msg = self.client.messages.create(**self.params(messages))
        except anthropic.BadRequestError as e:
            return Completion(
                None,
                None,
                latency_s=time.perf_counter() - t0,
                error=f"BadRequestError: {e.message}"[:300],
            )
        except anthropic.RateLimitError as e:
            return Completion(
                None,
                None,
                latency_s=time.perf_counter() - t0,
                error=f"RateLimitError: {e.message}"[:300],
            )
        except anthropic.APIStatusError as e:
            return Completion(
                None,
                None,
                latency_s=time.perf_counter() - t0,
                error=f"APIStatusError {e.status_code}: {e.message}"[:300],
            )
        except anthropic.APIConnectionError as e:
            return Completion(
                None,
                None,
                latency_s=time.perf_counter() - t0,
                error=f"APIConnectionError: {e}"[:300],
            )
        return completion_from_message(msg, time.perf_counter() - t0)

    # ------------------------------------------------------------ batch (Message Batches API)

    def submit_batch(self, items: list[tuple[str, list[dict]]], state_file: Path) -> str:
        """Submit (item_id, messages) pairs as one batch. The batch id and the custom_id map
        are written to `state_file` right away, so results can be collected after a crash."""
        id_map = {custom_id(item_id): item_id for item_id, _ in items}
        if len(id_map) != len(items):
            raise ValueError("custom_id collision")
        requests = [
            Request(custom_id=custom_id(item_id), params=self.params(messages))
            for item_id, messages in items
        ]
        batch = self.client.messages.batches.create(requests=requests)
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            json.dumps(
                {
                    "batch_id": batch.id,
                    "system": self.tier.id,
                    "tier": self.tier.to_dict(),
                    "created_at": str(batch.created_at),
                    "custom_ids": id_map,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return batch.id

    def wait_batch(self, batch_id: str, poll_s: float = 30.0, timeout_s: float = 26 * 3600):
        t0 = time.monotonic()
        while True:
            batch = self.client.messages.batches.retrieve(batch_id)
            if batch.processing_status == "ended":
                return batch
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"batch {batch_id} still {batch.processing_status}")
            c = batch.request_counts
            print(
                f"  [{self.tier.id}] batch {batch_id}: {batch.processing_status} "
                f"(processing {c.processing}, succeeded {c.succeeded}, errored {c.errored})",
                flush=True,
            )
            time.sleep(poll_s)

    def collect_batch(self, batch_id: str, id_map: dict[str, str]) -> dict[str, Completion]:
        """Results keyed by item id (results arrive in any order)."""
        out: dict[str, Completion] = {}
        for res in self.client.messages.batches.results(batch_id):
            item_id = id_map[res.custom_id]
            r = res.result
            if r.type == "succeeded":
                out[item_id] = completion_from_message(r.message)
            elif r.type == "errored":
                err = r.error.error  # ErrorResponse.error: typed error object
                out[item_id] = Completion(
                    None, None, error=f"errored: {err.type}: {getattr(err, 'message', '')}"[:300]
                )
            else:  # canceled / expired
                out[item_id] = Completion(None, None, error=r.type)
        return out

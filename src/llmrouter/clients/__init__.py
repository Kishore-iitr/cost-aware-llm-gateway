"""Tier clients: T0 via the Ollama native API, T1-T3 via the Claude Messages / Batches API."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Completion:
    text: str | None  # visible answer text (None on error or refusal)
    stop_reason: str | None
    usage: dict = field(default_factory=dict)  # input/output/thinking/cache_read/cache_write
    latency_s: float | None = None  # end-to-end request time (None for batch results)
    error: str | None = None
    request_id: str | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

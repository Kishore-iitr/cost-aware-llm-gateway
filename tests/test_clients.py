"""Tier config, request shapes, usage logging and cost (no network calls)."""

from types import SimpleNamespace

import pytest

from llmrouter.clients.claude import ClaudeTier, completion_from_message, custom_id
from llmrouter.clients.ollama import OllamaTier
from llmrouter.pricing import cost_usd
from llmrouter.prompts import render
from llmrouter.tiers import load_systems


def test_systems_load():
    s = load_systems()
    assert list(s) == ["T0", "T1", "T2", "T3", "B-opus-low"]
    assert (s["T1"].model, s["T1"].effort) == ("claude-haiku-5-5", "low")
    assert (s["T2"].model, s["T2"].effort) == ("claude-haiku-5-5", "high")
    assert (s["T3"].model, s["T3"].effort) == ("claude-opus-5-5", "medium")
    assert (s["B-opus-low"].model, s["B-opus-low"].effort) == ("claude-opus-5-5", "low")
    assert s["T0"].think is False and s["T0"].provider == "ollama"


def test_claude_params_shape():
    p = ClaudeTier(load_systems()["T2"]).params([{"role": "user", "content": "hi"}])
    assert p["output_config"] == {"effort": "high"}
    assert p["thinking"] == {"type": "adaptive"}
    for banned in ("temperature", "top_p", "top_k", "system", "fallbacks"):
        assert banned not in p


def test_ollama_payload():
    t = OllamaTier(load_systems()["T0"])
    p = t.payload([{"role": "user", "content": "hi"}], seed=7)
    assert p["think"] is False and p["stream"] is False
    assert p["options"]["seed"] == 7 and p["options"]["num_ctx"] == 4096


def _msg(stop_reason="end_turn", text="The answer is (C)", thinking=120):
    usage = SimpleNamespace(
        input_tokens=200,
        output_tokens=500,
        output_tokens_details=SimpleNamespace(thinking_tokens=thinking),
        cache_read_input_tokens=None,
        cache_creation_input_tokens=0,
    )
    content = [
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text=text),
    ]
    return SimpleNamespace(
        id="msg_1",
        model="claude-opus-5-5",
        content=content,
        stop_reason=stop_reason,
        stop_details=None,
        usage=usage,
    )


def test_completion_from_message_logs_thinking():
    c = completion_from_message(_msg())
    assert c.text == "The answer is (C)"
    assert c.usage == {
        "input_tokens": 200,
        "output_tokens": 500,
        "thinking_tokens": 120,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }


def test_refusal_is_no_answer():
    c = completion_from_message(_msg(stop_reason="refusal"))
    assert c.text is None and c.meta["raw_text"] == "The answer is (C)"


def test_custom_id():
    assert custom_id("math500-test/precalculus/807") == "math500-test_precalculus_807"
    with pytest.raises(ValueError):
        custom_id("x" * 65)


def test_cost_includes_output_and_batch_discount():
    u = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert cost_usd("claude-opus-5-5", u) == pytest.approx(24.0)
    assert cost_usd("claude-opus-5-5", u, batch=True) == pytest.approx(12.0)
    assert cost_usd("claude-haiku-5-5", u) == pytest.approx(0.60)
    assert cost_usd("qwen3:4b-q4_K_M", u) == 0.0
    with pytest.raises(KeyError):
        cost_usd("unknown-model", u)


def test_render_prompts():
    m = render({"kind": "math", "question": " What is 1+1? "})
    assert m.endswith("What is 1+1?") and "\\boxed{}" in m
    q = render({"kind": "mcq", "question": "Pick", "options": ["x", "y"]})
    assert "A. x\nB. y" in q and "The answer is (X)" in q

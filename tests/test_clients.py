"""Tier config, request shapes, usage logging and the resumable runner (no network calls)."""

import json
import time

import httpx
import pytest

from llmrouter.clients.ollama import OllamaTier
from llmrouter.label import Incomplete, _run_local, summarize
from llmrouter.prompts import render
from llmrouter.tiers import load_systems


def test_systems_load():
    s = load_systems()
    assert list(s) == ["qwen1.7b", "qwen4b", "qwen1.7b-think", "qwen4b-think"]
    assert all(t.provider == "ollama" for t in s.values())
    assert [s[k].think for k in s] == [False, False, True, True]
    assert s["qwen4b"].model == s["qwen4b-think"].model == "qwen3:4b-q4_K_M"
    assert s["qwen1.7b"].model == s["qwen1.7b-think"].model == "qwen3:1.7b-q4_K_M"
    # qwen4b keeps the exact settings of the labeled "T0" run (20261207-081635)
    assert s["qwen4b"].options == {
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 0,
        "num_predict": 3072, "num_ctx": 4096,
    }  # fmt: skip
    for k in ("qwen1.7b-think", "qwen4b-think"):
        o = s[k].options
        assert (o["temperature"], o["top_p"]) == (0.6, 0.95)
        assert o["num_ctx"] >= o["num_predict"] + 900  # longest pool prompt is < 900 tokens


def test_ollama_payload():
    t = OllamaTier(load_systems()["qwen4b"])
    p = t.payload([{"role": "user", "content": "hi"}], seed=7)
    assert p["think"] is False and p["stream"] is False
    assert p["options"]["seed"] == 7 and p["options"]["num_ctx"] == 4096
    assert OllamaTier(load_systems()["qwen4b-think"]).payload([])["think"] is True


def _fake_ollama(content, thinking="", done_reason="stop", eval_count=50, delay=0.0):
    def handler(request: httpx.Request) -> httpx.Response:
        time.sleep(delay)
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": content, "thinking": thinking},
                "done_reason": done_reason,
                "prompt_eval_count": 20,
                "eval_count": eval_count,
                "prompt_eval_duration": 1_000_000,
                "eval_duration": 2_000_000_000,
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def _client(tier_id, **kw):
    c = OllamaTier(load_systems()[tier_id])
    c.http = _fake_ollama(**kw)
    return c


def test_thinking_reply_usage_and_meta():
    c = _client("qwen4b-think", content="\\boxed{4}", thinking="Let me think." * 10, eval_count=900)
    comp = c.complete([{"role": "user", "content": "2+2?"}])
    assert comp.text == "\\boxed{4}"
    assert comp.usage["output_tokens"] == 900  # thinking + answer
    assert comp.usage["thinking_tokens"] is None  # Ollama does not split them
    assert comp.meta["thinking_chars"] == 130


def test_cut_off_while_thinking_is_no_answer():
    c = _client("qwen1.7b-think", content="", thinking="...", done_reason="length")
    comp = c.complete([{"role": "user", "content": "hard"}])
    assert comp.text is None and comp.stop_reason == "length"


def test_thinking_off_usage():
    comp = _client("qwen1.7b", content="The answer is (B)").complete([])
    assert comp.usage["thinking_tokens"] == 0 and "thinking_chars" not in comp.meta


def _items(n):
    return [
        {"id": f"gsm8k-test-{i:04d}", "source": "gsm8k", "stratum": "all", "gold": "4",
         "kind": "math", "question": "2+2?"}
        for i in range(n)
    ]  # fmt: skip


def test_run_local_parallel_checkpoint_and_resume(tmp_path):
    items, partial = _items(6), tmp_path / "p.jsonl"
    c = _client("qwen4b", content="\\boxed{4}")
    rows = _run_local(c, items, partial, workers=3)
    assert [r["id"] for r in rows] == [it["id"] for it in items]  # input order kept
    assert all(r["correct"] for r in rows)
    assert len(partial.read_text(encoding="utf-8").splitlines()) == 6
    # resume: nothing left to do, no new requests
    c.http = None  # would fail if called
    assert len(_run_local(c, items, partial, workers=3)) == 6


def test_run_local_stops_at_time_limit_and_resumes(tmp_path):
    items, partial = _items(5), tmp_path / "p.jsonl"
    c = _client("qwen4b", content="\\boxed{4}", delay=0.05)
    with pytest.raises(Incomplete):
        _run_local(c, items, partial, workers=1, stop_at=time.time() + 0.12)
    n_done = len(partial.read_text(encoding="utf-8").splitlines())
    assert 1 <= n_done < 5  # in-flight items finished and were saved
    rows = _run_local(c, items, partial, workers=2)
    assert len(rows) == 5 and len(partial.read_text(encoding="utf-8").splitlines()) == 5


def test_errored_rows_are_retried(tmp_path):
    items, partial = _items(2), tmp_path / "p.jsonl"
    bad = {"id": items[0]["id"], "error": "ReadTimeout"}
    partial.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    rows = _run_local(_client("qwen4b", content="\\boxed{4}"), items, partial)
    assert [r["error"] for r in rows] == [None, None]


def test_summarize_leaves_out_unknown_thinking_tokens():
    rows = [
        {"source": "gsm8k", "correct": True, "pred": "4", "method": "boxed", "cost_usd": 0.0,
         "latency_s": 1.0, "usage": {"input_tokens": 10, "output_tokens": 100,
                                     "thinking_tokens": None}},
    ]  # fmt: skip
    m = summarize(rows)
    assert m["tokens"]["thinking_tokens"] == {} and m["tokens"]["output_tokens"]["mean"] == 100


def test_render_prompts():
    m = render({"kind": "math", "question": " What is 1+1? "})
    assert m.endswith("What is 1+1?") and "\\boxed{}" in m
    q = render({"kind": "mcq", "question": "Pick", "options": ["x", "y"]})
    assert "A. x\nB. y" in q and "The answer is (X)" in q

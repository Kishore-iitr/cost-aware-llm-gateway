"""The gateway with a fake Ollama backend, a fake embedder and a hand-set router (no models,
no network): routing, x-quality, 3-sample escalation, cache, headers, usage log, OpenAI SDK."""

import asyncio
import hashlib

import numpy as np
import pytest

pytest.importorskip("fastapi")
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from llmrouter.cache import SemanticCache  # noqa: E402
from llmrouter.clients import Completion  # noqa: E402
from llmrouter.experiment import gateway_config  # noqa: E402
from llmrouter.gateway import create_app  # noqa: E402
from llmrouter.gateway.usage import UsageLog  # noqa: E402
from llmrouter.router import RouterModel  # noqa: E402

TIERS = ["qwen1.7b", "qwen4b", "qwen1.7b-think", "qwen4b-think"]
DIM = 8
RATES = {t: {"prefill_s_per_token": 0.001, "decode_s_per_token": 0.01} for t in TIERS}


class FakeEmbedder:
    dim = DIM

    def encode(self, texts):
        out = []
        for t in texts:
            base = "paraphrase" if t.startswith("PARA") else t  # PARA... ~ its base text
            h = hashlib.sha256(base.encode()).digest()
            v = np.frombuffer(h[: DIM * 4], dtype=np.uint32).astype(np.float64)
            v = v / np.linalg.norm(v)
            out.append(v.astype(np.float32))
        return np.stack(out)

    def info(self):
        return {"model": "fake"}


class FakeBackend:
    """Replies by (tier, seed). `answers[(tier, seed)]` overrides the default '\\boxed{42}'."""

    def __init__(self, answers=None):
        self.answers = answers or {}
        self.calls = []

    async def complete(self, tier, messages, seed=None):
        self.calls.append((tier.id, seed))
        text = self.answers.get((tier.id, seed), "so \\boxed{42}")
        return Completion(
            text,
            "stop",
            {"input_tokens": 100, "output_tokens": 50},
            0.01,
            meta={"prompt_eval_s": 0.1, "eval_s": 0.5},
        )


def make_router():
    p = np.array([0.5, 0.6, 0.7, 0.9])
    return RouterModel(
        TIERS,
        np.zeros(DIM + 1),
        np.ones(DIM + 1),
        np.zeros((4, DIM + 1)),
        np.log(p / (1 - p)),
        np.array([1.0, 2.0, 10.0, 30.0]),
        lambda_op=1.0,  # no x-quality header -> cheapest tier
        quality_table=[[0.0, 1.0], [1.0, 0.0]],
        meta={"embedder": {"revision": "fake"}},
    )


def make_app(backend=None, tau=0.99, escalation=True, usage=None):
    cfg = gateway_config()
    cfg["escalation"]["enabled"] = escalation
    return create_app(
        cfg,
        router=make_router(),
        embedder=FakeEmbedder(),
        backend=backend or FakeBackend(),
        cache=SemanticCache(None, DIM, tau),
        usage=usage or UsageLog(None),
        rates=RATES,
    )


def ask(client, content, model="auto", quality=None):
    headers = {} if quality is None else {"x-quality": str(quality)}
    return client.post(
        "/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": content}]},
        headers=headers,
    )


GPU_S_ONE_CALL = 100 * 0.001 + 50 * 0.01


def test_cheap_tier_samples_agree_no_escalation():
    backend = FakeBackend()
    c = TestClient(make_app(backend))
    r = ask(c, "What is 6 * 7?")
    assert r.status_code == 200
    h = r.headers
    assert h["x-routed-tier"] == "qwen1.7b" and h["x-tier"] == "qwen1.7b"
    assert h["x-escalated"] == "0" and h["x-cache"] == "miss"
    assert float(h["x-gpu-seconds"]) == pytest.approx(3 * GPU_S_ONE_CALL)
    assert sorted(backend.calls) == [("qwen1.7b", 0), ("qwen1.7b", 1), ("qwen1.7b", 2)]
    body = r.json()
    assert body["object"] == "chat.completion" and body["model"] == "qwen1.7b"
    assert body["choices"][0]["message"]["content"] == "so \\boxed{42}"
    assert body["usage"] == {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    assert float(h["x-overhead-ms"]) >= 0 and float(h["x-latency-ms"]) >= 0


def test_disagreement_escalates_to_qwen4b_think():
    backend = FakeBackend(
        {("qwen1.7b", 1): "\\boxed{41}", ("qwen4b-think", None): "careful: \\boxed{42}"}
    )
    c = TestClient(make_app(backend))
    r = ask(c, "What is 6 * 7?")
    h = r.headers
    assert h["x-routed-tier"] == "qwen1.7b" and h["x-tier"] == "qwen4b-think"
    assert h["x-escalated"] == "1"
    assert float(h["x-gpu-seconds"]) == pytest.approx(4 * GPU_S_ONE_CALL)
    assert r.json()["choices"][0]["message"]["content"] == "careful: \\boxed{42}"


def test_no_answer_in_a_sample_escalates():
    backend = FakeBackend({("qwen1.7b", 2): "I am not sure."})
    r = ask(TestClient(make_app(backend)), "What is 6 * 7?")
    assert r.headers["x-escalated"] == "1"


def test_quality_header_moves_the_tier():
    c = TestClient(make_app(tau=None))
    assert ask(c, "q a", quality=0).headers["x-routed-tier"] == "qwen1.7b"
    r = ask(c, "q b", quality=1)
    assert r.headers["x-routed-tier"] == "qwen4b-think"
    assert r.json()["gateway"]["lambda"] == 0.0
    assert r.headers["x-escalated"] == "0"  # thinking tiers are not sampled 3 times


def test_forced_tier_is_one_call():
    backend = FakeBackend()
    r = ask(TestClient(make_app(backend)), "x", model="qwen4b")
    assert r.headers["x-tier"] == "qwen4b" and backend.calls == [("qwen4b", None)]
    assert float(r.headers["x-gpu-seconds"]) == pytest.approx(GPU_S_ONE_CALL)


def test_cache_exact_and_semantic_hits_cost_nothing():
    backend = FakeBackend()
    usage = UsageLog(None)
    c = TestClient(make_app(backend, tau=0.99, usage=usage))
    first = ask(c, "PARA original question")
    n_calls = len(backend.calls)
    again = ask(c, "PARA original question")
    assert again.headers["x-cache"] == "exact" and float(again.headers["x-gpu-seconds"]) == 0
    assert again.json()["gateway"]["cache_source_id"] == first.json()["id"]
    para = ask(c, "PARA the same question, reworded")
    assert para.headers["x-cache"] == "semantic"
    assert len(backend.calls) == n_calls
    other = ask(c, "something else entirely")
    assert other.headers["x-cache"] == "miss"
    rows = usage.rows()
    assert [r["cache"] for r in rows] == ["miss", "exact", "semantic", "miss"]
    assert rows[1]["gpu_seconds"] == 0.0 and rows[0]["n_calls"] == 3


def test_multi_turn_requests_skip_the_cache():
    c = TestClient(make_app())
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "What is 6 * 7?"},
    ]
    for _ in range(2):
        r = c.post("/v1/chat/completions", json={"model": "auto", "messages": msgs})
        assert r.headers["x-cache"] == "off"


@pytest.mark.parametrize(
    "body, headers",
    [
        ({"model": "gpt-9", "messages": [{"role": "user", "content": "x"}]}, {}),
        ({"model": "auto", "messages": []}, {}),
        ({"model": "auto", "stream": True, "messages": [{"role": "user", "content": "x"}]}, {}),
        ({"model": "auto", "messages": [{"role": "user", "content": "x"}]}, {"x-quality": "2"}),
        ({"model": "auto", "messages": [{"role": "user", "content": "x"}]}, {"x-quality": "hi"}),
    ],
)
def test_bad_requests_are_400(body, headers):
    r = TestClient(make_app()).post("/v1/chat/completions", json=body, headers=headers)
    assert r.status_code == 400 and "error" in r.json()


def test_upstream_error_is_502():
    class Broken(FakeBackend):
        async def complete(self, tier, messages, seed=None):
            return Completion(None, None, error="ConnectError: refused")

    r = ask(TestClient(make_app(Broken())), "x", model="qwen4b")
    assert r.status_code == 502 and r.json()["error"]["type"] == "upstream_error"


def test_models_and_health():
    c = TestClient(make_app())
    ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
    assert ids == ["auto", *TIERS]
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/v1/router").json()["tiers"] == TIERS


def test_openai_sdk_through_the_gateway():
    openai = pytest.importorskip("openai")
    app = make_app()

    async def run():
        http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")
        client = openai.AsyncOpenAI(base_url="http://gw/v1", api_key="local", http_client=http)
        raw = await client.chat.completions.with_raw_response.create(
            model="auto",
            messages=[{"role": "user", "content": "What is 6 * 7?"}],
            extra_headers={"x-quality": "0"},
        )
        resp = raw.parse()
        await http.aclose()
        return raw.headers, resp

    headers, resp = asyncio.run(run())
    assert resp.choices[0].message.content == "so \\boxed{42}"
    assert resp.model == "qwen1.7b" and resp.usage.total_tokens == 150
    assert headers["x-tier"] == "qwen1.7b"

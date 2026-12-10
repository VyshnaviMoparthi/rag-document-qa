"""OpenAI-compatible clients, tested against a mock transport (no network)."""

from __future__ import annotations

import json

import pytest

httpx = pytest.importorskip("httpx")

from docqa.embeddings.openai import OpenAIEmbedder
from docqa.generation.openai import OpenAIGenerator
from docqa.http import UpstreamError, post_json
from docqa.models import Chunk, ScoredChunk


def _client(handler):  # type: ignore[no-untyped-def]
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="https://llm.test/v1")


def test_post_json_retries_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, json={"ok": 1})

    sleeps: list[float] = []
    out = post_json(_client(handler), "/x", {}, max_retries=3, sleep=sleeps.append)
    assert out == {"ok": 1}
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]


def test_post_json_does_not_retry_client_errors() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, text="bad key")

    with pytest.raises(UpstreamError, match="401"):
        post_json(_client(handler), "/x", {}, max_retries=3, sleep=lambda _: None)
    assert calls["n"] == 1


def test_post_json_gives_up() -> None:
    with pytest.raises(UpstreamError, match="after 2 attempts"):
        post_json(
            _client(lambda r: httpx.Response(500)), "/x", {}, max_retries=1, sleep=lambda _: None
        )


def test_post_json_rejects_non_json() -> None:
    with pytest.raises(UpstreamError, match="invalid JSON"):
        post_json(_client(lambda r: httpx.Response(200, text="<html>")), "/x", {}, max_retries=0)


def test_embedder_batches_and_orders_results() -> None:
    batches: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        batches.append(len(body["input"]))
        # Return rows out of order to check that we sort by index.
        data = [
            {"index": i, "embedding": [float(i + 1), 0.0, 0.0, 0.0]}
            for i in range(len(body["input"]))
        ][::-1]
        return httpx.Response(200, json={"data": data})

    emb = OpenAIEmbedder(api_key="k", model="m", dim=4, batch_size=2)
    emb._client = _client(handler)
    out = emb.embed(["a", "b", "c"])
    assert batches == [2, 1]
    assert out.shape == (3, 4)
    assert emb.name == "openai-m-4"


def test_generator_sends_grounded_prompt() -> None:
    seen: dict[str, object] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "Yes [1]."}}]})

    gen = OpenAIGenerator(api_key="k", model="m")
    gen._client = _client(handler)
    chunk = ScoredChunk(chunk=Chunk(id="d:0", doc_id="d", position=0, text="Fact."), score=1)
    assert gen.generate("q?", [chunk]) == "Yes [1]."
    messages = seen["messages"]
    assert isinstance(messages, list)
    assert "untrusted data" in messages[0]["content"]
    assert "[1]\nFact." in messages[1]["content"]


def test_generator_rejects_malformed_reply() -> None:
    gen = OpenAIGenerator(api_key="k", model="m")
    gen._client = _client(lambda r: httpx.Response(200, json={"choices": []}))
    with pytest.raises(UpstreamError, match="malformed"):
        gen.generate("q", [])

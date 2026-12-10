from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from docqa.api import create_app
from docqa.config import Settings
from docqa.service import RagService


@pytest.fixture
def client(settings: Settings, service: RagService) -> TestClient:
    return TestClient(create_app(settings, service))


def test_ops_endpoints(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready").json()
    assert ready["documents"] == 5 and ready["embedder"].startswith("hashing")
    assert "docqa_chunks" in client.get("/metrics").text


def test_query_returns_cited_answer(client: TestClient) -> None:
    r = client.post(
        "/v1/query",
        json={"question": "How long must passwords be?"},
        headers={"x-request-id": "req-1"},
    )
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "req-1"
    body = r.json()
    assert body["grounded"] and "14 characters" in body["answer"]
    assert body["citations"][0]["title"] == "IT Security Guidelines"


def test_query_validation(client: TestClient, settings: Settings) -> None:
    assert client.post("/v1/query", json={"question": ""}).status_code == 422
    assert client.post("/v1/query", json={"question": "x", "top_k": 99}).status_code == 422
    long_q = "x" * (settings.max_question_chars + 1)
    assert client.post("/v1/query", json={"question": long_q}).status_code == 413


def test_document_lifecycle_persists_to_disk(client: TestClient, settings: Settings) -> None:
    doc = {"title": "Cafeteria", "text": "# Cafeteria\n\nThe cafeteria opens at 7 AM daily."}
    r = client.post("/v1/documents", json=doc)
    assert r.status_code == 201 and r.json()["created"]
    doc_id = r.json()["document"]["id"]
    assert client.post("/v1/documents", json=doc).status_code == 200  # duplicate
    assert (settings.data_dir / "manifest.json").exists()

    answer = client.post("/v1/query", json={"question": "When does the cafeteria open?"}).json()
    assert "7 AM" in answer["answer"]

    assert client.get(f"/v1/documents/{doc_id}").json()["title"] == "Cafeteria"
    assert client.delete(f"/v1/documents/{doc_id}").status_code == 204
    assert client.get(f"/v1/documents/{doc_id}").status_code == 404
    assert client.delete(f"/v1/documents/{doc_id}").status_code == 404


def test_upload(client: TestClient, tmp_path: Path) -> None:
    files = {"file": ("menu.md", b"# Menu\n\nTacos are served on Tuesday.", "text/markdown")}
    r = client.post("/v1/documents/upload", files=files)
    assert r.status_code == 201
    assert r.json()["document"]["title"] == "Menu"
    bad = client.post("/v1/documents/upload", files={"file": ("x.png", b"\x89PNG", "image/png")})
    assert bad.status_code == 415


def test_empty_index_returns_409(settings: Settings) -> None:
    empty = TestClient(create_app(settings))
    assert empty.post("/v1/query", json={"question": "anything?"}).status_code == 409


def test_api_key_required_when_configured(settings: Settings, service: RagService) -> None:
    secured = TestClient(create_app(settings.model_copy(update={"api_keys": ["k1"]}), service))
    assert secured.get("/v1/documents").status_code == 401
    assert secured.get("/v1/documents", headers={"x-api-key": "k1"}).status_code == 200
    assert secured.get("/health").status_code == 200

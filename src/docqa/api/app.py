"""HTTP API.

Endpoints are plain `def` on purpose: embedding and search are CPU-bound, so FastAPI
runs them in its worker thread pool instead of blocking the event loop.
"""

from __future__ import annotations

import hmac
import logging
import threading
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from docqa import __version__
from docqa.config import Settings
from docqa.http import UpstreamError
from docqa.ingestion import UnsupportedFileError, load_bytes
from docqa.logging_config import configure_logging, request_id_var
from docqa.models import Answer, Document
from docqa.service import RagService

logger = logging.getLogger(__name__)


class TextDocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1)
    source: str | None = Field(default=None, max_length=300)
    metadata: dict[str, str] = Field(default_factory=dict)


class IngestOut(BaseModel):
    document: Document
    created: bool


class QueryIn(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


class _Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counts: Counter[str] = Counter()
        self.latency_sum = 0.0

    def inc(self, name: str, value: float = 1) -> None:
        with self._lock:
            self.counts[name] += int(value)

    def observe_query(self, seconds: float, grounded: bool) -> None:
        with self._lock:
            self.counts["queries_total"] += 1
            self.counts["queries_refused_total"] += 0 if grounded else 1
            self.latency_sum += seconds

    def render(self, n_docs: int, n_chunks: int) -> str:
        with self._lock:
            lines = [f"docqa_{k} {v}" for k, v in sorted(self.counts.items())]
            lines.append(f"docqa_query_seconds_sum {round(self.latency_sum, 6)}")
        lines += [f"docqa_documents {n_docs}", f"docqa_chunks {n_chunks}"]
        return "\n".join(lines) + "\n"


def create_app(settings: Settings | None = None, service: RagService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)
    rag = service or RagService.from_settings(settings)
    metrics = _Metrics()
    write_lock = threading.Lock()

    app = FastAPI(
        title="docqa",
        version=__version__,
        description="Ask questions about your documents. Answers are grounded and cited.",
    )
    app.state.service = rag

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = (request.headers.get("x-request-id") or uuid.uuid4().hex)[:64]
        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["x-request-id"] = rid
        return response

    @app.exception_handler(UpstreamError)
    async def upstream_failed(_: Request, exc: UpstreamError) -> JSONResponse:
        logger.error("model provider failed", extra={"error": str(exc)})
        return JSONResponse(
            status_code=502,
            content={"detail": "model provider unavailable", "request_id": request_id_var.get()},
        )

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if not settings.api_keys:
            return
        if x_api_key and any(hmac.compare_digest(x_api_key, k) for k in settings.api_keys):
            return
        raise HTTPException(401, "invalid or missing X-API-Key")

    auth = [Depends(require_api_key)]

    def persist() -> None:
        rag.store.save(settings.data_dir)

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["ops"])
    def ready() -> dict[str, object]:
        return {
            "status": "ready",
            "embedder": rag.store.embedder.name,
            "generator": rag.generator.name,
            "documents": len(rag.store.documents()),
            "chunks": rag.store.n_chunks,
        }

    @app.get("/metrics", tags=["ops"], response_class=PlainTextResponse)
    def prometheus() -> str:
        return metrics.render(len(rag.store.documents()), rag.store.n_chunks)

    @app.post("/v1/documents", tags=["documents"], dependencies=auth, status_code=201)
    def add_text(body: TextDocumentIn, response: Response) -> IngestOut:
        if len(body.text.encode()) > settings.max_upload_bytes:
            raise HTTPException(413, "document too large")
        with write_lock:
            result = rag.store.add(
                title=body.title,
                text=body.text,
                source=body.source or body.title,
                metadata=body.metadata,
            )
            if result.created:
                persist()
        if not result.created:
            response.status_code = 200
        metrics.inc("documents_ingested_total", result.created)
        return IngestOut(document=result.document, created=result.created)

    @app.post("/v1/documents/upload", tags=["documents"], dependencies=auth, status_code=201)
    def upload(response: Response, file: UploadFile = File(...)) -> IngestOut:
        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "file too large")
        try:
            loaded = load_bytes(data, file.filename or "upload.txt")
        except UnsupportedFileError as exc:
            raise HTTPException(415, str(exc)) from exc
        with write_lock:
            result = rag.store.add(title=loaded.title, text=loaded.text, source=loaded.source)
            if result.created:
                persist()
        if not result.created:
            response.status_code = 200
        metrics.inc("documents_ingested_total", result.created)
        return IngestOut(document=result.document, created=result.created)

    @app.get("/v1/documents", tags=["documents"], dependencies=auth)
    def list_documents() -> list[Document]:
        return rag.store.documents()

    @app.get("/v1/documents/{doc_id}", tags=["documents"], dependencies=auth)
    def get_document(doc_id: str) -> Document:
        doc = rag.store.document(doc_id)
        if doc is None:
            raise HTTPException(404, "document not found")
        return doc

    @app.delete("/v1/documents/{doc_id}", tags=["documents"], dependencies=auth, status_code=204)
    def delete_document(doc_id: str) -> Response:
        with write_lock:
            if not rag.store.delete(doc_id):
                raise HTTPException(404, "document not found")
            persist()
        return Response(status_code=204)

    @app.post("/v1/query", tags=["query"], dependencies=auth)
    def query(body: QueryIn) -> Answer:
        if len(body.question) > settings.max_question_chars:
            raise HTTPException(413, f"question longer than {settings.max_question_chars} chars")
        if rag.store.n_chunks == 0:
            raise HTTPException(409, "no documents indexed yet")
        start = time.perf_counter()
        answer = rag.ask(body.question, top_k=body.top_k)
        metrics.observe_query(time.perf_counter() - start, answer.grounded)
        return answer

    return app

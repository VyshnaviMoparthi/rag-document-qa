"""Domain models shared across the pipeline."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


class Document(BaseModel):
    id: str
    title: str
    source: str
    content_hash: str
    n_chunks: int = 0
    metadata: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class Chunk(BaseModel):
    id: str
    doc_id: str
    position: int
    text: str
    heading: str | None = None
    flagged: bool = False  # looks like a prompt-injection attempt


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    vector_score: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None


class Citation(BaseModel):
    marker: int
    doc_id: str
    chunk_id: str
    title: str
    heading: str | None
    snippet: str


class Answer(BaseModel):
    question: str
    answer: str
    grounded: bool
    citations: list[Citation]
    sources: list[ScoredChunk]
    generator: str
    flagged_chunks_dropped: int = 0
    timings_ms: dict[str, float] = Field(default_factory=dict)

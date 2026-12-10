"""The RAG pipeline: retrieve -> screen -> relevance gate -> generate -> verify citations."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from docqa.config import Settings
from docqa.embeddings import build_embedder
from docqa.generation import (
    NO_ANSWER,
    Generator,
    build_generator,
    cited_markers,
    strip_invalid_markers,
)
from docqa.models import Answer, Citation, ScoredChunk
from docqa.retrieval import HybridRetriever
from docqa.store import DocumentStore

logger = logging.getLogger(__name__)

SNIPPET_CHARS = 240


@dataclass
class _Timer:
    timings: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = round((time.perf_counter() - start) * 1000, 2)


class RagService:
    def __init__(
        self,
        store: DocumentStore,
        retriever: HybridRetriever,
        generator: Generator,
        *,
        top_k: int = 4,
        min_relevance: float = 0.12,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.min_relevance = min_relevance

    @classmethod
    def from_settings(cls, settings: Settings) -> RagService:
        embedder = build_embedder(settings)
        store = DocumentStore.load(
            settings.data_dir,
            embedder,
            chunk_max_chars=settings.chunk_max_chars,
            chunk_overlap=settings.chunk_overlap_sentences,
        )
        retriever = HybridRetriever(
            store,
            candidate_k=settings.candidate_k,
            rrf_k=settings.rrf_k,
            mmr_lambda=settings.mmr_lambda,
        )
        return cls(
            store,
            retriever,
            build_generator(settings, store.bm25),
            top_k=settings.top_k,
            min_relevance=settings.min_relevance,
        )

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        question = " ".join(question.split())
        if not question:
            raise ValueError("question is empty")
        timer = _Timer()
        k = top_k or self.top_k

        with timer.step("retrieve"):
            result = self.retriever.retrieve(question, k)
        safe = [c for c in result.chunks if not c.chunk.flagged]
        dropped = len(result.chunks) - len(safe)

        relevant = self._is_relevant(result.best_vector_score, result.keyword_hits)
        if not safe or not relevant:
            return self._refusal(question, safe, dropped, timer.timings)

        with timer.step("generate"):
            raw = self.generator.generate(question, safe)
        text = strip_invalid_markers(raw, len(safe)).strip()
        markers = cited_markers(text, len(safe))
        if not markers or text.startswith(NO_ANSWER):
            return self._refusal(question, safe, dropped, timer.timings)

        answer = Answer(
            question=question,
            answer=text,
            grounded=True,
            citations=[self._citation(m, safe[m - 1]) for m in markers],
            sources=safe,
            generator=self.generator.name,
            flagged_chunks_dropped=dropped,
            timings_ms=timer.timings,
        )
        logger.info(
            "answered",
            extra={"citations": len(markers), "dropped": dropped, **timer.timings},
        )
        return answer

    def _is_relevant(self, best_vector_score: float, keyword_hits: int) -> bool:
        """Refuse when nothing retrieved is close enough to the question."""
        if keyword_hits == 0:
            return best_vector_score >= 2 * self.min_relevance
        return best_vector_score >= self.min_relevance

    def _refusal(
        self, question: str, sources: list[ScoredChunk], dropped: int, timings: dict[str, float]
    ) -> Answer:
        return Answer(
            question=question,
            answer=NO_ANSWER,
            grounded=False,
            citations=[],
            sources=sources,
            generator=self.generator.name,
            flagged_chunks_dropped=dropped,
            timings_ms=timings,
        )

    def _citation(self, marker: int, scored: ScoredChunk) -> Citation:
        doc = self.store.document(scored.chunk.doc_id)
        text = scored.chunk.text
        snippet = text if len(text) <= SNIPPET_CHARS else text[: SNIPPET_CHARS - 1] + "…"
        return Citation(
            marker=marker,
            doc_id=scored.chunk.doc_id,
            chunk_id=scored.chunk.id,
            title=doc.title if doc else scored.chunk.doc_id,
            heading=scored.chunk.heading,
            snippet=snippet,
        )

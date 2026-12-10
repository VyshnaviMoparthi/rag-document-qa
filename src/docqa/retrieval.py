"""Hybrid retrieval: dense + BM25, fused with Reciprocal Rank Fusion, diversified with MMR.

Why hybrid: dense vectors catch paraphrases ("time off" ~ "vacation"); BM25 catches
exact terms the embedder may blur (codes, names, numbers). RRF merges the two ranked
lists without having to calibrate their very different score scales.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from docqa.models import ScoredChunk
from docqa.store import DocumentStore
from docqa.text import tokenize


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunks: list[ScoredChunk]
    best_vector_score: float
    keyword_hits: int


class HybridRetriever:
    def __init__(
        self,
        store: DocumentStore,
        *,
        candidate_k: int = 20,
        rrf_k: int = 60,
        mmr_lambda: float = 0.7,
    ) -> None:
        self.store = store
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.mmr_lambda = mmr_lambda

    def retrieve(self, query: str, top_k: int) -> RetrievalResult:
        query_vec = self.store.embedder.embed([query])[0]
        dense = self.store.vectors.search(query_vec, self.candidate_k)
        sparse = self.store.bm25.search(tokenize(query), self.candidate_k)

        fused: dict[str, float] = {}
        vector_rank: dict[str, int] = {}
        keyword_rank: dict[str, int] = {}
        vector_score = dict(dense)
        for rank, (cid, _) in enumerate(dense, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            vector_rank[cid] = rank
        for rank, (cid, _) in enumerate(sparse, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            keyword_rank[cid] = rank

        ranked = sorted(fused, key=lambda cid: (-fused[cid], cid))
        chosen = self._mmr(ranked, fused, top_k)
        chunks = [
            ScoredChunk(
                chunk=self.store.chunk(cid),
                score=round(fused[cid], 6),
                vector_score=round(vector_score[cid], 4) if cid in vector_score else None,
                vector_rank=vector_rank.get(cid),
                keyword_rank=keyword_rank.get(cid),
            )
            for cid in chosen
        ]
        best = max((s for _, s in dense), default=0.0)
        return RetrievalResult(chunks=chunks, best_vector_score=best, keyword_hits=len(sparse))

    def _mmr(self, ranked: list[str], relevance: dict[str, float], k: int) -> list[str]:
        """Maximal Marginal Relevance: trade relevance against redundancy with picks so far."""
        if len(ranked) <= k or self.mmr_lambda >= 1.0:
            return ranked[:k]
        top = max(relevance.values())
        rel = {cid: relevance[cid] / top for cid in ranked}
        vecs = {cid: self.store.chunk_vector(cid) for cid in ranked}
        chosen = [ranked[0]]
        pool = ranked[1:]
        while pool and len(chosen) < k:

            def mmr_score(cid: str) -> float:
                redundancy = max(float(np.dot(vecs[cid], vecs[c])) for c in chosen)
                return self.mmr_lambda * rel[cid] - (1 - self.mmr_lambda) * redundancy

            best = max(pool, key=mmr_score)
            chosen.append(best)
            pool.remove(best)
        return chosen

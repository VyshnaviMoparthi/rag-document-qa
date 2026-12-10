from __future__ import annotations

import numpy as np
import pytest

from docqa.embeddings import HashingEmbedder
from docqa.index import BM25Index, VectorIndex
from docqa.service import RagService


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    emb = HashingEmbedder(dim=256)
    a = emb.embed(["forklift speed limit", "forklift speed limit", ""])
    assert a.shape == (3, 256)
    assert np.allclose(a[0], a[1])
    assert np.isclose(np.linalg.norm(a[0]), 1.0)
    assert np.linalg.norm(a[2]) == 0.0  # empty text -> zero vector, not NaN


def test_hashing_embedder_similarity_is_meaningful() -> None:
    emb = HashingEmbedder()
    q, near, far = emb.embed(["refund for late shipping", "late shipments get refunds", "laptop"])
    assert float(q @ near) > float(q @ far)


def test_vector_index_search_and_remove() -> None:
    index = VectorIndex(dim=2)
    index.add(["a", "b", "c"], np.array([[1, 0], [0, 1], [0.7, 0.7]], dtype=np.float32))
    assert [cid for cid, _ in index.search(np.array([1, 0], dtype=np.float32), 2)] == ["a", "c"]
    index.remove({"a"})
    assert len(index) == 2
    assert index.search(np.array([1, 0], dtype=np.float32), 1)[0][0] == "c"
    with pytest.raises(ValueError, match="already indexed"):
        index.add(["b"], np.zeros((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="expected shape"):
        index.add(["z"], np.zeros((1, 3), dtype=np.float32))


def test_bm25_ranks_rare_terms_higher_and_supports_delete() -> None:
    bm25 = BM25Index()
    bm25.add("1", ["forklift", "speed", "limit"])
    bm25.add("2", ["speed", "delivery"])
    bm25.add("3", ["delivery", "cost"])
    assert bm25.search(["forklift", "speed"], 3)[0][0] == "1"
    assert bm25.idf("forklift") > bm25.idf("speed")
    bm25.remove({"1"})
    assert bm25.search(["forklift"], 3) == []
    assert len(bm25) == 2
    assert bm25.max_idf() >= bm25.idf("delivery")


def test_hybrid_retrieval_finds_the_right_section(service: RagService) -> None:
    result = service.retriever.retrieve("What is the forklift speed limit?", 3)
    top = result.chunks[0]
    assert top.chunk.heading == "Forklifts"
    assert top.vector_rank is not None and top.keyword_rank is not None
    assert result.keyword_hits > 0


def test_mmr_avoids_near_duplicates(service: RagService) -> None:
    text = "Express delivery arrives in 1 to 2 business days and costs an extra $18."
    service.store.add(title="dup", text=f"# Copy\n\n{text}", source="dup-a.md")
    service.store.add(title="dup", text=f"# Copy two\n\n{text} Really.", source="dup-b.md")
    retriever = service.retriever
    retriever.mmr_lambda = 0.3
    chunks = retriever.retrieve("express delivery cost", 3).chunks
    texts = [c.chunk.text for c in chunks]
    assert sum(text in t for t in texts) < 3

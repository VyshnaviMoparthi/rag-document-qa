"""Exact cosine-similarity index on a numpy matrix.

Exact search over normalised vectors is a single matrix-vector product, which is fast
up to a few hundred thousand chunks. Past that, swap this class for FAISS / pgvector
behind the same three methods.
"""

from __future__ import annotations

import numpy as np

from docqa.embeddings.base import Matrix, Vector


class VectorIndex:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._ids: list[str] = []
        self._matrix: Matrix = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, ids: list[str], vectors: Matrix) -> None:
        if vectors.shape != (len(ids), self.dim):
            raise ValueError(f"expected shape ({len(ids)}, {self.dim}), got {vectors.shape}")
        existing = set(self._ids)
        if dupes := existing.intersection(ids):
            raise ValueError(f"ids already indexed: {sorted(dupes)[:3]}")
        self._ids += ids
        self._matrix = np.vstack([self._matrix, vectors.astype(np.float32)])

    def remove(self, ids: set[str]) -> None:
        keep = [i for i, cid in enumerate(self._ids) if cid not in ids]
        self._ids = [self._ids[i] for i in keep]
        self._matrix = self._matrix[keep]

    def vector(self, chunk_id: str) -> Vector:
        row: Vector = self._matrix[self._ids.index(chunk_id)]
        return row

    def search(self, query: Vector, k: int) -> list[tuple[str, float]]:
        if not self._ids or k <= 0:
            return []
        scores = self._matrix @ query.astype(np.float32)
        k = min(k, len(self._ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self._ids[i], float(scores[i])) for i in top]

    # Persistence
    def state(self) -> tuple[list[str], Matrix]:
        return list(self._ids), self._matrix.copy()

    @classmethod
    def from_state(cls, ids: list[str], matrix: Matrix) -> VectorIndex:
        index = cls(int(matrix.shape[1]))
        index.add(ids, matrix)
        return index

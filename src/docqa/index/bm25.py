"""Okapi BM25 keyword index with support for deletes."""

from __future__ import annotations

import math
from collections import Counter, defaultdict


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._tf: dict[str, Counter[str]] = {}
        self._len: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._postings: defaultdict[str, set[str]] = defaultdict(set)
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._tf)

    def add(self, doc_id: str, tokens: list[str]) -> None:
        if doc_id in self._tf:
            raise ValueError(f"{doc_id} already indexed")
        tf = Counter(tokens)
        self._tf[doc_id] = tf
        self._len[doc_id] = len(tokens)
        self._total_len += len(tokens)
        for term in tf:
            self._df[term] += 1
            self._postings[term].add(doc_id)

    def remove(self, doc_ids: set[str]) -> None:
        for doc_id in doc_ids & self._tf.keys():
            tf = self._tf.pop(doc_id)
            self._total_len -= self._len.pop(doc_id)
            for term in tf:
                self._df[term] -= 1
                self._postings[term].discard(doc_id)
                if self._df[term] <= 0:
                    del self._df[term]
                    del self._postings[term]

    def idf(self, term: str) -> float:
        n = len(self._tf)
        df = self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def max_idf(self) -> float:
        """IDF of a term that appears in no chunk: the upper bound of `idf`."""
        n = len(self._tf)
        return math.log(1 + (n + 0.5) / 0.5)

    def search(self, tokens: list[str], k: int) -> list[tuple[str, float]]:
        if not self._tf or k <= 0:
            return []
        avg_len = self._total_len / len(self._tf)
        scores: defaultdict[str, float] = defaultdict(float)
        for term in set(tokens):
            idf = self.idf(term)
            for doc_id in self._postings.get(term, ()):
                freq = self._tf[doc_id][term]
                norm = self.k1 * (1 - self.b + self.b * self._len[doc_id] / avg_len)
                scores[doc_id] += idf * freq * (self.k1 + 1) / (freq + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]

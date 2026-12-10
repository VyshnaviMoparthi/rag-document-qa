"""Offline embedder based on feature hashing.

Not a neural model, but deterministic, fast, and good enough to make hybrid retrieval
work with zero setup (and in CI). Features: unigrams, word bigrams, and character
trigrams of each word (so "shipping" and "shipped" still overlap).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from itertools import pairwise

import numpy as np

from docqa.embeddings.base import Matrix, l2_normalize
from docqa.text import tokenize


class HashingEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hashing-v1-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> Matrix:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, count in _features(text).items():
                index, sign = self._slot(feature)
                out[row, index] += sign * (1.0 + math.log(count))
        return l2_normalize(out)

    def _slot(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self._dim, 1.0 if (value >> 63) & 1 else -1.0


def _features(text: str) -> Counter[str]:
    words = tokenize(text)
    feats: Counter[str] = Counter(f"w:{w}" for w in words)
    feats.update(f"b:{a}_{b}" for a, b in pairwise(words))
    for word in words:
        padded = f"<{word}>"
        feats.update(f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2))
    return feats

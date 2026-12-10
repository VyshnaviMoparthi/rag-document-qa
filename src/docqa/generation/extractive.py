"""Offline, extractive answerer.

Picks the sentences from the retrieved passages that best cover the question terms
(IDF-weighted, so rare words matter more) and cites each one. Every word in the answer
comes from a source passage, so it cannot hallucinate. Used when no LLM is configured,
and as a baseline in evaluation.

A sentence only counts as an answer if it shares at least one *distinctive* term with
the question. Matching only common words ("year", "days") is not evidence, so the
answerer refuses instead of returning something loosely related.
"""

from __future__ import annotations

import math
from typing import Protocol

from docqa.generation.prompts import NO_ANSWER
from docqa.models import ScoredChunk
from docqa.text import split_sentences, tokenize


class TermStats(Protocol):
    def idf(self, term: str) -> float: ...

    def max_idf(self) -> float: ...


class ExtractiveGenerator:
    def __init__(
        self, stats: TermStats, *, max_sentences: int = 2, min_specificity: float = 0.55
    ) -> None:
        self._stats = stats
        self.max_sentences = max_sentences
        self.min_specificity = min_specificity

    @property
    def name(self) -> str:
        return "extractive"

    def generate(self, question: str, chunks: list[ScoredChunk]) -> str:
        idf = self._stats.idf
        q_terms = set(tokenize(question))
        if not q_terms:
            return NO_ANSWER
        q_weight = sum(idf(t) for t in q_terms)
        distinctive = self.min_specificity * self._stats.max_idf()

        candidates: list[tuple[float, int, int, str]] = []
        for marker, scored in enumerate(chunks, start=1):
            for order, sentence in enumerate(split_sentences(scored.chunk.text)):
                shared = q_terms & set(tokenize(sentence))
                if not any(idf(t) >= distinctive for t in shared):
                    continue
                coverage = sum(idf(t) for t in shared) / q_weight
                brevity = 1.0 / (1.0 + math.log1p(len(sentence.split())) / 4)
                # Small bonus for passages the retriever ranked higher.
                rank_bonus = 1.0 / (1.0 + 0.1 * (marker - 1))
                candidates.append((coverage * brevity * rank_bonus, marker, order, sentence))

        if not candidates:
            return NO_ANSWER
        candidates.sort(key=lambda c: -c[0])
        best_score = candidates[0][0]
        picked = [c for c in candidates[: self.max_sentences] if c[0] >= 0.5 * best_score]
        return " ".join(f"{_ensure_period(s)} [{m}]" for _, m, _, s in picked)


def _ensure_period(sentence: str) -> str:
    sentence = sentence.strip()
    return sentence if sentence.endswith((".", "!", "?")) else sentence + "."

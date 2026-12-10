"""Generator interface."""

from __future__ import annotations

from typing import Protocol

from docqa.models import ScoredChunk


class Generator(Protocol):
    @property
    def name(self) -> str: ...

    def generate(self, question: str, chunks: list[ScoredChunk]) -> str:
        """Return an answer that cites passages as [1], [2], ... (1-based, in `chunks` order)."""

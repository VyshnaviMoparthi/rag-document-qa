"""Offline evaluation: retrieval quality, answer quality and refusal behaviour.

Each case in the JSONL file has:
  question            the question to ask
  sources             filenames that contain the answer ([] = should be refused)
  expected_keywords   words a correct answer should contain

Run in CI as a quality gate, so a change that makes answers worse fails the build.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from docqa.service import RagService


class EvalCase(BaseModel):
    question: str
    sources: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.sources)


class CaseResult(BaseModel):
    question: str
    answerable: bool
    hit: bool
    reciprocal_rank: float
    keyword_coverage: float
    refused: bool
    correct_refusal: bool
    citation_precision: float


class EvalReport(BaseModel):
    n_cases: int
    hit_rate: float
    mrr: float
    keyword_coverage: float
    citation_precision: float
    refusal_accuracy: float
    cases: list[CaseResult]

    def failures(self, thresholds: dict[str, float]) -> list[str]:
        return [
            f"{metric} {getattr(self, metric):.3f} < {minimum:.3f}"
            for metric, minimum in thresholds.items()
            if getattr(self, metric) < minimum
        ]


def load_cases(path: Path) -> list[EvalCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalCase.model_validate(json.loads(line)) for line in lines if line.strip()]


def evaluate(service: RagService, cases: list[EvalCase], top_k: int | None = None) -> EvalReport:
    if not cases:
        raise ValueError("no evaluation cases")
    source_of = {d.id: d.source for d in service.store.documents()}
    results: list[CaseResult] = []

    for case in cases:
        answer = service.ask(case.question, top_k=top_k)
        ranked_sources = [source_of.get(s.chunk.doc_id, "") for s in answer.sources]
        expected = set(case.sources)
        rank = next((i for i, src in enumerate(ranked_sources, 1) if src in expected), None)
        text = answer.answer.lower()
        found = [kw for kw in case.expected_keywords if kw.lower() in text]
        cited = [source_of.get(c.doc_id, "") for c in answer.citations]
        refused = not answer.grounded

        results.append(
            CaseResult(
                question=case.question,
                answerable=case.answerable,
                hit=rank is not None,
                reciprocal_rank=1.0 / rank if rank else 0.0,
                keyword_coverage=(
                    len(found) / len(case.expected_keywords) if case.expected_keywords else 1.0
                ),
                refused=refused,
                correct_refusal=refused != case.answerable,
                citation_precision=(
                    sum(src in expected for src in cited) / len(cited) if cited else 0.0
                ),
            )
        )

    answerable = [r for r in results if r.answerable] or results
    cited_cases = [r for r in answerable if not r.refused]
    return EvalReport(
        n_cases=len(results),
        hit_rate=_mean([r.hit for r in answerable]),
        mrr=_mean([r.reciprocal_rank for r in answerable]),
        keyword_coverage=_mean([r.keyword_coverage for r in answerable]),
        citation_precision=_mean([r.citation_precision for r in cited_cases]),
        refusal_accuracy=_mean([r.correct_refusal for r in results]),
        cases=results,
    )


def _mean(values: list[float] | list[bool]) -> float:
    return round(sum(float(v) for v in values) / len(values), 4) if values else 0.0

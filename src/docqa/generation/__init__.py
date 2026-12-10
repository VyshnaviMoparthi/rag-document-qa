"""Answer generators."""

from docqa.config import Settings
from docqa.generation.base import Generator
from docqa.generation.extractive import ExtractiveGenerator
from docqa.generation.prompts import NO_ANSWER, cited_markers, strip_invalid_markers
from docqa.index import BM25Index


def build_generator(settings: Settings, bm25: BM25Index) -> Generator:
    if settings.generator == "openai":
        from docqa.generation.openai import OpenAIGenerator

        assert settings.openai_api_key  # checked by Settings
        return OpenAIGenerator(
            api_key=settings.openai_api_key,
            model=settings.openai_chat_model,
            base_url=settings.openai_base_url,
            timeout_s=settings.http_timeout_s,
            max_retries=settings.http_max_retries,
        )
    return ExtractiveGenerator(bm25)


__all__ = [
    "NO_ANSWER",
    "ExtractiveGenerator",
    "Generator",
    "build_generator",
    "cited_markers",
    "strip_invalid_markers",
]

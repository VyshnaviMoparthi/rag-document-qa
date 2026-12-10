"""Embedders."""

from docqa.config import Settings
from docqa.embeddings.base import Embedder, Matrix, Vector, l2_normalize
from docqa.embeddings.hashing import HashingEmbedder


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "openai":
        from docqa.embeddings.openai import OpenAIEmbedder

        assert settings.openai_api_key  # checked by Settings
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
            dim=1024,
            base_url=settings.openai_base_url,
            timeout_s=settings.http_timeout_s,
            max_retries=settings.http_max_retries,
        )
    return HashingEmbedder()


__all__ = ["Embedder", "HashingEmbedder", "Matrix", "Vector", "build_embedder", "l2_normalize"]

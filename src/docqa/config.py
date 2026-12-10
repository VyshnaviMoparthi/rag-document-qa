"""Settings, loaded from environment variables prefixed with DOCQA_."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ENV_PREFIX = "DOCQA_"


class Settings(BaseModel):
    environment: Literal["dev", "test", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    data_dir: Path = Path(".docqa")

    # Models
    embedder: Literal["hashing", "openai"] = "hashing"
    generator: Literal["extractive", "openai"] = "extractive"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"
    http_timeout_s: float = Field(default=30.0, gt=0)
    http_max_retries: int = Field(default=3, ge=0, le=6)

    # Chunking
    chunk_max_chars: int = Field(default=700, ge=100, le=8000)
    chunk_overlap_sentences: int = Field(default=1, ge=0, le=5)

    # Retrieval
    top_k: int = Field(default=4, ge=1, le=20)
    candidate_k: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1)
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)
    min_relevance: float = Field(default=0.12, ge=0.0, le=1.0)

    # API
    api_keys: list[str] = Field(default_factory=list)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_question_chars: int = Field(default=1000, ge=10)

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_keys(cls, value: object) -> object:
        if isinstance(value, str):
            return [k.strip() for k in value.split(",") if k.strip()]
        return value

    @model_validator(mode="after")
    def _check(self) -> Settings:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be >= top_k")
        needs_key = "openai" in (self.embedder, self.generator)
        if needs_key and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when an OpenAI model is selected")
        return self

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Settings:
        env = dict(os.environ if environ is None else environ)
        values: dict[str, object] = {
            name: env[f"{ENV_PREFIX}{name.upper()}"]
            for name in cls.model_fields
            if f"{ENV_PREFIX}{name.upper()}" in env
        }
        if "openai_api_key" not in values and env.get("OPENAI_API_KEY"):
            values["openai_api_key"] = env["OPENAI_API_KEY"]
        return cls.model_validate(values)

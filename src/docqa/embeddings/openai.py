"""OpenAI-compatible embeddings client (batched, with retries)."""

from __future__ import annotations

import numpy as np

from docqa.embeddings.base import Matrix, l2_normalize
from docqa.http import UpstreamError, build_client, post_json


class OpenAIEmbedder:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dim: int,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 30.0,
        max_retries: int = 3,
        batch_size: int = 64,
    ) -> None:
        self._model = model
        self._dim = dim
        self._max_retries = max_retries
        self._batch_size = batch_size
        self._client = build_client(base_url, api_key, timeout_s)

    @property
    def name(self) -> str:
        return f"openai-{self._model}-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> Matrix:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            data = post_json(
                self._client,
                "/embeddings",
                {"model": self._model, "input": batch, "dimensions": self._dim},
                max_retries=self._max_retries,
            )
            try:
                items = sorted(data["data"], key=lambda item: item["index"])
                rows += [item["embedding"] for item in items]
            except (KeyError, TypeError) as exc:
                raise UpstreamError(f"malformed embeddings response: {exc}") from exc
        matrix = np.asarray(rows, dtype=np.float32).reshape(len(texts), self._dim)
        return l2_normalize(matrix)

    def close(self) -> None:
        self._client.close()

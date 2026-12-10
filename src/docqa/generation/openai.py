"""LLM answerer for any OpenAI-compatible chat completions API."""

from __future__ import annotations

from docqa.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from docqa.http import UpstreamError, build_client, post_json
from docqa.models import ScoredChunk


class OpenAIGenerator:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self._model = model
        self._max_retries = max_retries
        self._client = build_client(base_url, api_key, timeout_s)

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

    def generate(self, question: str, chunks: list[ScoredChunk]) -> str:
        data = post_json(
            self._client,
            "/chat/completions",
            {
                "model": self._model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(question, chunks)},
                ],
            },
            max_retries=self._max_retries,
        )
        try:
            return str(data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise UpstreamError(f"malformed chat response: {exc}") from exc

    def close(self) -> None:
        self._client.close()

"""Shared HTTP helper for OpenAI-compatible APIs: retries with exponential backoff + jitter."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import Any

import httpx

logger = logging.getLogger(__name__)

RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


class UpstreamError(RuntimeError):
    """The model provider failed after all retries, or returned something unusable."""


def build_client(base_url: str, api_key: str, timeout_s: float) -> httpx.Client:
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=timeout_s,
        headers={"Authorization": f"Bearer {api_key}"},
    )


def post_json(
    client: httpx.Client,
    path: str,
    body: dict[str, Any],
    *,
    max_retries: int,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(path, json=body)
        except httpx.TransportError as exc:
            last = exc
        else:
            if resp.status_code < 400:
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise UpstreamError("provider returned invalid JSON") from exc
                if not isinstance(data, dict):
                    raise UpstreamError("expected a JSON object from the provider")
                return data
            if resp.status_code not in RETRY_STATUS:
                raise UpstreamError(f"provider returned {resp.status_code}: {resp.text[:200]}")
            last = UpstreamError(f"provider returned {resp.status_code}")
        if attempt < max_retries:
            delay = min(10.0, 0.5 * 2**attempt) + random.uniform(0, 0.25)
            logger.warning("provider call failed, retrying", extra={"attempt": attempt + 1})
            sleep(delay)
    raise UpstreamError(f"provider call failed after {max_retries + 1} attempts: {last}")

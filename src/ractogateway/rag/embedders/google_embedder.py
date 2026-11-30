"""Google Gemini embedding provider.

Install with:  pip install ractogateway[google]
"""

from __future__ import annotations

import asyncio
import os
from typing import Any


def _require_google() -> Any:
    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "GoogleEmbedder requires the 'google-genai' package. "
            "Install it with:  pip install ractogateway[google]"
        ) from exc
    return genai


from ractogateway.rag.embedders.base import BaseEmbedder

_KNOWN_DIMS: dict[str, int] = {
    "text-embedding-004": 768,
    "embedding-001": 768,
    "gemini-embedding-001": 3072,
    "text-multilingual-embedding-002": 768,
}


class GoogleEmbedder(BaseEmbedder):
    """Embed texts using the Google Gemini Embeddings API.

    Parameters
    ----------
    model:
        Gemini embedding model (default ``"text-embedding-004"``).
    api_key:
        Gemini API key.  Falls back to ``GEMINI_API_KEY`` env var.
    task_type:
        Gemini task type hint used by :meth:`embed` (e.g.
        ``"RETRIEVAL_DOCUMENT"``).  ``None`` lets the API decide.
    batch_size:
        Maximum number of texts per API call.
    query_task_type:
        Task type used by :meth:`embed_query` / :meth:`aembed_query`
        (default ``"RETRIEVAL_QUERY"``; ``None`` falls back to *task_type*).
    dimensions:
        ``output_dimensionality`` (Matryoshka truncation, e.g. 768 / 1536
        for ``gemini-embedding-001``).
    """

    def __init__(
        self,
        model: str = "text-embedding-004",
        *,
        api_key: str | None = None,
        task_type: str | None = None,
        batch_size: int = 100,
        query_task_type: str | None = "RETRIEVAL_QUERY",
        dimensions: int | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self._task_type = task_type
        self._batch_size = batch_size
        self._query_task_type = query_task_type
        self._dimensions = dimensions

    @property
    def dimension(self) -> int:
        if self._dimensions is not None:
            return self._dimensions
        return _KNOWN_DIMS.get(self._model, -1)

    def _embed_kwargs(self, batch: list[str], task_type: str | None) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self._model, "contents": batch}
        config: dict[str, Any] = {}
        if task_type:
            config["task_type"] = task_type
        if self._dimensions is not None:
            config["output_dimensionality"] = self._dimensions
        if config:
            kw["config"] = config
        return kw

    def _make_client(self) -> Any:
        genai = _require_google()
        kw: dict[str, Any] = {}
        if self._api_key:
            kw["api_key"] = self._api_key
        return genai.Client(**kw)

    def _embed_batch(
        self, client: Any, batch: list[str], task_type: str | None = None
    ) -> list[list[float]]:
        kw = self._embed_kwargs(batch, task_type or self._task_type)
        response = client.models.embed_content(**kw)
        return [emb.values for emb in response.embeddings]

    def _run(self, texts: list[str], task_type: str | None) -> list[list[float]]:
        client = self._make_client()
        results: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            results.extend(self._embed_batch(client, batch, task_type))
        return results

    async def _arun(self, texts: list[str], task_type: str | None) -> list[list[float]]:
        # google-genai exposes its async API under ``client.aio``
        client = self._make_client()
        aio = getattr(client, "aio", None)
        if aio is None:  # pragma: no cover - very old google-genai releases
            return await asyncio.to_thread(self._run, texts, task_type)
        results: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            response = await aio.models.embed_content(**self._embed_kwargs(batch, task_type))
            results.extend(emb.values for emb in response.embeddings)
        return results

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._run(texts, self._task_type)

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await self._arun(texts, self._task_type)

    def embed_query(self, text: str) -> list[float]:
        return self._run([text], self._query_task_type or self._task_type)[0]

    async def aembed_query(self, text: str) -> list[float]:
        return (await self._arun([text], self._query_task_type or self._task_type))[0]

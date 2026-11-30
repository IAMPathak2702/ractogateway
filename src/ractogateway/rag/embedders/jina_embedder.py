"""Jina AI multilingual embedding provider (REST via ``httpx``).

Install with:  pip install ractogateway[rag-http-embed]
"""

from __future__ import annotations

import os
from typing import Any

from ractogateway.rag.embedders._rest import RestEmbedder

JINA_EMBEDDINGS_URL = "https://api.jina.ai/v1/embeddings"

_KNOWN_DIMS: dict[str, int] = {
    "jina-embeddings-v3": 1024,
    "jina-embeddings-v4": 2048,
    "jina-embeddings-v2-base-multilingual": 768,
}


class JinaEmbedder(RestEmbedder):
    """Embed texts using the Jina AI Embeddings API (89+ languages for v3).

    Documents use ``task="retrieval.passage"`` and queries
    ``task="retrieval.query"``.

    Parameters
    ----------
    model:
        Jina model (default ``"jina-embeddings-v3"``).
    api_key:
        Jina API key.  Falls back to ``JINA_API_KEY`` env var.
    batch_size:
        Texts per request.
    normalize:
        L2-normalise output vectors.
    dimensions:
        Matryoshka output size, sent to the API (e.g. 32 ... 1024 for v3).
    document_task / query_task:
        Override the Jina ``task`` for each side (``None`` omits it).
    late_chunking:
        Enable Jina late chunking (documents only).
    timeout:
        Request timeout in seconds.
    max_retries:
        Transport-level connection retries.
    base_url:
        Override the endpoint URL.
    """

    _embedder_name = "JinaEmbedder"

    def __init__(
        self,
        model: str = "jina-embeddings-v3",
        *,
        api_key: str | None = None,
        batch_size: int = 128,
        normalize: bool = True,
        dimensions: int | None = None,
        document_task: str | None = "retrieval.passage",
        query_task: str | None = "retrieval.query",
        late_chunking: bool = False,
        timeout: float | None = 60.0,
        max_retries: int = 2,
        base_url: str = JINA_EMBEDDINGS_URL,
    ) -> None:
        super().__init__(
            url=base_url,
            api_key=api_key or os.environ.get("JINA_API_KEY"),
            batch_size=batch_size,
            normalize=normalize,
            dimensions=dimensions,
            timeout=timeout,
            max_retries=max_retries,
        )
        self._model = model
        self._document_task = document_task
        self._query_task = query_task
        self._late_chunking = late_chunking

    @property
    def model(self) -> str:
        """The model id this embedder was configured with."""
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimensions is not None:
            return self._dimensions
        return _KNOWN_DIMS.get(self._model, -1)

    def _body(self, batch: list[str], *, is_query: bool) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self._model, "input": batch}
        task = self._query_task if is_query else self._document_task
        if task:
            body["task"] = task
        if self._dimensions is not None:
            body["dimensions"] = self._dimensions
        if self._late_chunking and not is_query:
            body["late_chunking"] = True
        return body

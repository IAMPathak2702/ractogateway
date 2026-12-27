"""Voyage AI embedding provider (Anthropic-aligned, best for Claude RAG).

Install with:  pip install ractogateway[rag-voyage]
"""

from __future__ import annotations

import os
from typing import Any


def _require_voyage() -> Any:
    try:
        import voyageai
    except ImportError as exc:
        raise ImportError(
            "VoyageEmbedder requires the 'voyageai' package. "
            "Install it with:  pip install ractogateway[rag-voyage]"
        ) from exc
    return voyageai


from ractogateway.rag.embedders._api import ApiEmbedder

_KNOWN_DIMS: dict[str, int] = {
    "voyage-3": 1024,
    "voyage-3-lite": 512,
    "voyage-3-large": 1024,
    "voyage-3.5": 1024,
    "voyage-3.5-lite": 1024,
    "voyage-code-3": 1024,
    "voyage-finance-2": 1024,
    "voyage-law-2": 1024,
    "voyage-multilingual-2": 1024,
}


class VoyageEmbedder(ApiEmbedder):
    """Embed texts using the Voyage AI API.

    Voyage AI embeddings are optimised for Anthropic Claude RAG pipelines
    and are the recommended choice when using Claude as the generation LLM.

    Parameters
    ----------
    model:
        Voyage model name (default ``"voyage-3"``).
    api_key:
        Voyage API key.  Falls back to ``VOYAGE_API_KEY`` env var.
    input_type:
        ``"query"`` for queries, ``"document"`` for documents to index.
        Using the correct type improves retrieval quality.
    batch_size:
        Maximum texts per API call.
    query_input_type:
        ``input_type`` used by :meth:`embed_query` / :meth:`aembed_query`
        (default ``"query"``).
    dimensions:
        ``output_dimension`` for Matryoshka models (``voyage-3-large``,
        ``voyage-3.5``...: 256 / 512 / 1024 / 2048).
    """

    _DIMS = _KNOWN_DIMS

    def __init__(
        self,
        model: str = "voyage-3",
        *,
        api_key: str | None = None,
        input_type: str | None = "document",
        batch_size: int = 128,
        query_input_type: str | None = "query",
        dimensions: int | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key or os.environ.get("VOYAGE_API_KEY")
        self._document_mode = input_type
        self._batch_size = batch_size
        self._query_mode = query_input_type
        self._dimensions = dimensions

    def _embed_kwargs(self, batch: list[str], input_type: str | None) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self._model, "input": batch}
        if input_type:
            kw["input_type"] = input_type
        if self._dimensions is not None:
            kw["output_dimension"] = self._dimensions
        return kw

    def _connect(self, *, async_: bool) -> Any:
        voyageai = _require_voyage()
        cls = voyageai.AsyncClient if async_ else voyageai.Client
        return cls(api_key=self._api_key) if self._api_key else cls()

    def _request(self, client: Any, batch: list[str], mode: Any) -> Any:
        return client.embed(**self._embed_kwargs(batch, mode))

    def _vectors(self, response: Any, count: int) -> list[list[float]]:
        return list(response.embeddings)

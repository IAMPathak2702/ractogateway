"""Cohere multilingual embedding provider (SDK v5, ``ClientV2``).

Install with:  pip install ractogateway[rag-cohere]
"""

from __future__ import annotations

import os
from typing import Any

from ractogateway.rag.embedders._api import ApiEmbedder
from ractogateway.rag.embedders._utils import (
    get_field,
    require_module,
    to_matrix,
)


def _require_cohere() -> Any:
    return require_module("cohere", "CohereEmbedder", "cohere", "rag-cohere")


_KNOWN_DIMS: dict[str, int] = {
    "embed-v4.0": 1536,
    "embed-multilingual-v3.0": 1024,
    "embed-multilingual-light-v3.0": 384,
    "embed-english-v3.0": 1024,
    "embed-english-light-v3.0": 384,
}

# Models that accept the ``output_dimension`` (Matryoshka) request field.
_MATRYOSHKA_MODELS = frozenset({"embed-v4.0"})

_MAX_BATCH = 96


def _extract_float_embeddings(response: Any) -> list[list[float]]:
    embeddings = get_field(response, "embeddings")
    if isinstance(embeddings, list):  # legacy "embeddings_floats" shape
        return to_matrix(embeddings)
    for name in ("float_", "float"):
        values = get_field(embeddings, name)
        if values is not None:
            return to_matrix(values)
    raise ValueError("Cohere response did not contain float embeddings.")


class CohereEmbedder(ApiEmbedder):
    """Embed texts using the Cohere Embed API (100+ languages).

    Documents are sent with ``input_type="search_document"`` and queries
    with ``input_type="search_query"``.

    Parameters
    ----------
    model:
        Cohere model (default ``"embed-multilingual-v3.0"``; ``"embed-v4.0"``
        is also supported, including Matryoshka ``dimensions``).
    api_key:
        Cohere API key.  Falls back to ``COHERE_API_KEY`` then ``CO_API_KEY``.
    batch_size:
        Texts per request (capped at 96, the API limit).
    normalize:
        L2-normalise output vectors.
    dimensions:
        Output dimensionality.  Sent as ``output_dimension`` for
        ``embed-v4.0``; applied client side for other models.
    document_input_type / query_input_type:
        Override the Cohere ``input_type`` for each side.
    truncate:
        Cohere ``truncate`` policy (``"END"``, ``"START"`` or ``"NONE"``).
    timeout:
        Request timeout in seconds.
    base_url:
        Custom API base URL (e.g. a private deployment).
    """

    _DIMS = _KNOWN_DIMS

    def __init__(
        self,
        model: str = "embed-multilingual-v3.0",
        *,
        api_key: str | None = None,
        batch_size: int = _MAX_BATCH,
        normalize: bool = True,
        dimensions: int | None = None,
        document_input_type: str = "search_document",
        query_input_type: str = "search_query",
        truncate: str | None = "END",
        timeout: float | None = 60.0,
        base_url: str | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key or os.environ.get("COHERE_API_KEY") or os.environ.get("CO_API_KEY")
        self._batch_size = max(1, min(batch_size, _MAX_BATCH))
        self._normalize = normalize
        self._dimensions = dimensions
        self._document_mode = document_input_type
        self._query_mode = query_input_type
        self._truncate = truncate
        self._timeout = timeout
        self._base_url = base_url

    def _client_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if self._api_key:
            kw["api_key"] = self._api_key
        if self._timeout is not None:
            kw["timeout"] = self._timeout
        if self._base_url:
            kw["base_url"] = self._base_url
        return kw

    def _call_kwargs(self, batch: list[str], input_type: str) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "texts": batch,
            "model": self._model,
            "input_type": input_type,
            "embedding_types": ["float"],
        }
        if self._truncate is not None:
            kw["truncate"] = self._truncate
        if self._dimensions is not None and self._model in _MATRYOSHKA_MODELS:
            kw["output_dimension"] = self._dimensions
        return kw

    def _connect(self, *, async_: bool) -> Any:
        cohere = _require_cohere()
        cls = cohere.AsyncClientV2 if async_ else cohere.ClientV2
        return cls(**self._client_kwargs())

    def _request(self, client: Any, batch: list[str], mode: Any) -> Any:
        return client.embed(**self._call_kwargs(batch, mode))

    def _vectors(self, response: Any, count: int) -> list[list[float]]:
        return _extract_float_embeddings(response)

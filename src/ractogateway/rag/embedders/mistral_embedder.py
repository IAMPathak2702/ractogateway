"""Mistral AI embedding provider (REST via ``httpx``).

Install with:  pip install ractogateway[rag-http-embed]
"""

from __future__ import annotations

import os
from typing import Any

from ractogateway.rag.embedders._rest import RestEmbedder

MISTRAL_EMBEDDINGS_URL = "https://api.mistral.ai/v1/embeddings"

_KNOWN_DIMS: dict[str, int] = {
    "mistral-embed": 1024,
    "codestral-embed": 1536,
}

# Models that accept the ``output_dimension`` request field.
_MATRYOSHKA_MODELS = frozenset({"codestral-embed"})


class MistralEmbedder(RestEmbedder):
    """Embed texts using the Mistral Embeddings API.

    ``mistral-embed`` is symmetric, so :meth:`embed_query` sends the same
    request shape as :meth:`embed`.

    Parameters
    ----------
    model:
        Mistral model (default ``"mistral-embed"``).
    api_key:
        Mistral API key.  Falls back to ``MISTRAL_API_KEY`` env var.
    batch_size:
        Texts per request.
    normalize:
        L2-normalise output vectors.
    dimensions:
        Output size.  Sent as ``output_dimension`` for ``codestral-embed``;
        applied client side for other models.
    timeout:
        Request timeout in seconds.
    max_retries:
        Transport-level connection retries.
    base_url:
        Override the endpoint URL.
    """

    _embedder_name = "MistralEmbedder"

    def __init__(
        self,
        model: str = "mistral-embed",
        *,
        api_key: str | None = None,
        batch_size: int = 64,
        normalize: bool = True,
        dimensions: int | None = None,
        timeout: float | None = 60.0,
        max_retries: int = 2,
        base_url: str = MISTRAL_EMBEDDINGS_URL,
    ) -> None:
        super().__init__(
            url=base_url,
            api_key=api_key or os.environ.get("MISTRAL_API_KEY"),
            batch_size=batch_size,
            normalize=normalize,
            dimensions=dimensions,
            timeout=timeout,
            max_retries=max_retries,
        )
        self._model = model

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
        if self._dimensions is not None and self._model in _MATRYOSHKA_MODELS:
            body["output_dimension"] = self._dimensions
        return body

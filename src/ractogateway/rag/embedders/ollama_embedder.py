"""Local multilingual embeddings served by an Ollama server.

Install with:  pip install ractogateway[ollama]
"""

from __future__ import annotations

import os
from typing import Any

from ractogateway.rag.embedders._api import ApiEmbedder
from ractogateway.rag.embedders._utils import (
    get_field,
    require_module,
    resolve_prefixes,
    to_matrix,
)


def _require_ollama() -> Any:
    return require_module("ollama", "OllamaEmbedder", "ollama", "ollama")


_KNOWN_DIMS: dict[str, int] = {
    "bge-m3": 1024,
    "snowflake-arctic-embed2": 1024,
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "granite-embedding:278m": 768,
    "paraphrase-multilingual": 768,
}


class OllamaEmbedder(ApiEmbedder):
    """Embed texts with a local Ollama server (``/api/embed``).

    Pull a model first, e.g. ``ollama pull bge-m3``.

    Parameters
    ----------
    model:
        Ollama embedding model (default ``"bge-m3"``, 100+ languages).
    host:
        Ollama server URL.  Falls back to ``OLLAMA_HOST`` env var, then the
        library default (``http://localhost:11434``).
    batch_size:
        Texts per ``embed`` request.
    normalize:
        L2-normalise output vectors.
    dimensions:
        Truncate vectors to the first *N* dimensions (client side).
    query_prefix / document_prefix:
        ``None`` auto-detects (E5 models get ``"query: "`` / ``"passage: "``).
    timeout:
        HTTP timeout in seconds.
    truncate:
        Let the server truncate inputs that exceed the context window.
    keep_alive:
        How long the model stays loaded (e.g. ``"5m"``); ``None`` = default.
    """

    _DIMS = _KNOWN_DIMS

    def __init__(
        self,
        model: str = "bge-m3",
        *,
        host: str | None = None,
        batch_size: int = 64,
        normalize: bool = True,
        dimensions: int | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        timeout: float | None = 120.0,
        truncate: bool = True,
        keep_alive: str | float | None = None,
    ) -> None:
        self._model = model
        self._host = host or os.environ.get("OLLAMA_HOST")
        self._batch_size = batch_size
        self._normalize = normalize
        self._dimensions = dimensions
        self._query_mode, self._document_mode = resolve_prefixes(
            model, query_prefix, document_prefix
        )
        self._timeout = timeout
        self._truncate = truncate
        self._keep_alive = keep_alive

    def _client_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if self._host:
            kw["host"] = self._host
        if self._timeout is not None:
            kw["timeout"] = self._timeout
        return kw

    def _call_kwargs(self, batch: list[str]) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self._model, "input": batch, "truncate": self._truncate}
        if self._keep_alive is not None:
            kw["keep_alive"] = self._keep_alive
        return kw

    def _connect(self, *, async_: bool) -> Any:
        ollama = _require_ollama()
        cls = ollama.AsyncClient if async_ else ollama.Client
        return cls(**self._client_kwargs())

    def _request(self, client: Any, batch: list[str], mode: Any) -> Any:
        return client.embed(**self._call_kwargs([mode + text for text in batch]))

    def _vectors(self, response: Any, count: int) -> list[list[float]]:
        return to_matrix(get_field(response, "embeddings", []))

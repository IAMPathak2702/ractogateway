"""Local CPU-friendly multilingual embeddings via ``fastembed`` (ONNX Runtime).

Install with:  pip install ractogateway[rag-fastembed]
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from ractogateway.rag.embedders._utils import (
    postprocess,
    require_module,
    resolve_prefixes,
    to_matrix,
)
from ractogateway.rag.embedders.base import BaseEmbedder


def _require_fastembed() -> Any:
    return require_module("fastembed", "FastEmbedEmbedder", "fastembed", "rag-fastembed")


_KNOWN_DIMS: dict[str, int] = {
    "intfloat/multilingual-e5-large": 1024,
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
    "jinaai/jina-embeddings-v3": 1024,
    "BAAI/bge-small-en-v1.5": 384,
}


class FastEmbedEmbedder(BaseEmbedder):
    """Embed texts locally with `fastembed` (ONNX, no PyTorch, CPU-friendly).

    Uses ``query_embed`` / ``passage_embed`` when the installed fastembed
    version provides them, falling back to ``embed``.

    Parameters
    ----------
    model:
        fastembed model name (default ``"intfloat/multilingual-e5-large"``).
    batch_size:
        Texts per ONNX inference batch.
    normalize:
        L2-normalise output vectors.
    dimensions:
        Truncate vectors to the first *N* dimensions (Matryoshka models).
    query_prefix / document_prefix:
        ``None`` auto-detects (``"query: "`` / ``"passage: "`` for E5 models).
    cache_dir:
        Where fastembed stores downloaded ONNX weights.
    threads:
        ONNX Runtime intra-op threads (``None`` = library default).
    model_kwargs:
        Extra keyword arguments forwarded to ``fastembed.TextEmbedding``.
    """

    def __init__(
        self,
        model: str = "intfloat/multilingual-e5-large",
        *,
        batch_size: int = 64,
        normalize: bool = True,
        dimensions: int | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        cache_dir: str | None = None,
        threads: int | None = None,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._model_name = model
        self._batch_size = batch_size
        self._normalize = normalize
        self._dimensions = dimensions
        self._query_prefix, self._document_prefix = resolve_prefixes(
            model, query_prefix, document_prefix
        )
        self._cache_dir = cache_dir
        self._threads = threads
        self._model_kwargs = dict(model_kwargs or {})
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        """The model id this embedder was configured with."""
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dimensions is not None:
            return self._dimensions
        return _KNOWN_DIMS.get(self._model_name, -1)

    def _get_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    fastembed = _require_fastembed()
                    kw: dict[str, Any] = dict(self._model_kwargs)
                    if self._cache_dir is not None:
                        kw["cache_dir"] = self._cache_dir
                    if self._threads is not None:
                        kw["threads"] = self._threads
                    self._model = fastembed.TextEmbedding(model_name=self._model_name, **kw)
        return self._model

    def _finish(self, raw: Any) -> list[list[float]]:
        return postprocess(
            to_matrix(list(raw)), dimensions=self._dimensions, normalize=self._normalize
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        inputs = [self._document_prefix + t for t in texts]
        fn = getattr(model, "passage_embed", None) or model.embed
        return self._finish(fn(inputs, batch_size=self._batch_size))

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed, texts)

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        query = self._query_prefix + text
        fn = getattr(model, "query_embed", None)
        raw = fn([query]) if fn is not None else model.embed([query], batch_size=1)
        return self._finish(raw)[0]

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)

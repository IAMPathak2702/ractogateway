"""Batching and query / document handling shared by the API embedders."""

from __future__ import annotations

from typing import Any, ClassVar

from ractogateway._steps import Steps, adrive, drive
from ractogateway.rag.embedders._utils import batched, postprocess
from ractogateway.rag.embedders.base import BaseEmbedder


class ModelEmbedder(BaseEmbedder):
    """Embedder for a named model whose vector sizes are known."""

    #: Vector size per model.
    _DIMS: ClassVar[dict[str, int]] = {}

    _model: str
    _dimensions: int | None = None
    _normalize: bool = False

    @property
    def model(self) -> str:
        """The model id this embedder was configured with."""
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimensions is not None:
            return self._dimensions
        return self._DIMS.get(self._model, -1)

    def _finish(self, vectors: list[list[float]]) -> list[list[float]]:
        return postprocess(vectors, dimensions=self._dimensions, normalize=self._normalize)


class ApiEmbedder(ModelEmbedder):
    """Embedder that calls a provider SDK once per batch.

    ``_document_mode`` / ``_query_mode`` hold whatever tells the two sides apart
    for the provider: a text prefix, an input type or a task type.
    """

    _batch_size: int
    _document_mode: Any = None
    _query_mode: Any = None

    def _connect(self, *, async_: bool) -> Any:
        """Build the SDK client."""
        raise NotImplementedError

    def _request(self, client: Any, batch: list[str], mode: Any) -> Any:
        """Embed one batch (an async client returns an awaitable)."""
        raise NotImplementedError

    def _vectors(self, response: Any, count: int) -> list[list[float]]:
        """Vectors of one response, in input order."""
        raise NotImplementedError

    def _embed_steps(
        self, texts: list[str], mode: Any, *, async_: bool = False
    ) -> Steps[list[list[float]]]:
        client = self._connect(async_=async_)
        out: list[list[float]] = []
        for batch in batched(texts, self._batch_size):
            response = yield self._request(client, batch, mode)
            out.extend(self._vectors(response, len(batch)))
        return self._finish(out)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return drive(self._embed_steps(texts, self._document_mode))

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await adrive(self._embed_steps(texts, self._document_mode, async_=True))

    def embed_query(self, text: str) -> list[float]:
        return drive(self._embed_steps([text], self._query_mode))[0]

    async def aembed_query(self, text: str) -> list[float]:
        return (await adrive(self._embed_steps([text], self._query_mode, async_=True)))[0]


__all__ = ["ApiEmbedder", "ModelEmbedder"]

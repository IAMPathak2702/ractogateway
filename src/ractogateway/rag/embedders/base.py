"""Abstract base class for embedding providers."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """Embed a list of texts into dense float vectors.

    All embedders implement both sync :meth:`embed` and async :meth:`aembed`
    variants (document side), plus :meth:`embed_query` / :meth:`aembed_query`
    (query side).  The dimension of returned vectors is declared via the
    :attr:`dimension` property (``-1`` if unknown until the first call).
    """

    @property
    def dimension(self) -> int:
        """Dimensionality of the embedding vectors.

        Returns ``-1`` if not known until after the first call.
        """
        return -1

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* synchronously.

        Parameters
        ----------
        texts:
            Non-empty list of strings to embed.

        Returns
        -------
        list[list[float]]
            One embedding vector per input text, in the same order.
        """

    @abstractmethod
    async def aembed(self, texts: list[str]) -> list[list[float]]:
        """Async variant of :meth:`embed`."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search *query*.

        Retrieval models are often asymmetric: queries and documents are
        encoded differently (prefixes such as ``"query: "`` for E5 models, or
        an ``input_type`` / ``task_type`` flag for cloud APIs).  :meth:`embed`
        is the document / passage side; this method is the query side.

        The default implementation simply delegates to :meth:`embed`, so
        existing subclasses keep working unchanged.  Providers that support
        query/document asymmetry override it.
        """
        return self.embed([text])[0]

    async def aembed_query(self, text: str) -> list[float]:
        """Async variant of :meth:`embed_query`."""
        return (await self.aembed([text]))[0]

"""Google Gemini embedding provider.

Install with:  pip install ractogateway[google]
"""

from __future__ import annotations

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


from ractogateway.rag.embedders._api import ApiEmbedder

_KNOWN_DIMS: dict[str, int] = {
    "gemini-embedding-2": 3072,
    "text-embedding-004": 768,
    "embedding-001": 768,
    "gemini-embedding-001": 3072,
    "text-multilingual-embedding-002": 768,
}

#: gemini-embedding-2 rejects ``task_type``; the task goes into the text instead
#: (https://ai.google.dev/gemini-api/docs/embeddings).
_TASK_PREFIXES: dict[str, str] = {
    "RETRIEVAL_QUERY": "task: search result | query: ",
    "RETRIEVAL_DOCUMENT": "title: none | text: ",
    "QUESTION_ANSWERING": "task: question answering | query: ",
    "FACT_VERIFICATION": "task: fact checking | query: ",
    "CODE_RETRIEVAL_QUERY": "task: code retrieval | query: ",
    "CLASSIFICATION": "task: classification | query: ",
    "CLUSTERING": "task: clustering | query: ",
    "SEMANTIC_SIMILARITY": "task: sentence similarity | query: ",
}


def _is_gemini_embedding_2(model: str) -> bool:
    return model.rpartition("/")[2].startswith("gemini-embedding-2")


def _task_prefix(task_type: str | None) -> str:
    if not task_type:
        return ""
    try:
        return _TASK_PREFIXES[task_type.upper()]
    except KeyError:
        known = ", ".join(sorted(_TASK_PREFIXES))
        raise ValueError(f"Unknown Gemini task type {task_type!r}. Known: {known}") from None


class GoogleEmbedder(ApiEmbedder):
    """Embed texts using the Google Gemini Embeddings API.

    Parameters
    ----------
    model:
        Gemini embedding model (default ``"gemini-embedding-2"``).
    api_key:
        Gemini API key.  Falls back to ``GEMINI_API_KEY`` env var.
    task_type:
        Gemini task type hint used by :meth:`embed` (e.g.
        ``"RETRIEVAL_DOCUMENT"``).  ``None`` lets the API decide.
        ``gemini-embedding-2`` has no task type parameter, so the matching
        instruction is added in front of each text instead.
    batch_size:
        Maximum number of texts per API call.
    query_task_type:
        Task type used by :meth:`embed_query` / :meth:`aembed_query`
        (default ``"RETRIEVAL_QUERY"``; ``None`` falls back to *task_type*).
    dimensions:
        ``output_dimensionality`` (Matryoshka truncation, e.g. 768 / 1536
        for ``gemini-embedding-2``).
    """

    _DIMS = _KNOWN_DIMS

    def __init__(
        self,
        model: str = "gemini-embedding-2",
        *,
        api_key: str | None = None,
        task_type: str | None = None,
        batch_size: int = 100,
        query_task_type: str | None = "RETRIEVAL_QUERY",
        dimensions: int | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self._document_mode = task_type
        self._batch_size = batch_size
        self._query_mode = query_task_type or task_type
        self._dimensions = dimensions

    def _embed_kwargs(self, batch: list[str], task_type: str | None) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self._model, "contents": batch}
        config: dict[str, Any] = {}
        if _is_gemini_embedding_2(self._model):
            # A plain list of strings would come back as one merged vector; one
            # Content per text gives one vector per text.
            prefix = _task_prefix(task_type)
            kw["contents"] = [{"parts": [{"text": prefix + text}]} for text in batch]
        elif task_type:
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

    def _connect(self, *, async_: bool) -> Any:
        client = self._make_client()
        return client.aio if async_ else client

    def _request(self, client: Any, batch: list[str], mode: Any) -> Any:
        return client.models.embed_content(**self._embed_kwargs(batch, mode))

    def _vectors(self, response: Any, count: int) -> list[list[float]]:
        return [embedding.values for embedding in response.embeddings]

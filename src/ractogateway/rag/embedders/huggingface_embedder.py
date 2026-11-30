"""Multilingual embeddings via Hugging Face Inference (serverless, Endpoints or TEI).

Install with:  pip install ractogateway[huggingface]
"""

from __future__ import annotations

import os
from typing import Any

from ractogateway.rag.embedders._utils import (
    batched,
    mean_pool,
    postprocess,
    require_module,
    resolve_prefixes,
    to_float_list,
)
from ractogateway.rag.embedders.base import BaseEmbedder


def _require_hf_hub() -> Any:
    return require_module(
        "huggingface_hub", "HuggingFaceInferenceEmbedder", "huggingface_hub", "huggingface"
    )


_KNOWN_DIMS: dict[str, int] = {
    "BAAI/bge-m3": 1024,
    "intfloat/multilingual-e5-small": 384,
    "intfloat/multilingual-e5-base": 768,
    "intfloat/multilingual-e5-large": 1024,
    "intfloat/multilingual-e5-large-instruct": 1024,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
}


def _depth(obj: Any) -> int:
    d = 0
    while isinstance(obj, list) and obj:
        d += 1
        obj = obj[0]
    return d


def _pool_output(raw: Any, n_inputs: int) -> list[list[float]]:
    """Normalise ``feature_extraction`` output to one sentence vector per input.

    Handles sentence-level ``(n, dim)`` output as well as token-level
    ``(n, tokens, dim)`` / ``(tokens, dim)`` output (mean pooled).
    """
    data = raw.tolist() if hasattr(raw, "tolist") else raw
    depth = _depth(data)
    if depth == 1:
        return [to_float_list(data)]
    if depth == 2:  # noqa: PLR2004
        if n_inputs == 1 and len(data) != 1:
            return [mean_pool([to_float_list(t) for t in data])]
        return [to_float_list(row) for row in data]
    if depth == 3:  # noqa: PLR2004
        return [mean_pool([to_float_list(t) for t in seq]) for seq in data]
    raise ValueError(f"Unexpected feature_extraction output shape (depth={depth}).")


class HuggingFaceInferenceEmbedder(BaseEmbedder):
    """Embed texts via ``huggingface_hub.InferenceClient.feature_extraction``.

    Works with the HF serverless Inference API / Inference Providers,
    dedicated Inference Endpoints, and self-hosted
    `Text Embeddings Inference <https://github.com/huggingface/text-embeddings-inference>`_
    (pass ``base_url="http://localhost:8080"``).  Token-level outputs are
    mean pooled into one vector per text.

    Parameters
    ----------
    model:
        Model id (default ``"BAAI/bge-m3"``).  Ignored when *base_url* is set.
    api_key:
        HF token.  Falls back to ``HF_TOKEN`` env var.
    base_url:
        URL of an Inference Endpoint or TEI server.
    provider:
        Optional Inference Provider name (e.g. ``"hf-inference"``).
    batch_size:
        Texts per request.
    normalize:
        L2-normalise output vectors (client side).
    dimensions:
        Truncate vectors to the first *N* dimensions (client side).
    query_prefix / document_prefix:
        ``None`` auto-detects (E5 models get ``"query: "`` / ``"passage: "``).
    timeout:
        Request timeout in seconds.
    truncate:
        Ask the server to truncate over-long inputs.
    """

    def __init__(
        self,
        model: str = "BAAI/bge-m3",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str | None = None,
        batch_size: int = 32,
        normalize: bool = True,
        dimensions: int | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        timeout: float | None = 60.0,
        truncate: bool | None = True,
    ) -> None:
        self._model = model
        self._api_key = api_key or os.environ.get("HF_TOKEN")
        self._base_url = base_url
        self._provider = provider
        self._batch_size = batch_size
        self._normalize = normalize
        self._dimensions = dimensions
        self._query_prefix, self._document_prefix = resolve_prefixes(
            model, query_prefix, document_prefix
        )
        self._timeout = timeout
        self._truncate = truncate

    @property
    def model(self) -> str:
        """The model id this embedder was configured with."""
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimensions is not None:
            return self._dimensions
        return _KNOWN_DIMS.get(self._model, -1)

    def _client_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if self._base_url:
            kw["base_url"] = self._base_url
        else:
            kw["model"] = self._model
        if self._api_key:
            kw["token"] = self._api_key
        if self._timeout is not None:
            kw["timeout"] = self._timeout
        if self._provider:
            kw["provider"] = self._provider
        return kw

    def _call_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if self._truncate is not None:
            kw["truncate"] = self._truncate
        return kw

    def _finish(self, vectors: list[list[float]]) -> list[list[float]]:
        return postprocess(vectors, dimensions=self._dimensions, normalize=self._normalize)

    def _run(self, texts: list[str], prefix: str) -> list[list[float]]:
        hf = _require_hf_hub()
        client = hf.InferenceClient(**self._client_kwargs())
        out: list[list[float]] = []
        for batch in batched([prefix + t for t in texts], self._batch_size):
            payload: Any = batch[0] if len(batch) == 1 else batch
            raw = client.feature_extraction(payload, **self._call_kwargs())
            out.extend(_pool_output(raw, len(batch)))
        return self._finish(out)

    async def _arun(self, texts: list[str], prefix: str) -> list[list[float]]:
        hf = _require_hf_hub()
        client = hf.AsyncInferenceClient(**self._client_kwargs())
        out: list[list[float]] = []
        for batch in batched([prefix + t for t in texts], self._batch_size):
            payload: Any = batch[0] if len(batch) == 1 else batch
            raw = await client.feature_extraction(payload, **self._call_kwargs())
            out.extend(_pool_output(raw, len(batch)))
        return self._finish(out)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._run(texts, self._document_prefix)

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await self._arun(texts, self._document_prefix)

    def embed_query(self, text: str) -> list[float]:
        return self._run([text], self._query_prefix)[0]

    async def aembed_query(self, text: str) -> list[float]:
        return (await self._arun([text], self._query_prefix))[0]

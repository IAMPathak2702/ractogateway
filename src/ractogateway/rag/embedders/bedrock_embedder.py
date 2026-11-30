"""AWS Bedrock embedding provider (Amazon Titan + Cohere on Bedrock).

Install with:  pip install ractogateway[bedrock]
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ractogateway.rag.embedders._utils import (
    batched,
    get_field,
    postprocess,
    require_module,
    to_float_list,
    to_matrix,
)
from ractogateway.rag.embedders.base import BaseEmbedder


def _require_boto3() -> Any:
    return require_module("boto3", "BedrockEmbedder", "boto3", "bedrock")


_KNOWN_DIMS: dict[str, int] = {
    "amazon.titan-embed-text-v2:0": 1024,
    "amazon.titan-embed-text-v1": 1536,
    "cohere.embed-multilingual-v3": 1024,
    "cohere.embed-english-v3": 1024,
    "cohere.embed-v4:0": 1536,
}

_TITAN_V2_DIMS = frozenset({256, 512, 1024})
_COHERE_MAX_BATCH = 96


def _base_model_id(model: str) -> str:
    """Strip a cross-region inference-profile prefix (``us.`` / ``eu.`` / ``apac.``)."""
    head, _, rest = model.partition(".")
    if head in {"us", "eu", "apac", "global"} and rest:
        return rest
    return model


class BedrockEmbedder(BaseEmbedder):
    """Embed texts using AWS Bedrock ``invoke_model``.

    Supported model families:

    * **Amazon Titan Text Embeddings** (``amazon.titan-embed-text-v2:0``,
      100+ languages) -- one text per call; ``dimensions`` (256/512/1024)
      and ``normalize`` are sent in the request body.
    * **Cohere on Bedrock** (``cohere.embed-multilingual-v3``,
      ``cohere.embed-v4:0``) -- batched (max 96), with
      ``input_type="search_document"`` / ``"search_query"``.

    Parameters
    ----------
    model:
        Bedrock model id (default ``"amazon.titan-embed-text-v2:0"``).
    region_name:
        AWS region.  Falls back to ``AWS_REGION`` / ``AWS_DEFAULT_REGION``.
    batch_size:
        Texts per request for Cohere models (Titan is always 1).
    normalize:
        L2-normalise output vectors.
    dimensions:
        Output size (Titan v2: 256/512/1024; Cohere v4: 256/512/1024/1536;
        otherwise truncated client side).
    client:
        Pre-built ``bedrock-runtime`` client (skips boto3 session setup).
    aws_access_key_id / aws_secret_access_key / aws_session_token / profile_name:
        Optional explicit credentials (default: the standard boto3 chain).
    max_concurrency:
        Thread-pool parallelism for Titan's one-text-per-call requests.
    """

    def __init__(
        self,
        model: str = "amazon.titan-embed-text-v2:0",
        *,
        region_name: str | None = None,
        batch_size: int = _COHERE_MAX_BATCH,
        normalize: bool = True,
        dimensions: int | None = None,
        client: Any = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        profile_name: str | None = None,
        max_concurrency: int = 8,
    ) -> None:
        self._model = model
        self._region = (
            region_name or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        )
        self._batch_size = max(1, min(batch_size, _COHERE_MAX_BATCH))
        self._normalize = normalize
        self._dimensions = dimensions
        self._client = client
        self._creds = {
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "aws_session_token": aws_session_token,
        }
        self._profile_name = profile_name
        self._max_concurrency = max(1, max_concurrency)
        self._lock = threading.Lock()
        base = _base_model_id(model)
        self._is_titan = base.startswith("amazon.titan-embed")
        self._is_titan_v2 = base.startswith("amazon.titan-embed-text-v2")
        self._is_cohere = base.startswith("cohere.embed")
        self._is_cohere_v4 = base.startswith("cohere.embed-v4")
        if not (self._is_titan or self._is_cohere):
            raise ValueError(
                f"Unsupported Bedrock embedding model {model!r}. "
                "Use an 'amazon.titan-embed-*' or 'cohere.embed-*' model id."
            )

    @property
    def model(self) -> str:
        """The model id this embedder was configured with."""
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimensions is not None:
            return self._dimensions
        return _KNOWN_DIMS.get(_base_model_id(self._model), -1)

    def _get_client(self) -> Any:
        if self._client is None:
            with self._lock:
                if self._client is None:
                    boto3 = _require_boto3()
                    session_kw: dict[str, Any] = {k: v for k, v in self._creds.items() if v}
                    if self._profile_name:
                        session_kw["profile_name"] = self._profile_name
                    session = boto3.Session(**session_kw)
                    client_kw: dict[str, Any] = {}
                    if self._region:
                        client_kw["region_name"] = self._region
                    self._client = session.client("bedrock-runtime", **client_kw)
        return self._client

    def _invoke(self, body: dict[str, Any]) -> Any:
        response = self._get_client().invoke_model(
            modelId=self._model,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        raw = response["body"]
        data = raw.read() if hasattr(raw, "read") else raw
        return json.loads(data)

    # -- Titan -------------------------------------------------------------

    def _titan_one(self, text: str) -> list[float]:
        body: dict[str, Any] = {"inputText": text}
        if self._is_titan_v2:
            if self._dimensions in _TITAN_V2_DIMS:
                body["dimensions"] = self._dimensions
            body["normalize"] = self._normalize
        return to_float_list(get_field(self._invoke(body), "embedding"))

    def _titan(self, texts: list[str]) -> list[list[float]]:
        if len(texts) <= 1 or self._max_concurrency == 1:
            return [self._titan_one(t) for t in texts]
        self._get_client()  # initialise once, outside the worker threads
        with ThreadPoolExecutor(max_workers=self._max_concurrency) as pool:
            return list(pool.map(self._titan_one, texts))

    # -- Cohere ------------------------------------------------------------

    def _cohere(self, texts: list[str], input_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in batched(texts, self._batch_size):
            body: dict[str, Any] = {"texts": batch, "input_type": input_type, "truncate": "END"}
            if self._is_cohere_v4:
                body["embedding_types"] = ["float"]
                if self._dimensions is not None:
                    body["output_dimension"] = self._dimensions
            embeddings = get_field(self._invoke(body), "embeddings")
            if isinstance(embeddings, dict):
                embeddings = embeddings.get("float")
            out.extend(to_matrix(embeddings or []))
        return out

    # -- BaseEmbedder ------------------------------------------------------

    def _run(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        if not texts:
            return []
        if self._is_titan:
            vectors = self._titan(texts)
        else:
            vectors = self._cohere(texts, "search_query" if is_query else "search_document")
        return postprocess(vectors, dimensions=self._dimensions, normalize=self._normalize)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._run(texts, is_query=False)

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._run, texts, is_query=False)

    def embed_query(self, text: str) -> list[float]:
        return self._run([text], is_query=True)[0]

    async def aembed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._run, [text], is_query=True))[0]

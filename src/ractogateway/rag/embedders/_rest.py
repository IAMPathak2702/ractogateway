"""Shared ``httpx`` plumbing for REST-based embedding providers."""

from __future__ import annotations

from typing import Any

from ractogateway.rag.embedders._utils import (
    batched,
    get_field,
    postprocess,
    require_module,
    to_float_list,
)
from ractogateway.rag.embedders.base import BaseEmbedder


def parse_openai_style(payload: Any) -> list[list[float]]:
    """Parse ``{"data": [{"index": i, "embedding": [...]}, ...]}`` responses."""
    data = get_field(payload, "data") or []
    items = sorted(data, key=lambda d: int(get_field(d, "index", 0) or 0))
    return [to_float_list(get_field(d, "embedding")) for d in items]


class RestEmbedder(BaseEmbedder):
    """Base class for embedders talking to a JSON ``POST`` endpoint via httpx.

    Subclasses implement :meth:`_body` (request JSON for one batch) and may
    override :meth:`_parse`.
    """

    _embedder_name = "RestEmbedder"
    _extra = "rag-http-embed"

    def __init__(
        self,
        *,
        url: str,
        api_key: str | None,
        batch_size: int,
        normalize: bool,
        dimensions: int | None,
        timeout: float | None,
        max_retries: int,
    ) -> None:
        self._url = url
        self._api_key = api_key
        self._batch_size = batch_size
        self._normalize = normalize
        self._dimensions = dimensions
        self._timeout = timeout
        self._max_retries = max_retries

    # -- hooks -------------------------------------------------------------

    def _body(self, batch: list[str], *, is_query: bool) -> dict[str, Any]:
        raise NotImplementedError

    def _parse(self, payload: Any) -> list[list[float]]:
        return parse_openai_style(payload)

    # -- plumbing ----------------------------------------------------------

    def _httpx(self) -> Any:
        return require_module("httpx", self._embedder_name, "httpx", self._extra)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _client_kwargs(self, httpx: Any) -> dict[str, Any]:
        kw: dict[str, Any] = {"timeout": self._timeout, "headers": self._headers()}
        if self._max_retries > 0:
            kw["transport"] = httpx.HTTPTransport(retries=self._max_retries)
        return kw

    def _aclient_kwargs(self, httpx: Any) -> dict[str, Any]:
        kw: dict[str, Any] = {"timeout": self._timeout, "headers": self._headers()}
        if self._max_retries > 0:
            kw["transport"] = httpx.AsyncHTTPTransport(retries=self._max_retries)
        return kw

    def _finish(self, vectors: list[list[float]]) -> list[list[float]]:
        return postprocess(vectors, dimensions=self._dimensions, normalize=self._normalize)

    def _run(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        httpx = self._httpx()
        out: list[list[float]] = []
        with httpx.Client(**self._client_kwargs(httpx)) as client:
            for batch in batched(texts, self._batch_size):
                resp = client.post(self._url, json=self._body(batch, is_query=is_query))
                resp.raise_for_status()
                out.extend(self._parse(resp.json()))
        return self._finish(out)

    async def _arun(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        httpx = self._httpx()
        out: list[list[float]] = []
        async with httpx.AsyncClient(**self._aclient_kwargs(httpx)) as client:
            for batch in batched(texts, self._batch_size):
                resp = await client.post(self._url, json=self._body(batch, is_query=is_query))
                resp.raise_for_status()
                out.extend(self._parse(resp.json()))
        return self._finish(out)

    # -- BaseEmbedder ------------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._run(texts, is_query=False)

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await self._arun(texts, is_query=False)

    def embed_query(self, text: str) -> list[float]:
        return self._run([text], is_query=True)[0]

    async def aembed_query(self, text: str) -> list[float]:
        return (await self._arun([text], is_query=True))[0]

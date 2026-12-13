"""Ollama Developer Kit — production-grade local model interface.

Usage::

    from ractogateway import ollama_developer_kit as local

    kit = local.OllamaDeveloperKit(model="llama3.2", default_prompt=my_prompt)
    response = kit.chat(local.ChatConfig(user_message="Hello"))

    for chunk in kit.stream(local.ChatConfig(user_message="Hello")):
        print(chunk.delta.text, end="", flush=True)

No API key is needed. Start the Ollama server and pull a model first::

    ollama serve          # starts server at http://localhost:11434
    ollama pull llama3.2  # download the model
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from ractogateway._chat_pipeline import ChatPipelineMixin
from ractogateway._models.chat import ChatConfig
from ractogateway._models.embedding import EmbeddingConfig, EmbeddingResponse, EmbeddingVector
from ractogateway._models.stream import StreamChunk, StreamDelta
from ractogateway.adapters.base import FinishReason, ToolCallResult
from ractogateway.adapters.ollama_kit import OllamaLLMKit
from ractogateway.prompts.engine import RactoPrompt

if TYPE_CHECKING:
    from ractogateway.cache.exact_cache import ExactMatchCache
    from ractogateway.cache.semantic_cache import SemanticCache
    from ractogateway.resilience import RetryPolicy
    from ractogateway.routing.router import CostAwareRouter
    from ractogateway.telemetry.metrics import GatewayMetricsMiddleware
    from ractogateway.telemetry.tracer import RactoTracer
    from ractogateway.truncation.truncator import TokenTruncator


def _require_ollama() -> Any:
    try:
        import ollama
    except ImportError as exc:
        raise ImportError(
            "The 'ollama' package is required for OllamaDeveloperKit. "
            "Install it with:  pip install ractogateway[ollama]"
        ) from exc
    return ollama


class OllamaDeveloperKit(ChatPipelineMixin):
    """Complete Ollama local-model developer kit — chat, stream, embeddings,
    and optional performance/cost optimisation middleware.

    Connects to a locally-running Ollama server.  No API key required.

    Parameters
    ----------
    model:
        Model name as reported by ``ollama list``
        (e.g. ``"llama3.2"``, ``"mistral"``, ``"qwen2.5"``).
        Use ``"auto"`` when a :class:`~ractogateway.routing.CostAwareRouter`
        is provided — the router will select the model per-request.
    base_url:
        Ollama server base URL.  Defaults to ``http://localhost:11434``.
    embedding_model:
        Default model for embedding calls.  Defaults to ``"nomic-embed-text"``.
    default_prompt:
        RACTO prompt used when ``ChatConfig.prompt`` is ``None``.
    exact_cache:
        Optional :class:`~ractogateway.cache.ExactMatchCache`.
    semantic_cache:
        Optional :class:`~ractogateway.cache.SemanticCache`.
    router:
        Optional :class:`~ractogateway.routing.CostAwareRouter`.
        **Required** when ``model="auto"``.
    truncator:
        Optional :class:`~ractogateway.truncation.TokenTruncator`.
    tracer:
        Optional :class:`~ractogateway.telemetry.RactoTracer`.
    retry:
        Optional :class:`~ractogateway.resilience.RetryPolicy`.  Retries rate
        limits (429), transient 5xx errors, timeouts and dropped connections
        with exponential backoff on every ``chat`` / ``achat`` call.
    metrics:
        Optional :class:`~ractogateway.telemetry.GatewayMetricsMiddleware`.
    """

    provider: str = "ollama"

    def __init__(
        self,
        model: str = "llama3.2",
        *,
        base_url: str = "http://localhost:11434",
        embedding_model: str = "nomic-embed-text",
        default_prompt: RactoPrompt | None = None,
        exact_cache: ExactMatchCache | None = None,
        semantic_cache: SemanticCache | None = None,
        router: CostAwareRouter | None = None,
        truncator: TokenTruncator | None = None,
        tracer: RactoTracer | None = None,
        metrics: GatewayMetricsMiddleware | None = None,
        retry: RetryPolicy | None = None,
    ) -> None:
        if model == "auto" and router is None:
            raise ValueError(
                "model='auto' requires a CostAwareRouter.  "
                "Pass router=CostAwareRouter([...]) to the kit."
            )
        self._model = model
        self._base_url = base_url
        self._embedding_model = embedding_model
        self._default_prompt = default_prompt
        self._exact_cache = exact_cache
        self._semantic_cache = semantic_cache
        self._router = router
        self._truncator = truncator
        self._tracer = tracer
        self._metrics = metrics
        self._retry = retry
        self._adapters: dict[str, OllamaLLMKit] = {}
        if model != "auto":
            self._adapter = self._get_adapter(model)
        else:
            self._adapter = self._get_adapter("llama3.2")  # placeholder

    # ------------------------------------------------------------------
    # Adapter pool
    # ------------------------------------------------------------------

    def _get_adapter(self, model: str) -> OllamaLLMKit:
        """Return (or lazily create) an adapter for *model*."""
        if model not in self._adapters:
            self._adapters[model] = OllamaLLMKit(model=model, base_url=self._base_url)
        adapter = self._adapters[model]
        adapter.retry_policy = self._retry
        return adapter

    # ------------------------------------------------------------------
    # Ollama client factory (for streaming / embeddings)
    # ------------------------------------------------------------------

    def _sync_client(self) -> Any:
        """Cached sync SDK client (one connection pool reused across calls)."""
        from ractogateway.adapters._client_cache import cache_for

        return cache_for(self).sync(self._new_sync_client)

    def _async_client(self) -> Any:
        """Cached async SDK client, one per event loop."""
        from ractogateway.adapters._client_cache import cache_for

        return cache_for(self).async_(self._new_async_client)

    def _new_sync_client(self) -> Any:
        ollama = _require_ollama()
        return ollama.Client(host=self._base_url)

    def _new_async_client(self) -> Any:
        ollama = _require_ollama()
        return ollama.AsyncClient(host=self._base_url)

    # ------------------------------------------------------------------
    # Prompt resolution
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Middleware helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Chat  (sync / async)
    # ------------------------------------------------------------------

    def _chat_run_kwargs(self, config: ChatConfig) -> dict[str, Any]:
        """Ollama has no reasoning-effort / thinking-budget controls."""
        return {
            "tools": config.tools,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "attachments": config.attachments,
            **config.extra,
        }

    # ------------------------------------------------------------------
    # Stream  (sync / async)
    # ------------------------------------------------------------------

    def _stream_events(self, request: Any, model: str) -> Iterator[StreamChunk]:
        """Ollama ``/api/chat`` stream."""
        request = {**request, "stream": True}
        client = self._sync_client()
        accumulated = ""
        for event in client.chat(**request):
            chunk = self._process_ollama_event(event, accumulated)
            if chunk is not None:
                accumulated = chunk.accumulated_text
                yield chunk

    async def _astream_events(self, request: Any, model: str) -> AsyncIterator[StreamChunk]:
        """Async Ollama ``/api/chat`` stream."""
        request = {**request, "stream": True}
        client = self._async_client()
        accumulated = ""
        async for event in await client.chat(**request):
            chunk = self._process_ollama_event(event, accumulated)
            if chunk is not None:
                accumulated = chunk.accumulated_text
                yield chunk

    # ------------------------------------------------------------------
    # Embeddings  (sync / async)
    # ------------------------------------------------------------------

    def embed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Synchronous embedding via Ollama's embed API.

        Example::

            resp = kit.embed(EmbeddingConfig(texts=["hello", "world"]))
            print(resp.vectors[0].embedding[:5])
        """
        t0 = time.perf_counter()
        client = self._sync_client()
        try:
            result = self._do_embed(client, config)
            _lat = (time.perf_counter() - t0) * 1000
            _model = config.model or self._embedding_model
            if self._tracer is not None:
                self._tracer.record_embed_span(
                    provider=self.provider, model=_model, latency_ms=_lat
                )
            if self._metrics is not None:
                self._metrics.record_request(
                    provider=self.provider,
                    model=_model,
                    operation="embed",
                    status="ok",
                    latency_s=_lat / 1000,
                )
            return result
        except Exception as _exc:
            _lat = (time.perf_counter() - t0) * 1000
            _model = config.model or self._embedding_model
            if self._tracer is not None:
                self._tracer.record_embed_span(
                    provider=self.provider,
                    model=_model,
                    latency_ms=_lat,
                    status="error",
                    error_type=type(_exc).__name__,
                )
            if self._metrics is not None:
                self._metrics.record_request(
                    provider=self.provider,
                    model=_model,
                    operation="embed",
                    status="error",
                    latency_s=_lat / 1000,
                )
            raise

    async def aembed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Async embedding via Ollama's embed API."""
        t0 = time.perf_counter()
        client = self._async_client()
        try:
            result = await self._do_aembed(client, config)
            _lat = (time.perf_counter() - t0) * 1000
            _model = config.model or self._embedding_model
            if self._tracer is not None:
                self._tracer.record_embed_span(
                    provider=self.provider, model=_model, latency_ms=_lat
                )
            if self._metrics is not None:
                self._metrics.record_request(
                    provider=self.provider,
                    model=_model,
                    operation="embed",
                    status="ok",
                    latency_s=_lat / 1000,
                )
            return result
        except Exception as _exc:
            _lat = (time.perf_counter() - t0) * 1000
            _model = config.model or self._embedding_model
            if self._tracer is not None:
                self._tracer.record_embed_span(
                    provider=self.provider,
                    model=_model,
                    latency_ms=_lat,
                    status="error",
                    error_type=type(_exc).__name__,
                )
            if self._metrics is not None:
                self._metrics.record_request(
                    provider=self.provider,
                    model=_model,
                    operation="embed",
                    status="error",
                    latency_s=_lat / 1000,
                )
            raise

    # ------------------------------------------------------------------
    # Internal — Ollama streaming event processing
    # ------------------------------------------------------------------

    def _process_ollama_event(
        self,
        event: Any,
        accumulated: str,
    ) -> StreamChunk | None:
        """Process one Ollama streaming event into a ``StreamChunk``."""
        msg = getattr(event, "message", None)
        if msg is None:
            return None

        delta_text: str = getattr(msg, "content", "") or ""
        accumulated += delta_text
        sd = StreamDelta(text=delta_text)

        done: bool = bool(getattr(event, "done", False))
        if done:
            usage: dict[str, int] = {}
            prompt_count = getattr(event, "prompt_eval_count", None)
            eval_count = getattr(event, "eval_count", None)
            if prompt_count is not None:
                usage["prompt_tokens"] = int(prompt_count)
            if eval_count is not None:
                usage["completion_tokens"] = int(eval_count)
            if usage:
                usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get(
                    "completion_tokens", 0
                )

            # Flush any tool calls from the final message
            tool_calls: list[ToolCallResult] = []
            raw_tcs = getattr(msg, "tool_calls", None)
            if raw_tcs:
                import json as _json

                for tc in raw_tcs:
                    func = tc.function
                    raw_args = getattr(func, "arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args: dict[str, Any] = _json.loads(raw_args)
                        except _json.JSONDecodeError:
                            args = {"_raw": raw_args}
                    else:
                        args = dict(raw_args) if raw_args else {}
                    tool_calls.append(
                        ToolCallResult(
                            id=str(getattr(tc, "id", "") or ""),
                            name=str(func.name),
                            arguments=args,
                        )
                    )

            done_reason = getattr(event, "done_reason", None)
            finish = OllamaLLMKit._map_finish_reason(done_reason)
            if tool_calls:
                finish = FinishReason.TOOL_CALL

            return StreamChunk(
                delta=sd,
                accumulated_text=accumulated,
                finish_reason=finish,
                tool_calls=tool_calls,
                usage=usage,
                is_final=True,
                raw=event,
            )

        return StreamChunk(
            delta=sd,
            accumulated_text=accumulated,
            raw=event,
        )

    # ------------------------------------------------------------------
    # Internal — embeddings
    # ------------------------------------------------------------------

    def _do_embed(self, client: Any, config: EmbeddingConfig) -> EmbeddingResponse:
        """Run a synchronous embedding call via Ollama ``embed()``."""
        model = config.model or self._embedding_model
        kw: dict[str, Any] = {}
        kw.update(config.extra)
        raw = client.embed(model=model, input=config.texts, **kw)
        return _normalise_ollama_embedding(raw, config.texts, model)

    async def _do_aembed(
        self,
        client: Any,
        config: EmbeddingConfig,
    ) -> EmbeddingResponse:
        """Run an async embedding call via Ollama ``embed()``."""
        model = config.model or self._embedding_model
        kw: dict[str, Any] = {}
        kw.update(config.extra)
        raw = await client.embed(model=model, input=config.texts, **kw)
        return _normalise_ollama_embedding(raw, config.texts, model)


# ======================================================================
# Module-level helpers
# ======================================================================


def _normalise_ollama_embedding(
    raw: Any,
    texts: list[str],
    model: str,
) -> EmbeddingResponse:
    """Normalise an Ollama EmbedResponse into an EmbeddingResponse."""
    embeddings: list[list[float]] = getattr(raw, "embeddings", []) or []
    vectors = [
        EmbeddingVector(index=i, text=texts[i], embedding=emb) for i, emb in enumerate(embeddings)
    ]
    return EmbeddingResponse(vectors=vectors, model=model, usage={}, raw=raw)

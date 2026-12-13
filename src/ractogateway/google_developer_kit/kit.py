"""Google Gemini Developer Kit — production-grade Gemini interface.

Usage::

    from ractogateway import google_developer_kit as god

    kit = god.GoogleDeveloperKit(model="gemini-2.0-flash", default_prompt=my_prompt)
    response = kit.chat(god.ChatConfig(user_message="Hello"))

    for chunk in kit.stream(god.ChatConfig(user_message="Hello")):
        print(chunk.delta.text, end="", flush=True)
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
from ractogateway.adapters.google_kit import GoogleLLMKit, build_google_contents
from ractogateway.prompts.engine import RactoPrompt

if TYPE_CHECKING:
    from ractogateway.cache.exact_cache import ExactMatchCache
    from ractogateway.cache.semantic_cache import SemanticCache
    from ractogateway.resilience import RetryPolicy
    from ractogateway.routing.router import CostAwareRouter
    from ractogateway.telemetry.metrics import GatewayMetricsMiddleware
    from ractogateway.telemetry.tracer import RactoTracer
    from ractogateway.truncation.truncator import TokenTruncator


def _require_genai() -> Any:
    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "The 'google-genai' package is required for GoogleDeveloperKit. "
            "Install it with:  pip install ractogateway[google]"
        ) from exc
    return genai


class GoogleDeveloperKit(ChatPipelineMixin):
    """Complete Google Gemini developer kit — chat, stream, embeddings, and
    optional performance/cost optimisation middleware.

    Parameters
    ----------
    model:
        Gemini model (e.g. ``"gemini-2.0-flash"``, ``"gemini-2.5-pro"``).
        Use ``"auto"`` when a :class:`~ractogateway.routing.CostAwareRouter`
        is provided — the router will select the model per-request.
    api_key:
        Gemini API key.  Falls back to ``GEMINI_API_KEY`` env var.
    embedding_model:
        Default embedding model.  Defaults to ``"text-embedding-004"``.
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
        Emits OpenTelemetry spans for every chat, stream, and embed call.
        Requires ``pip install ractogateway[telemetry]``.
    retry:
        Optional :class:`~ractogateway.resilience.RetryPolicy`.  Retries rate
        limits (429), transient 5xx errors, timeouts and dropped connections
        with exponential backoff on every ``chat`` / ``achat`` call.
    metrics:
        Optional :class:`~ractogateway.telemetry.GatewayMetricsMiddleware`.
        Records Prometheus metrics (latency, tokens, cost, cache hit/miss).
        Requires ``pip install ractogateway[prometheus]``.
    """

    provider: str = "google"

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        *,
        api_key: str | None = None,
        embedding_model: str = "text-embedding-004",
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
        self._api_key = api_key
        self._embedding_model = embedding_model
        self._default_prompt = default_prompt
        self._exact_cache = exact_cache
        self._semantic_cache = semantic_cache
        self._router = router
        self._truncator = truncator
        self._tracer = tracer
        self._metrics = metrics
        self._retry = retry
        # Adapter pool for cost-aware routing
        self._adapters: dict[str, GoogleLLMKit] = {}
        self._adapter = self._get_adapter(model if model != "auto" else "gemini-2.0-flash")

    # ------------------------------------------------------------------
    # Adapter pool
    # ------------------------------------------------------------------

    def _get_adapter(self, model: str) -> GoogleLLMKit:
        """Return (or lazily create) an adapter for *model*."""
        if model not in self._adapters:
            self._adapters[model] = GoogleLLMKit(model=model, api_key=self._api_key)
        adapter = self._adapters[model]
        adapter.retry_policy = self._retry
        return adapter

    # ------------------------------------------------------------------
    # Client factory
    # ------------------------------------------------------------------

    def _client(self) -> Any:
        """Cached ``genai.Client`` (serves both sync and ``.aio`` calls)."""
        from ractogateway.adapters._client_cache import cache_for

        return cache_for(self).sync(self._adapter._make_client)

    # ------------------------------------------------------------------
    # Middleware helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Chat  (sync / async)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Stream  (sync / async)
    # ------------------------------------------------------------------

    def _stream_request(
        self, prompt: RactoPrompt, model: str, config: ChatConfig, adapter: Any
    ) -> Any:
        """Gemini takes contents + a GenerateContentConfig, not a message list."""
        from google.genai import types

        gen_config = adapter._build_config(
            tools=config.tools,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            native_thinking=config.native_thinking,
            thinking_budget=config.thinking_budget,
            reasoning_effort=config.reasoning_effort,
            **config.extra,
        )
        return {
            "model": model,
            "contents": build_google_contents(
                self._pl_history(config), config.user_message, attachments=config.attachments
            ),
            "config": types.GenerateContentConfig(
                system_instruction=prompt.compile(), **gen_config
            ),
        }

    def _stream_events(self, request: Any, model: str) -> Iterator[StreamChunk]:
        """Gemini ``generate_content_stream``."""
        client = self._client()
        accumulated = ""
        accumulated_thinking = ""
        tool_calls: list[ToolCallResult] = []
        for event in client.models.generate_content_stream(**request):
            chunk = self._process_gemini_event(
                event, accumulated, accumulated_thinking, tool_calls
            )
            accumulated = chunk.accumulated_text
            accumulated_thinking = chunk.accumulated_thinking
            yield chunk

    async def _astream_events(self, request: Any, model: str) -> AsyncIterator[StreamChunk]:
        """Async Gemini ``aio.models.generate_content_stream``."""
        client = self._client()
        accumulated = ""
        accumulated_thinking = ""
        tool_calls: list[ToolCallResult] = []
        async for event in await client.aio.models.generate_content_stream(**request):
            chunk = self._process_gemini_event(
                event, accumulated, accumulated_thinking, tool_calls
            )
            accumulated = chunk.accumulated_text
            accumulated_thinking = chunk.accumulated_thinking
            yield chunk

    # ------------------------------------------------------------------
    # Embeddings  (sync / async)
    # ------------------------------------------------------------------

    def embed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Synchronous embedding via ``embed_content``."""
        t0 = time.perf_counter()
        client = self._client()
        model = config.model or self._embedding_model
        try:
            vectors: list[EmbeddingVector] = []
            for i, text in enumerate(config.texts):
                raw = client.models.embed_content(model=model, contents=text)
                vectors.append(
                    EmbeddingVector(
                        index=i,
                        text=text,
                        embedding=raw.embeddings[0].values,
                    ),
                )
            result = EmbeddingResponse(vectors=vectors, model=model)
            _lat = (time.perf_counter() - t0) * 1000
            _in = result.usage.get("prompt_tokens", 0) if result.usage else 0
            if self._tracer is not None:
                self._tracer.record_embed_span(
                    provider=self.provider, model=model, latency_ms=_lat, input_tokens=_in
                )
            if self._metrics is not None:
                self._metrics.record_request(
                    provider=self.provider,
                    model=model,
                    operation="embed",
                    status="ok",
                    latency_s=_lat / 1000,
                    input_tokens=_in,
                )
            return result
        except Exception as _exc:
            _lat = (time.perf_counter() - t0) * 1000
            if self._tracer is not None:
                self._tracer.record_embed_span(
                    provider=self.provider,
                    model=model,
                    latency_ms=_lat,
                    status="error",
                    error_type=type(_exc).__name__,
                )
            if self._metrics is not None:
                self._metrics.record_request(
                    provider=self.provider,
                    model=model,
                    operation="embed",
                    status="error",
                    latency_s=_lat / 1000,
                )
            raise

    async def aembed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Async embedding via ``aio.models.embed_content``."""
        t0 = time.perf_counter()
        client = self._client()
        model = config.model or self._embedding_model
        try:
            vectors: list[EmbeddingVector] = []
            for i, text in enumerate(config.texts):
                raw = await client.aio.models.embed_content(
                    model=model,
                    contents=text,
                )
                vectors.append(
                    EmbeddingVector(
                        index=i,
                        text=text,
                        embedding=raw.embeddings[0].values,
                    ),
                )
            result = EmbeddingResponse(vectors=vectors, model=model)
            _lat = (time.perf_counter() - t0) * 1000
            _in = result.usage.get("prompt_tokens", 0) if result.usage else 0
            if self._tracer is not None:
                self._tracer.record_embed_span(
                    provider=self.provider, model=model, latency_ms=_lat, input_tokens=_in
                )
            if self._metrics is not None:
                self._metrics.record_request(
                    provider=self.provider,
                    model=model,
                    operation="embed",
                    status="ok",
                    latency_s=_lat / 1000,
                    input_tokens=_in,
                )
            return result
        except Exception as _exc:
            _lat = (time.perf_counter() - t0) * 1000
            if self._tracer is not None:
                self._tracer.record_embed_span(
                    provider=self.provider,
                    model=model,
                    latency_ms=_lat,
                    status="error",
                    error_type=type(_exc).__name__,
                )
            if self._metrics is not None:
                self._metrics.record_request(
                    provider=self.provider,
                    model=model,
                    operation="embed",
                    status="error",
                    latency_s=_lat / 1000,
                )
            raise

    # ------------------------------------------------------------------
    # Internal — Gemini stream event processing
    # ------------------------------------------------------------------

    @staticmethod
    def _process_gemini_event(
        event: Any,
        accumulated: str,
        accumulated_thinking: str,
        tool_calls: list[ToolCallResult],
    ) -> StreamChunk:
        text_delta = ""
        thinking_delta = ""

        if event.candidates:
            candidate = event.candidates[0]
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if getattr(part, "thought", False):
                        if part.text:
                            thinking_delta += part.text
                    elif part.text:
                        text_delta += part.text
                    if part.function_call:
                        fc = part.function_call
                        tool_calls.append(
                            ToolCallResult(
                                id=getattr(fc, "id", "") or "",
                                name=fc.name,
                                arguments=dict(fc.args) if fc.args else {},
                            ),
                        )

        accumulated += text_delta
        accumulated_thinking += thinking_delta
        is_last = bool(event.candidates and event.candidates[0].finish_reason is not None)

        usage: dict[str, int] = {}
        if is_last and hasattr(event, "usage_metadata") and event.usage_metadata:
            um = event.usage_metadata
            usage = {
                "prompt_tokens": getattr(um, "prompt_token_count", 0) or 0,
                "completion_tokens": getattr(um, "candidates_token_count", 0) or 0,
                "total_tokens": getattr(um, "total_token_count", 0) or 0,
            }

        finish = (FinishReason.TOOL_CALL if tool_calls else FinishReason.STOP) if is_last else None
        is_thinking_chunk = bool(thinking_delta) and not text_delta

        return StreamChunk(
            delta=StreamDelta(text=text_delta, thinking=thinking_delta),
            accumulated_text=accumulated,
            accumulated_thinking=accumulated_thinking,
            is_thinking=is_thinking_chunk,
            finish_reason=finish,
            tool_calls=tool_calls if is_last else [],
            usage=usage,
            is_final=is_last,
            raw=event,
        )

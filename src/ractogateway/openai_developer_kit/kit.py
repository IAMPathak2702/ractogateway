"""OpenAI Developer Kit — production-grade OpenAI interface.

Usage::

    from ractogateway import openai_developer_kit as opd

    kit = opd.OpenAIDeveloperKit(model="gpt-4o", default_prompt=my_prompt)
    response = kit.chat(opd.ChatConfig(user_message="Hello"))

    for chunk in kit.stream(opd.ChatConfig(user_message="Hello")):
        print(chunk.delta.text, end="", flush=True)
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from ractogateway._chat_pipeline import (
    ChatPipelineMixin,
    EmbeddingPipelineMixin,
    flush_tool_calls,
    openai_style_chunk,
)
from ractogateway._models.embedding import EmbeddingConfig, EmbeddingResponse, EmbeddingVector
from ractogateway._models.stream import StreamChunk
from ractogateway.adapters.base import FinishReason
from ractogateway.adapters.openai_kit import OpenAILLMKit, openai_usage
from ractogateway.prompts.engine import RactoPrompt

if TYPE_CHECKING:
    from ractogateway.cache.exact_cache import ExactMatchCache
    from ractogateway.cache.semantic_cache import SemanticCache
    from ractogateway.resilience import RetryPolicy
    from ractogateway.routing.router import CostAwareRouter
    from ractogateway.telemetry.metrics import GatewayMetricsMiddleware
    from ractogateway.telemetry.tracer import RactoTracer
    from ractogateway.truncation.truncator import TokenTruncator


class OpenAIDeveloperKit(EmbeddingPipelineMixin, ChatPipelineMixin):
    """Complete OpenAI developer kit — chat, stream, embeddings, and
    optional performance/cost optimisation middleware.

    Parameters
    ----------
    model:
        Chat model (e.g. ``"gpt-4o"``, ``"gpt-4o-mini"``).
        Use ``"auto"`` when a :class:`~ractogateway.routing.CostAwareRouter`
        is provided — the router will select the model per-request.
    api_key:
        OpenAI API key.  Falls back to ``OPENAI_API_KEY`` env var.
    base_url:
        Custom base URL (Azure OpenAI or proxy).
    embedding_model:
        Default embedding model.  Defaults to ``"text-embedding-3-small"``.
    default_prompt:
        RACTO prompt used when ``ChatConfig.prompt`` is ``None``.
    exact_cache:
        Optional :class:`~ractogateway.cache.ExactMatchCache`.  Serves
        byte-identical requests from memory at zero cost.
    semantic_cache:
        Optional :class:`~ractogateway.cache.SemanticCache`.  Returns cached
        answers for semantically similar queries (similarity ≥ threshold).
    router:
        Optional :class:`~ractogateway.routing.CostAwareRouter`.  Selects
        the cheapest model that can handle each request's complexity.
        **Required** when ``model="auto"``.
    truncator:
        Optional :class:`~ractogateway.truncation.TokenTruncator`.
        Automatically trims conversation history to fit the model's context
        window before each API call.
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

    provider: str = "openai"

    def __init__(
        self,
        model: str = "gpt-4o",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        embedding_model: str = "text-embedding-3-small",
        default_prompt: RactoPrompt | None = None,
        exact_cache: ExactMatchCache | None = None,
        semantic_cache: SemanticCache | None = None,
        router: CostAwareRouter | None = None,
        truncator: TokenTruncator | None = None,
        tracer: RactoTracer | None = None,
        metrics: GatewayMetricsMiddleware | None = None,
        retry: RetryPolicy | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._embedding_model = embedding_model
        self._init_pipeline(
            model=model,
            placeholder_model="gpt-4o",
            default_prompt=default_prompt,
            exact_cache=exact_cache,
            semantic_cache=semantic_cache,
            router=router,
            truncator=truncator,
            tracer=tracer,
            metrics=metrics,
            retry=retry,
        )

    def _new_adapter(self, model: str) -> OpenAILLMKit:
        return OpenAILLMKit(model=model, api_key=self._api_key, base_url=self._base_url)

    # ------------------------------------------------------------------
    # Stream  (sync / async)
    # ------------------------------------------------------------------

    def _stream_events(self, request: Any, model: str) -> Iterator[StreamChunk]:
        """OpenAI Chat Completions stream (usage arrives in a final usage-only event)."""
        request = {**request, "stream": True, "stream_options": {"include_usage": True}}
        client = self._sync_client()
        accumulated = ""
        tc_acc: dict[int, dict[str, Any]] = {}
        with client.chat.completions.create(**request) as stream_resp:
            for event in stream_resp:
                chunk = self._process_openai_event(event, accumulated, tc_acc)
                accumulated = chunk.accumulated_text
                yield chunk

    async def _astream_events(self, request: Any, model: str) -> AsyncIterator[StreamChunk]:
        """Async OpenAI Chat Completions stream."""
        request = {**request, "stream": True, "stream_options": {"include_usage": True}}
        client = self._async_client()
        accumulated = ""
        tc_acc: dict[int, dict[str, Any]] = {}
        async with await client.chat.completions.create(**request) as stream_resp:
            async for event in stream_resp:
                chunk = self._process_openai_event(event, accumulated, tc_acc)
                accumulated = chunk.accumulated_text
                yield chunk

    # ------------------------------------------------------------------
    # Internal — OpenAI stream event processing
    # ------------------------------------------------------------------

    @staticmethod
    def _process_openai_event(
        event: Any, accumulated: str, tc_acc: dict[int, dict[str, Any]]
    ) -> StreamChunk:
        """Process one OpenAI streaming event into a ``StreamChunk``."""
        if event.choices:
            return openai_style_chunk(event, accumulated, tc_acc, OpenAILLMKit._map_finish_reason)
        # Usage-only final event
        return StreamChunk(
            accumulated_text=accumulated,
            finish_reason=FinishReason.STOP,
            tool_calls=flush_tool_calls(tc_acc),
            usage=openai_usage(event.usage),
            is_final=True,
            raw=event,
        )

    # ------------------------------------------------------------------
    # Internal — embeddings
    # ------------------------------------------------------------------

    def _embed_call(self, client: Any, config: EmbeddingConfig, model: str) -> Any:
        kw: dict[str, Any] = {}
        if config.dimensions is not None:
            kw["dimensions"] = config.dimensions
        kw.update(config.extra)
        return client.embeddings.create(input=config.texts, model=model, **kw)

    def _embed_response(
        self,
        raw: Any,
        texts: list[str],
        model: str,
    ) -> EmbeddingResponse:
        vectors = [
            EmbeddingVector(
                index=item.index,
                text=texts[item.index],
                embedding=item.embedding,
            )
            for item in raw.data
        ]
        usage: dict[str, int] = {}
        if raw.usage:
            usage = {
                "prompt_tokens": raw.usage.prompt_tokens,
                "total_tokens": raw.usage.total_tokens,
            }
        return EmbeddingResponse(vectors=vectors, model=model, usage=usage, raw=raw)

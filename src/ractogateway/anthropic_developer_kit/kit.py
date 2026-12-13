"""Anthropic Claude Developer Kit — production-grade Claude interface.

Usage::

    from ractogateway import anthropic_developer_kit as anth

    kit = anth.AnthropicDeveloperKit(model="claude-opus-5-5", default_prompt=my_prompt)

    # Claude on Amazon Bedrock / Vertex AI / Microsoft Foundry:
    kit = anth.AnthropicDeveloperKit(
        model="anthropic.claude-opus-5-5",
        platform="bedrock",
        client_kwargs={"aws_region": "us-east-1"},
    )
    response = kit.chat(anth.ChatConfig(user_message="Hello"))

    for chunk in kit.stream(anth.ChatConfig(user_message="Hello")):
        print(chunk.delta.text, end="", flush=True)

Note: Anthropic does NOT have a native embedding API.  Use OpenAI or
Google kits for embeddings.
"""

from __future__ import annotations

import json as _json
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from ractogateway._chat_pipeline import ChatPipelineMixin
from ractogateway._models.chat import ChatConfig
from ractogateway._models.stream import StreamChunk, StreamDelta
from ractogateway.adapters.anthropic_kit import AnthropicLLMKit, make_anthropic_client
from ractogateway.adapters.base import FinishReason, ToolCallResult
from ractogateway.prompts.engine import RactoPrompt

if TYPE_CHECKING:
    from ractogateway.cache.exact_cache import ExactMatchCache
    from ractogateway.cache.semantic_cache import SemanticCache
    from ractogateway.resilience import RetryPolicy
    from ractogateway.routing.router import CostAwareRouter
    from ractogateway.telemetry.metrics import GatewayMetricsMiddleware
    from ractogateway.telemetry.tracer import RactoTracer
    from ractogateway.truncation.truncator import TokenTruncator


class AnthropicDeveloperKit(ChatPipelineMixin):
    """Complete Anthropic Claude developer kit — chat, streaming, and
    optional performance/cost optimisation middleware.

    Parameters
    ----------
    model:
        Claude model (e.g. ``"claude-opus-5-5"``, ``"claude-sonnet-5-5"``, ``"claude-haiku-5-5"``).
        Use ``"auto"`` when a :class:`~ractogateway.routing.CostAwareRouter`
        is provided — the router will select the model per-request.
    api_key:
        Anthropic API key.  Falls back to ``ANTHROPIC_API_KEY`` env var.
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
        Emits OpenTelemetry spans for every chat and stream call.
        Requires ``pip install ractogateway[telemetry]``.
    retry:
        Optional :class:`~ractogateway.resilience.RetryPolicy`.  Retries rate
        limits (429), transient 5xx errors, timeouts and dropped connections
        with exponential backoff on every ``chat`` / ``achat`` call.
    metrics:
        Optional :class:`~ractogateway.telemetry.GatewayMetricsMiddleware`.
        Records Prometheus metrics (latency, tokens, cost, cache hit/miss).
        Requires ``pip install ractogateway[prometheus]``.
    platform:
        Where Claude is served: ``"anthropic"`` (default, first-party API),
        ``"bedrock"`` (Amazon Bedrock), ``"vertex"`` (Google Cloud Vertex AI)
        or ``"foundry"`` (Microsoft Foundry).
    client_kwargs:
        Extra SDK client constructor arguments, e.g.
        ``{"aws_region": "us-east-1"}`` for Bedrock or
        ``{"project_id": "...", "region": "global"}`` for Vertex.
    """

    provider: str = "anthropic"

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        api_key: str | None = None,
        default_prompt: RactoPrompt | None = None,
        exact_cache: ExactMatchCache | None = None,
        semantic_cache: SemanticCache | None = None,
        router: CostAwareRouter | None = None,
        truncator: TokenTruncator | None = None,
        tracer: RactoTracer | None = None,
        metrics: GatewayMetricsMiddleware | None = None,
        retry: RetryPolicy | None = None,
        platform: str = "anthropic",
        client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if model == "auto" and router is None:
            raise ValueError(
                "model='auto' requires a CostAwareRouter.  "
                "Pass router=CostAwareRouter([...]) to the kit."
            )
        self._model = model
        self._api_key = api_key
        self._default_prompt = default_prompt
        self._exact_cache = exact_cache
        self._semantic_cache = semantic_cache
        self._router = router
        self._truncator = truncator
        self._tracer = tracer
        self._metrics = metrics
        self._retry = retry
        self._platform = platform
        self._client_kwargs = dict(client_kwargs or {})
        # Adapter pool for cost-aware routing
        self._adapters: dict[str, AnthropicLLMKit] = {}
        fallback = "claude-haiku-5-5"
        self._adapter = self._get_adapter(model if model != "auto" else fallback)

    # ------------------------------------------------------------------
    # Adapter pool
    # ------------------------------------------------------------------

    def _get_adapter(self, model: str) -> AnthropicLLMKit:
        """Return (or lazily create) an adapter for *model*."""
        if model not in self._adapters:
            self._adapters[model] = AnthropicLLMKit(
                model=model,
                api_key=self._api_key,
                platform=self._platform,
                client_kwargs=self._client_kwargs,
            )
        adapter = self._adapters[model]
        adapter.retry_policy = self._retry
        return adapter

    # ------------------------------------------------------------------
    # Client factories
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
        return make_anthropic_client(
            platform=self._platform,
            api_key=self._api_key,
            client_kwargs={**self._adapter._sdk_retry_kwargs(), **(self._client_kwargs or {})},
        )

    def _new_async_client(self) -> Any:
        return make_anthropic_client(
            platform=self._platform,
            api_key=self._api_key,
            async_=True,
            client_kwargs={**self._adapter._sdk_retry_kwargs(), **(self._client_kwargs or {})},
        )

    # ------------------------------------------------------------------
    # Middleware helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Chat  (sync / async)
    # ------------------------------------------------------------------

    def _chat_run_kwargs(self, config: ChatConfig) -> dict[str, Any]:
        """Anthropic also forwards ``prompt_caching``."""
        kw = super()._chat_run_kwargs(config)
        kw["prompt_caching"] = config.prompt_caching
        return kw

    # ------------------------------------------------------------------
    # Stream  (sync / async)
    # ------------------------------------------------------------------

    def _anthropic_chunks(self) -> Any:
        """Stateful event -> StreamChunk converter shared by sync and async streams."""
        state: dict[str, Any] = {
            "text": "",
            "thinking": "",
            "tc": {},
            "thinking_indices": set(),
            "finish": FinishReason.STOP,
            "usage": {},
        }

        def convert(event: Any) -> StreamChunk | None:
            chunk = self._process_anthropic_event(
                event,
                state["text"],
                state["thinking"],
                state["tc"],
                state["thinking_indices"],
                state["finish"],
                state["usage"],
            )
            if chunk is not None:
                state["text"] = chunk.accumulated_text
                state["thinking"] = chunk.accumulated_thinking
                if chunk.finish_reason is not None:
                    state["finish"] = chunk.finish_reason
                if chunk.usage:
                    state["usage"] = chunk.usage
            return chunk

        return convert

    def _stream_events(self, request: Any, model: str) -> Iterator[StreamChunk]:
        """Anthropic Messages stream (text, thinking and tool-use deltas)."""
        client = self._sync_client()
        convert = self._anthropic_chunks()
        with client.messages.stream(**request) as stream_resp:
            for event in stream_resp:
                chunk = convert(event)
                if chunk is not None:
                    yield chunk

    async def _astream_events(self, request: Any, model: str) -> AsyncIterator[StreamChunk]:
        """Async Anthropic Messages stream."""
        client = self._async_client()
        convert = self._anthropic_chunks()
        async with client.messages.stream(**request) as stream_resp:
            async for event in stream_resp:
                chunk = convert(event)
                if chunk is not None:
                    yield chunk

    # ------------------------------------------------------------------
    # Internal — Anthropic stream event processing
    # ------------------------------------------------------------------

    @staticmethod
    def _process_anthropic_event(
        event: Any,
        accumulated: str,
        accumulated_thinking: str,
        tc_acc: dict[int, dict[str, Any]],
        thinking_indices: set[int],
        finish_reason: FinishReason,
        usage: dict[str, int],
    ) -> StreamChunk | None:
        etype = event.type

        if etype == "message_start":
            # Input tokens are reported here; message_delta only carries output.
            msg_usage = getattr(getattr(event, "message", None), "usage", None)
            inp = int(getattr(msg_usage, "input_tokens", 0) or 0)
            if not inp:
                return None
            return StreamChunk(
                accumulated_text=accumulated,
                accumulated_thinking=accumulated_thinking,
                usage={"prompt_tokens": inp, "completion_tokens": 0, "total_tokens": inp},
                raw=event,
            )

        if etype == "content_block_start":
            block = event.content_block
            if block.type == "thinking":
                thinking_indices.add(event.index)
            elif block.type == "tool_use":
                tc_acc[event.index] = {
                    "id": block.id,
                    "name": block.name,
                    "args": "",
                }
            return StreamChunk(
                accumulated_text=accumulated,
                accumulated_thinking=accumulated_thinking,
                raw=event,
            )

        if etype == "content_block_delta":
            delta = event.delta
            if delta.type == "thinking_delta":
                thinking_text = delta.thinking
                accumulated_thinking += thinking_text
                return StreamChunk(
                    delta=StreamDelta(thinking=thinking_text),
                    accumulated_text=accumulated,
                    accumulated_thinking=accumulated_thinking,
                    is_thinking=True,
                    raw=event,
                )
            if delta.type == "text_delta":
                text = delta.text
                accumulated += text
                return StreamChunk(
                    delta=StreamDelta(text=text),
                    accumulated_text=accumulated,
                    accumulated_thinking=accumulated_thinking,
                    raw=event,
                )
            if delta.type == "input_json_delta":
                idx = event.index
                if idx in tc_acc:
                    tc_acc[idx]["args"] += delta.partial_json
                return StreamChunk(
                    delta=StreamDelta(
                        tool_call_args_fragment=delta.partial_json,
                    ),
                    accumulated_text=accumulated,
                    accumulated_thinking=accumulated_thinking,
                    raw=event,
                )
            return None

        if etype == "message_delta":
            stop_reason = getattr(event.delta, "stop_reason", None)
            fr = AnthropicLLMKit._map_finish_reason(stop_reason)
            u: dict[str, int] = {}
            if hasattr(event, "usage") and event.usage:
                inp = getattr(event.usage, "input_tokens", 0) or usage.get("prompt_tokens", 0)
                out = getattr(event.usage, "output_tokens", 0) or 0
                u = {
                    "prompt_tokens": inp,
                    "completion_tokens": out,
                    "total_tokens": inp + out,
                }
            return StreamChunk(
                accumulated_text=accumulated,
                accumulated_thinking=accumulated_thinking,
                finish_reason=fr,
                usage=u,
                raw=event,
            )

        if etype == "message_stop":
            return StreamChunk(
                accumulated_text=accumulated,
                accumulated_thinking=accumulated_thinking,
                finish_reason=finish_reason,
                tool_calls=_flush_tool_calls(tc_acc),
                usage=usage,
                is_final=True,
                raw=event,
            )

        return None


# ======================================================================
# Module-level helpers
# ======================================================================


def _flush_tool_calls(acc: dict[int, dict[str, Any]]) -> list[ToolCallResult]:
    results: list[ToolCallResult] = []
    for entry in acc.values():
        try:
            args = _json.loads(entry["args"]) if entry["args"] else {}
        except _json.JSONDecodeError:
            args = {"_raw": entry["args"]}
        results.append(
            ToolCallResult(id=entry["id"], name=entry["name"], arguments=args),
        )
    return results

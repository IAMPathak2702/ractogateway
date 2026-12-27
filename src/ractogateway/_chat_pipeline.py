"""One ``chat()`` / ``achat()`` implementation shared by every developer kit.

Before this module each kit carried its own copy of the middleware pipeline,
so a fix had to be applied up to twelve times and the copies drifted.  A kit
now mixes in :class:`ChatPipelineMixin` and supplies only provider specifics:

* ``_resolve_prompt(config)``, ``_resolve_model(user_message)``,
  ``_get_adapter(model)`` (already present on every kit), and
* optionally ``_chat_run_kwargs(config)`` — the keyword arguments forwarded to
  ``adapter.run`` / ``adapter.arun``.

``stream()`` / ``astream()`` are shared the same way: a kit implements only
``_stream_events(request)`` / ``_astream_events(request)`` (open the SDK stream
and turn provider events into :class:`StreamChunk` objects) and, if its request
is not ``adapter._build_request(...)``, ``_stream_request(...)``.

The rest of a kit's plumbing lives here too (0.4.3):

* ``_init_pipeline(...)`` stores the middleware arguments every kit takes and
  warms the adapter pool; ``_get_adapter(model)`` pools adapters built by the
  kit's ``_new_adapter(model)``;
* ``_sync_client()`` / ``_async_client()`` cache the SDK clients built by
  ``_new_sync_client()`` / ``_new_async_client()``;
* :class:`EmbeddingPipelineMixin` gives ``embed`` / ``aembed`` with tracing
  and metrics around the kit's ``_do_embed`` / ``_do_aembed``;
* :func:`flush_tool_calls` turns streamed tool-call fragments into results.

Pipeline (sync and async are the same steps)::

    prepare (prompt, CoT, route, truncate) -> cache read -> provider call
      -> validate (+ retries) -> tool turns -> cache write -> telemetry

Guarantees
----------
* Cache keys cover the whole request plus ``ChatConfig.cache_namespace``;
  requests with history, tools or attachments are only cached when a
  namespace is set.
* Cache failures (e.g. Redis down) are logged and treated as misses.
* ``usage`` / ``cost_usd`` / ``provider_calls`` on the returned response are
  summed over every validation retry and tool turn.
* Validation retries reuse the full request context (attachments, reasoning
  settings, extra kwargs).
* In ``achat()`` the semantic cache and sync tools run off the event loop.
* Tool results go back as the provider's native tool messages when the adapter
  supports it (``supports_native_tool_messages``), labelled as untrusted data;
  other adapters get a delimited synthetic user message.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any, cast

from ractogateway._tool_runtime import (
    build_tool_followup_user_message,
    execute_tool_calls_async,
    execute_tool_calls_sync,
)
from ractogateway._validation import (
    async_validate_and_retry,
    validate_and_retry,
    validate_stream_final,
    with_inferred_response_model,
)
from ractogateway.adapters._tool_messages import ToolExchange
from ractogateway.adapters.base import (
    ChatTurn,
    FinishReason,
    LLMResponse,
    ToolCallResult,
    accumulate_response,
)
from ractogateway.cache._keys import request_fingerprint, request_scope
from ractogateway.exceptions import RactoGatewayError, _wrap_provider_error

if TYPE_CHECKING:
    from ractogateway._models.chat import ChatConfig
    from ractogateway._models.embedding import EmbeddingConfig, EmbeddingResponse
    from ractogateway._models.stream import StreamChunk
    from ractogateway.prompts.engine import RactoPrompt
    from ractogateway.resilience import RetryPolicy
    from ractogateway.truncation import TokenTruncator

logger = logging.getLogger(__name__)


def flush_tool_calls(acc: dict[int, dict[str, Any]]) -> list[ToolCallResult]:
    """Materialise streamed tool-call fragments ``{index: {id, name, args}}``.

    Arguments that are not valid JSON are kept as ``{"_raw": "<text>"}``.
    """
    results: list[ToolCallResult] = []
    for index in sorted(acc):  # provider order, even if fragments arrived interleaved
        entry = acc[index]
        try:
            args: dict[str, Any] = json.loads(entry["args"]) if entry["args"] else {}
        except json.JSONDecodeError:
            args = {"_raw": entry["args"]}
        if not isinstance(args, dict):
            args = {"_raw": entry["args"]}
        results.append(ToolCallResult(id=entry["id"], name=entry["name"], arguments=args))
    return results


class KitPlumbingMixin:
    """Constructor state, adapter pool and SDK-client cache shared by kits."""

    provider: str
    _model: str
    _retry: RetryPolicy | None
    _adapters: dict[str, Any]
    _adapter: Any

    def _init_pipeline(
        self,
        *,
        model: str,
        placeholder_model: str,
        default_prompt: RactoPrompt | None,
        exact_cache: Any,
        semantic_cache: Any,
        router: Any,
        truncator: TokenTruncator | None,
        tracer: Any,
        metrics: Any,
        retry: RetryPolicy | None,
    ) -> None:
        """Store the middleware arguments every kit accepts and warm the adapter pool."""
        if model == "auto" and router is None:
            raise ValueError(
                "model='auto' requires a CostAwareRouter.  "
                "Pass router=CostAwareRouter([...]) to the kit."
            )
        self._model = model
        self._default_prompt = default_prompt
        self._exact_cache = exact_cache
        self._semantic_cache = semantic_cache
        self._router = router
        self._truncator = truncator
        self._tracer = tracer
        self._metrics = metrics
        self._retry = retry
        self._adapters = {}
        # "auto": the router picks per request; the placeholder only serves
        # client construction and is never called directly.
        self._adapter = self._get_adapter(model if model != "auto" else placeholder_model)

    def _new_adapter(self, model: str) -> Any:  # pragma: no cover - kits override
        raise NotImplementedError

    def _get_adapter(self, model: str) -> Any:
        """Return (or lazily create) the pooled adapter for *model*."""
        adapter = self._adapters.get(model)
        if adapter is None:
            adapter = self._new_adapter(model)
            self._adapters[model] = adapter
        adapter.retry_policy = self._retry
        return adapter

    def _new_sync_client(self) -> Any:  # pragma: no cover - kits override
        raise NotImplementedError

    def _new_async_client(self) -> Any:  # pragma: no cover - kits override
        raise NotImplementedError

    def _sync_client(self) -> Any:
        """Cached sync SDK client (one connection pool reused across calls)."""
        from ractogateway.adapters._client_cache import cache_for

        return cache_for(self).sync(self._new_sync_client)

    def _async_client(self) -> Any:
        """Cached async SDK client, one per event loop."""
        from ractogateway.adapters._client_cache import cache_for

        return cache_for(self).async_(self._new_async_client)


class EmbeddingPipelineMixin:
    """``embed`` / ``aembed`` with tracing and metrics, for kits that embed.

    A kit implements ``_do_embed(client, config)`` / ``_do_aembed(client,
    config)`` (and the client factories); this mixin times the call and
    records one span / metric on success or failure.
    """

    provider: str
    _embedding_model: str
    _tracer: Any
    _metrics: Any

    def _sync_client(self) -> Any:  # pragma: no cover - provided by KitPlumbingMixin
        raise NotImplementedError

    def _async_client(self) -> Any:  # pragma: no cover - provided by KitPlumbingMixin
        raise NotImplementedError

    def _do_embed(self, client: Any, config: EmbeddingConfig) -> EmbeddingResponse:
        raise NotImplementedError  # pragma: no cover - kits override

    async def _do_aembed(self, client: Any, config: EmbeddingConfig) -> EmbeddingResponse:
        raise NotImplementedError  # pragma: no cover - kits override

    def _record_embed(
        self,
        model: str,
        started: float,
        result: EmbeddingResponse | None,
        error: BaseException | None,
    ) -> None:
        latency_ms = (time.perf_counter() - started) * 1000
        status = "ok" if error is None else "error"
        tokens = int(result.usage.get("prompt_tokens", 0) or 0) if result and result.usage else 0
        if self._tracer is not None:
            span: dict[str, Any] = (
                {"input_tokens": tokens}
                if error is None
                else {
                    "status": "error",
                    "error_type": type(error).__name__,
                }
            )
            self._tracer.record_embed_span(
                provider=self.provider, model=model, latency_ms=latency_ms, **span
            )
        if self._metrics is not None:
            extra: dict[str, Any] = {"input_tokens": tokens} if error is None else {}
            self._metrics.record_request(
                provider=self.provider,
                model=model,
                operation="embed",
                status=status,
                latency_s=latency_ms / 1000,
                **extra,
            )

    def embed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Embed ``config.texts`` (synchronous)."""
        model = config.model or self._embedding_model
        started = time.perf_counter()
        try:
            result = self._do_embed(self._sync_client(), config)
        except BaseException as exc:  # boundary: cleaned up / converted, then re-raised
            self._record_embed(model, started, None, exc)
            raise
        self._record_embed(model, started, result, None)
        return result

    async def aembed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Embed ``config.texts`` (async)."""
        model = config.model or self._embedding_model
        started = time.perf_counter()
        try:
            result = await self._do_aembed(self._async_client(), config)
        except BaseException as exc:  # boundary: cleaned up / converted, then re-raised
            self._record_embed(model, started, None, exc)
            raise
        self._record_embed(model, started, result, None)
        return result


@contextlib.contextmanager
def _cache_guard(operation: str) -> Iterator[None]:
    """Fail open around a cache backend: log the failure, never fail the chat.

    Cache backends are pluggable (in-memory, Redis, a user embedding function
    for the semantic cache ...), so their failures have no common type.  A
    broken cache must degrade to a miss, not take the request down.
    """
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - pluggable cache backends: fail open by design
        logger.warning(
            "%s failed (%s: %s); continuing without cache.", operation, type(exc).__name__, exc
        )


class _CacheCtx:
    """What a cache lookup learned, reused by the cache write after the call."""

    __slots__ = ("exact_key", "scope", "vector")

    def __init__(self, exact_key: str | None, scope: str | None) -> None:
        self.exact_key = exact_key
        self.scope = scope
        self.vector: list[float] | None = None


class ChatPipelineMixin(KitPlumbingMixin):
    """Shared ``chat`` / ``achat`` for developer kits.  See module docstring."""

    provider: str
    _exact_cache: Any
    _semantic_cache: Any
    _tracer: Any
    _metrics: Any
    _truncator: TokenTruncator | None

    # -- provider hooks (kits override) ----------------------------------

    def _resolve_prompt(self, config: ChatConfig) -> RactoPrompt:
        """``config.prompt``, else ``default_prompt``, else a neutral assistant prompt."""
        from ractogateway._models.chat import ChatConfig as _ChatConfig
        from ractogateway.prompts.engine import RactoPrompt as _RactoPrompt

        if not isinstance(config, _ChatConfig):
            raise TypeError(
                f"chat() expects a ChatConfig object, got {type(config).__name__!r}. "
                "Example: kit.chat(ChatConfig(user_message='Hello'))"
            )
        prompt = config.prompt or getattr(self, "_default_prompt", None)
        if prompt is None:
            return _RactoPrompt(
                role="You are a helpful AI assistant.",
                aim="Answer the user's question accurately and helpfully.",
                constraints=["Be accurate, clear, and concise."],
                tone="Helpful and professional.",
                output_format="text",
            )
        result: RactoPrompt = prompt
        return result

    def _resolve_model(self, user_message: str) -> str:
        """The routed model for *user_message* (``router=``) or the kit's model."""
        router = getattr(self, "_router", None)
        if router is not None:
            routed: str = router.route(user_message)
            return routed
        model: str = getattr(self, "_model")  # noqa: B009 - set by every kit
        return model

    def _chat_run_kwargs(self, config: ChatConfig) -> dict[str, Any]:
        """Keyword arguments for ``adapter.run`` (same for first call and retries)."""
        return {
            "tools": config.tools,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "attachments": config.attachments,
            "native_thinking": config.native_thinking,
            "thinking_budget": config.thinking_budget,
            "reasoning_effort": config.reasoning_effort,
            **config.extra,
        }

    # -- preparation -----------------------------------------------------

    def _pl_prepare(self, config: ChatConfig) -> tuple[RactoPrompt, str, ChatConfig, Any, str]:
        prompt = self._resolve_prompt(config)
        if config.chain_of_thought:
            from ractogateway._cot import apply_chain_of_thought

            prompt = apply_chain_of_thought(prompt)
        model = self._resolve_model(config.user_message)
        if self._truncator is not None:
            config = self._truncator.truncate(config, model)
        validation_config = with_inferred_response_model(config, prompt)
        return prompt, model, config, validation_config, prompt.compile()

    @staticmethod
    def _pl_history(config: ChatConfig) -> list[ChatTurn] | None:
        if not config.history:
            return None
        return [ChatTurn(role=m.role.value, content=m.content) for m in config.history]

    # -- caching -----------------------------------------------------------

    def _pl_cache_ctx(
        self, config: ChatConfig, system_prompt: str, model: str
    ) -> _CacheCtx | None:
        if self._exact_cache is None and self._semantic_cache is None:
            return None
        if not config.use_cache:
            return None
        personal = bool(config.history or config.tools or config.attachments)
        if personal and config.cache_namespace is None:
            # Context-dependent request with no tenant scope: never share it.
            logger.debug(
                "Skipping cache: request has history/tools/attachments but no cache_namespace."
            )
            return None
        exact_key = (
            request_fingerprint(config, system_prompt=system_prompt, model=model)
            if self._exact_cache is not None
            else None
        )
        scope = (
            request_scope(config, system_prompt=system_prompt, model=model)
            if self._semantic_cache is not None
            else None
        )
        return _CacheCtx(exact_key, scope)

    def _pl_exact_get(self, ctx: _CacheCtx) -> LLMResponse | None:
        if ctx.exact_key is None:
            return None
        hit: LLMResponse | None = None
        with _cache_guard("Exact cache lookup"):
            hit = cast("LLMResponse | None", self._exact_cache.get_key(ctx.exact_key))
        return hit

    def _pl_cache_lookup(
        self, config: ChatConfig, ctx: _CacheCtx | None, model: str, t0: float
    ) -> LLMResponse | None:
        if ctx is None:
            return None
        hit = self._pl_exact_get(ctx)
        if hit is not None:
            self._pl_record_cache_hit("exact", model, t0)
            return hit
        if ctx.scope is not None:
            sem: LLMResponse | None = None
            with _cache_guard("Semantic cache lookup"):
                found, ctx.vector = self._semantic_cache.lookup(
                    config.user_message, scope=ctx.scope
                )
                sem = cast("LLMResponse | None", found)
            if sem is not None:
                self._pl_record_cache_hit("semantic", model, t0)
                return sem
        self._pl_record_cache_misses(ctx)
        return None

    async def _pl_acache_lookup(
        self, config: ChatConfig, ctx: _CacheCtx | None, model: str, t0: float
    ) -> LLMResponse | None:
        if ctx is None:
            return None
        hit = self._pl_exact_get(ctx)
        if hit is not None:
            self._pl_record_cache_hit("exact", model, t0)
            return hit
        if ctx.scope is not None:
            sem: LLMResponse | None
            sem = None
            with _cache_guard("Semantic cache lookup"):
                found, ctx.vector = await self._semantic_cache.alookup(
                    config.user_message, scope=ctx.scope
                )
                sem = cast("LLMResponse | None", found)
            if sem is not None:
                self._pl_record_cache_hit("semantic", model, t0)
                return sem
        self._pl_record_cache_misses(ctx)
        return None

    def _pl_exact_put(self, ctx: _CacheCtx, response: LLMResponse) -> None:
        if ctx.exact_key is None:
            return
        with _cache_guard("Exact cache write"):
            self._exact_cache.put_key(ctx.exact_key, response)

    @staticmethod
    def _pl_cacheable(response: LLMResponse) -> bool:
        # Never cache partial (autofilled) or unfinished tool-call responses.
        return not response.autofilled_fields and response.finish_reason is not (
            FinishReason.TOOL_CALL
        )

    def _pl_cache_store(
        self, config: ChatConfig, ctx: _CacheCtx | None, response: LLMResponse
    ) -> None:
        if ctx is None or not self._pl_cacheable(response):
            return
        self._pl_exact_put(ctx, response)
        if ctx.scope is not None:
            with _cache_guard("Semantic cache write"):
                self._semantic_cache.put(
                    config.user_message, response, scope=ctx.scope, vector=ctx.vector
                )

    async def _pl_acache_store(
        self, config: ChatConfig, ctx: _CacheCtx | None, response: LLMResponse
    ) -> None:
        if ctx is None or not self._pl_cacheable(response):
            return
        self._pl_exact_put(ctx, response)
        if ctx.scope is not None:
            with _cache_guard("Semantic cache write"):
                await self._semantic_cache.aput(
                    config.user_message, response, scope=ctx.scope, vector=ctx.vector
                )

    # -- telemetry ---------------------------------------------------------

    def _pl_record_cache_hit(self, kind: str, model: str, t0: float) -> None:
        lat = (time.perf_counter() - t0) * 1000
        if self._metrics is not None:
            self._metrics.record_cache_hit(kind)
        if self._tracer is not None:
            self._tracer.record_chat_span(
                provider=self.provider, model=model, latency_ms=lat, cache_hit=kind
            )

    def _pl_record_cache_misses(self, ctx: _CacheCtx) -> None:
        if self._metrics is None:
            return
        if ctx.exact_key is not None:
            self._metrics.record_cache_miss("exact")
        if ctx.scope is not None:
            self._metrics.record_cache_miss("semantic")

    def _pl_record_ok(
        self, model: str, t0: float, response: LLMResponse | StreamChunk, operation: str = "chat"
    ) -> None:
        lat = (time.perf_counter() - t0) * 1000
        usage = response.usage or {}
        inp = usage.get("prompt_tokens", 0)
        out = usage.get("completion_tokens", 0)
        tcs = response.tool_calls or []
        if self._tracer is not None:
            self._tracer.record_chat_span(
                provider=self.provider,
                model=model,
                latency_ms=lat,
                input_tokens=inp,
                output_tokens=out,
                tool_calls=len(tcs),
            )
        if self._metrics is not None:
            self._metrics.record_request(
                provider=self.provider,
                model=model,
                operation=operation,
                status="ok",
                latency_s=lat / 1000,
                input_tokens=inp,
                output_tokens=out,
                tool_calls=tcs,
            )

    @contextlib.contextmanager
    def _pl_recording(self, model: str, t0: float) -> Iterator[None]:
        """Record a failed provider call in telemetry; the error propagates unchanged."""
        try:
            yield
        except BaseException as exc:  # boundary: cleaned up / converted, then re-raised
            if isinstance(exc, Exception):
                self._pl_record_error(model, t0, exc)
            raise

    def _pl_record_error(
        self, model: str, t0: float, exc: BaseException, operation: str = "chat"
    ) -> None:
        lat = (time.perf_counter() - t0) * 1000
        if self._tracer is not None:
            self._tracer.record_chat_span(
                provider=self.provider,
                model=model,
                latency_ms=lat,
                status="error",
                error_type=type(exc).__name__,
            )
        if self._metrics is not None:
            self._metrics.record_request(
                provider=self.provider,
                model=model,
                operation=operation,
                status="error",
                latency_s=lat / 1000,
            )

    # -- tool turns --------------------------------------------------------

    @staticmethod
    def _pl_call_args(
        config: ChatConfig,
        message: str,
        run_kwargs: dict[str, Any],
        exchanges: list[ToolExchange],
    ) -> tuple[str, dict[str, Any]]:
        """User message and kwargs for one provider call.

        With native tool exchanges the conversation is: original user message,
        then each assistant tool-call turn and its tool results.  Any other
        *message* (a validation correction) is sent after them as a follow-up.
        """
        if not exchanges:
            return message, run_kwargs
        kw: dict[str, Any] = {**run_kwargs, "tool_exchanges": list(exchanges)}
        if message != config.user_message:
            kw["followup_user_message"] = message
        return config.user_message, kw

    @staticmethod
    def _pl_next_turn(
        config: ChatConfig,
        response: LLMResponse,
        results: list[str],
        native: bool,
        exchanges: list[ToolExchange],
    ) -> str:
        """Record a tool turn; return the user message for the next call."""
        if native:
            exchanges.append(ToolExchange.from_response(response, results))
            return config.user_message
        return build_tool_followup_user_message(
            original_user_message=config.user_message,
            tool_calls=response.tool_calls,
            results=results,
        )

    # -- public API --------------------------------------------------------

    def chat(self, config: ChatConfig) -> LLMResponse:
        """Synchronous chat completion through the full middleware pipeline.

        Order: truncate -> exact cache -> semantic cache -> route model ->
        API call (+ validation retries, tool turns) -> write caches -> telemetry.
        """
        t0 = time.perf_counter()
        prompt, model, config, validation_config, system_prompt = self._pl_prepare(config)
        ctx = self._pl_cache_ctx(config, system_prompt, model)
        cached = self._pl_cache_lookup(config, ctx, model, t0)
        if cached is not None:
            return cached

        adapter = self._get_adapter(model)
        history = self._pl_history(config)
        run_kwargs = self._chat_run_kwargs(config)
        native = bool(getattr(adapter, "supports_native_tool_messages", False))
        exchanges: list[ToolExchange] = []

        def _call(message: str) -> LLMResponse:
            message, kw = self._pl_call_args(config, message, run_kwargs, exchanges)
            result: LLMResponse = adapter.run(prompt, message, history=history, **kw)
            return result

        def _run_validated(message: str) -> LLMResponse:
            return validate_and_retry(_call(message), validation_config, adapter_run=_call)

        with self._pl_recording(model, t0):
            response = _run_validated(config.user_message)
            if config.auto_execute_tools and config.tools is not None:
                for _ in range(config.max_tool_turns):
                    if response.finish_reason is not FinishReason.TOOL_CALL or not (
                        response.tool_calls
                    ):
                        break
                    results = execute_tool_calls_sync(response.tool_calls, config.tools)
                    follow_up = self._pl_next_turn(config, response, results, native, exchanges)
                    response = accumulate_response(response, _run_validated(follow_up))
            self._pl_cache_store(config, ctx, response)
        self._pl_record_ok(model, t0, response)
        return response

    async def achat(self, config: ChatConfig) -> LLMResponse:
        """Async chat completion through the full middleware pipeline."""
        t0 = time.perf_counter()
        prompt, model, config, validation_config, system_prompt = self._pl_prepare(config)
        ctx = self._pl_cache_ctx(config, system_prompt, model)
        cached = await self._pl_acache_lookup(config, ctx, model, t0)
        if cached is not None:
            return cached

        adapter = self._get_adapter(model)
        history = self._pl_history(config)
        run_kwargs = self._chat_run_kwargs(config)

        native = bool(getattr(adapter, "supports_native_tool_messages", False))
        exchanges: list[ToolExchange] = []

        async def _acall(message: str) -> LLMResponse:
            message, kw = self._pl_call_args(config, message, run_kwargs, exchanges)
            result: LLMResponse = await adapter.arun(prompt, message, history=history, **kw)
            return result

        async def _arun_validated(message: str) -> LLMResponse:
            return await async_validate_and_retry(
                await _acall(message), validation_config, adapter_arun=_acall
            )

        with self._pl_recording(model, t0):
            response = await _arun_validated(config.user_message)
            if config.auto_execute_tools and config.tools is not None:
                for _ in range(config.max_tool_turns):
                    if response.finish_reason is not FinishReason.TOOL_CALL or not (
                        response.tool_calls
                    ):
                        break
                    results = await execute_tool_calls_async(response.tool_calls, config.tools)
                    follow_up = self._pl_next_turn(config, response, results, native, exchanges)
                    response = accumulate_response(response, await _arun_validated(follow_up))
            await self._pl_acache_store(config, ctx, response)
        self._pl_record_ok(model, t0, response)
        return response

    # -- streaming -----------------------------------------------------------

    def _stream_request(
        self, prompt: RactoPrompt, model: str, config: ChatConfig, adapter: Any
    ) -> Any:
        """Provider request for a stream (default: the adapter's chat request)."""
        return adapter._build_request(
            prompt,
            config.user_message,
            history=self._pl_history(config),
            **self._chat_run_kwargs(config),
        )

    def _stream_events(  # pragma: no cover
        self, request: Any, model: str
    ) -> Iterator[StreamChunk]:
        """Open the provider stream and yield :class:`StreamChunk` objects."""
        raise NotImplementedError

    def _astream_events(  # pragma: no cover
        self, request: Any, model: str
    ) -> AsyncIterator[StreamChunk]:
        """Async variant of :meth:`_stream_events`."""
        raise NotImplementedError

    def _pl_on_chunk(
        self, chunk: StreamChunk, validation_config: Any, state: dict[str, Any], model: str
    ) -> None:
        """Validate final chunks; record telemetry once, as soon as usage is known."""
        if not chunk.is_final:
            return
        if validation_config.response_model is not None:
            chunk.parsed = validate_stream_final(chunk.accumulated_text, validation_config)
        if state["recorded"]:
            return
        state["final"] = chunk
        if chunk.usage:
            state["recorded"] = True
            self._pl_record_ok(model, state["t0"], chunk, operation="stream")

    def _pl_stream_done(self, state: dict[str, Any], model: str) -> None:
        if not state["recorded"] and state["final"] is not None:
            state["recorded"] = True
            self._pl_record_ok(model, state["t0"], state["final"], operation="stream")

    def _pl_stream_failed(self, state: dict[str, Any], model: str, exc: Exception) -> Exception:
        """Record the failure and return the exception to raise (provider errors wrapped)."""
        if not state["recorded"]:
            state["recorded"] = True
            self._pl_record_error(model, state["t0"], exc, operation="stream")
        if isinstance(exc, RactoGatewayError):
            return exc
        return self._wrap_stream_error(exc)

    @contextlib.contextmanager
    def _pl_stream_guard(self, state: dict[str, Any], model: str) -> Iterator[None]:
        """Provider stream boundary: record the failure, raise it as a RactoGateway error."""
        try:
            yield
        except Exception as exc:  # provider-SDK stream boundary: recorded, then re-raised
            err = self._pl_stream_failed(state, model, exc)
            if err is exc:
                raise
            raise err from exc

    def _wrap_stream_error(self, exc: Exception) -> Exception:
        """Map a provider SDK exception to a RactoGateway error (kits may override)."""
        return _wrap_provider_error(exc, self.provider)

    def stream(self, config: ChatConfig) -> Iterator[StreamChunk]:
        """Synchronous streaming — yields :class:`StreamChunk` objects.

        The final chunk is validated against ``response_model`` (streams
        cannot be retried) and telemetry is recorded once per stream.

        Example::

            for chunk in kit.stream(config):
                print(chunk.delta.text, end="", flush=True)
        """
        state: dict[str, Any] = {"t0": time.perf_counter(), "recorded": False, "final": None}
        prompt, model, config, validation_config, _ = self._pl_prepare(config)
        with self._pl_stream_guard(state, model):
            request = self._stream_request(prompt, model, config, self._get_adapter(model))
            for chunk in self._stream_events(request, model):
                self._pl_on_chunk(chunk, validation_config, state, model)
                yield chunk
        self._pl_stream_done(state, model)

    async def astream(self, config: ChatConfig) -> AsyncIterator[StreamChunk]:
        """Async streaming — yields :class:`StreamChunk` objects."""
        state: dict[str, Any] = {"t0": time.perf_counter(), "recorded": False, "final": None}
        prompt, model, config, validation_config, _ = self._pl_prepare(config)
        with self._pl_stream_guard(state, model):
            request = self._stream_request(prompt, model, config, self._get_adapter(model))
            async for chunk in self._astream_events(request, model):
                self._pl_on_chunk(chunk, validation_config, state, model)
                yield chunk
        self._pl_stream_done(state, model)


__all__ = [
    "ChatPipelineMixin",
    "EmbeddingPipelineMixin",
    "KitPlumbingMixin",
    "flush_tool_calls",
]

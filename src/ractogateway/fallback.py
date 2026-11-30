"""Cross-provider fallback — keep answering when one provider fails.

:class:`FallbackKit` holds an ordered list of kits and behaves like a single
kit (``chat`` / ``achat`` / ``stream`` / ``astream`` / ``embed`` / ``aembed``).
Each call goes to the first kit; when it raises a provider error the call
moves to the next one::

    from ractogateway import FallbackKit, RetryPolicy

    kit = FallbackKit(
        ["openai/gpt-4o", "anthropic/claude-sonnet-5-5", "google/gemini-2.5-pro"],
        retry=RetryPolicy(max_attempts=2),       # retry each kit before moving on
        default_prompt=my_prompt,                # passed to kits built from strings
    )
    response = kit.chat(ChatConfig(user_message="Hello"))
    print(response.model)                        # which model actually answered

Streams fall back only while no chunk has been yielded yet; a failure
mid-stream is re-raised, because the caller has already seen partial output.
"""

from __future__ import annotations

import functools
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any

from ractogateway._models.chat import ChatConfig
from ractogateway._models.embedding import EmbeddingConfig, EmbeddingResponse
from ractogateway._models.stream import StreamChunk
from ractogateway.adapters.base import LLMResponse
from ractogateway.exceptions import RactoGatewayError
from ractogateway.resilience import RetryPolicy, aretry_call, retry_call

#: Called as ``on_fallback(failed_index, error, next_index)`` before moving on.
FallbackHook = Callable[[int, BaseException, int], None]


class AllProvidersFailedError(RactoGatewayError):
    """Every kit in a :class:`FallbackKit` failed.

    Attributes
    ----------
    errors:
        ``(kit_label, exception)`` for each kit that was tried, in order.
    """

    def __init__(self, errors: list[tuple[str, BaseException]]) -> None:
        summary = "; ".join(f"{label}: {type(exc).__name__}: {exc}" for label, exc in errors)
        super().__init__(f"All {len(errors)} providers failed — {summary}")
        self.errors = errors


def _default_should_fallback(exc: BaseException) -> bool:
    return isinstance(exc, RactoGatewayError)


def _label(kit: Any) -> str:
    provider = getattr(kit, "provider", type(kit).__name__)
    model = getattr(kit, "_model", None) or getattr(kit, "model", None)
    return f"{provider}/{model}" if isinstance(model, str) else str(provider)


class FallbackKit:
    """An ordered chain of developer kits that acts as one kit.

    Parameters
    ----------
    kits:
        Kits to try in order.  Each item is a kit instance or a model string
        (``"anthropic/claude-sonnet-5-5"``) resolved with
        :func:`~ractogateway.factory.get_kit`.
    retry:
        Optional :class:`~ractogateway.resilience.RetryPolicy` applied to each
        kit before falling back to the next one.
    should_fallback:
        Decides whether an exception moves the call to the next kit.
        Default: any :class:`~ractogateway.exceptions.RactoGatewayError`
        (rate limits, outages, timeouts, auth, bad requests, validation).
        Other exceptions — programming errors — are raised at once.
    on_fallback:
        Optional hook called before moving to the next kit, e.g. for logging.
    **kit_kwargs:
        Constructor arguments for kits built from model strings
        (``default_prompt=``, ``tracer=`` ...).
    """

    provider: str = "fallback"

    def __init__(
        self,
        kits: Sequence[Any],
        *,
        retry: RetryPolicy | None = None,
        should_fallback: Callable[[BaseException], bool] | None = None,
        on_fallback: FallbackHook | None = None,
        **kit_kwargs: Any,
    ) -> None:
        if not kits:
            raise ValueError("FallbackKit needs at least one kit or model string.")
        resolved: list[Any] = []
        for item in kits:
            if isinstance(item, str):
                from ractogateway.factory import get_kit

                resolved.append(get_kit(item, **kit_kwargs))
            else:
                resolved.append(item)
        self.kits: list[Any] = resolved
        self._retry = retry
        self._should_fallback = should_fallback or _default_should_fallback
        self._on_fallback = on_fallback

    @property
    def _model(self) -> str:
        return _label(self.kits[0])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _members(self, method: str) -> list[tuple[int, Any]]:
        members = [(i, k) for i, k in enumerate(self.kits) if hasattr(k, method)]
        if not members:
            raise AttributeError(f"No kit in this FallbackKit supports {method}().")
        return members

    def _handle(
        self,
        exc: BaseException,
        index: int,
        position: int,
        members: list[tuple[int, Any]],
        errors: list[tuple[str, BaseException]],
        kit: Any,
    ) -> None:
        if not self._should_fallback(exc):
            raise exc
        errors.append((_label(kit), exc))
        if self._on_fallback is not None and position + 1 < len(members):
            self._on_fallback(index, exc, members[position + 1][0])

    def _call(self, method: str, arg: Any) -> Any:
        members = self._members(method)
        errors: list[tuple[str, BaseException]] = []
        for position, (index, kit) in enumerate(members):
            fn = getattr(kit, method)
            try:
                if self._retry is not None:
                    return retry_call(functools.partial(fn, arg), self._retry)
                return fn(arg)
            except Exception as exc:
                self._handle(exc, index, position, members, errors, kit)
        raise AllProvidersFailedError(errors) from errors[-1][1]

    async def _acall(self, method: str, arg: Any) -> Any:
        members = self._members(method)
        errors: list[tuple[str, BaseException]] = []
        for position, (index, kit) in enumerate(members):
            fn = getattr(kit, method)
            try:
                if self._retry is not None:
                    return await aretry_call(functools.partial(fn, arg), self._retry)
                return await fn(arg)
            except Exception as exc:
                self._handle(exc, index, position, members, errors, kit)
        raise AllProvidersFailedError(errors) from errors[-1][1]

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def chat(self, config: ChatConfig) -> LLMResponse:
        """Chat with the first kit that succeeds."""
        result: LLMResponse = self._call("chat", config)
        return result

    async def achat(self, config: ChatConfig) -> LLMResponse:
        """Async chat with the first kit that succeeds."""
        result: LLMResponse = await self._acall("achat", config)
        return result

    # ------------------------------------------------------------------
    # Streaming — fall back only before the first chunk
    # ------------------------------------------------------------------

    def stream(self, config: ChatConfig) -> Iterator[StreamChunk]:
        """Stream from the first kit that starts successfully."""
        members = self._members("stream")
        errors: list[tuple[str, BaseException]] = []
        attempts = self._retry.max_attempts if self._retry is not None else 1
        for position, (index, kit) in enumerate(members):
            for attempt in range(1, attempts + 1):
                started = False
                try:
                    for chunk in kit.stream(config):
                        started = True
                        yield chunk
                    return
                except Exception as exc:
                    if started:
                        raise
                    if (
                        self._retry is not None
                        and attempt < attempts
                        and self._retry.is_retryable(exc)
                    ):
                        from ractogateway import resilience

                        resilience._sleep(self._retry.delay_for(attempt, exc))
                        continue
                    self._handle(exc, index, position, members, errors, kit)
                    break
        raise AllProvidersFailedError(errors) from errors[-1][1]

    async def astream(self, config: ChatConfig) -> AsyncIterator[StreamChunk]:
        """Async stream from the first kit that starts successfully."""
        members = self._members("astream")
        errors: list[tuple[str, BaseException]] = []
        attempts = self._retry.max_attempts if self._retry is not None else 1
        for position, (index, kit) in enumerate(members):
            for attempt in range(1, attempts + 1):
                started = False
                try:
                    async for chunk in kit.astream(config):
                        started = True
                        yield chunk
                    return
                except Exception as exc:
                    if started:
                        raise
                    if (
                        self._retry is not None
                        and attempt < attempts
                        and self._retry.is_retryable(exc)
                    ):
                        from ractogateway import resilience

                        await resilience._asleep(self._retry.delay_for(attempt, exc))
                        continue
                    self._handle(exc, index, position, members, errors, kit)
                    break
        raise AllProvidersFailedError(errors) from errors[-1][1]

    # ------------------------------------------------------------------
    # Embeddings — only kits that have embed() take part
    # ------------------------------------------------------------------

    def embed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Embed with the first embedding-capable kit that succeeds."""
        result: EmbeddingResponse = self._call("embed", config)
        return result

    async def aembed(self, config: EmbeddingConfig) -> EmbeddingResponse:
        """Async embed with the first embedding-capable kit that succeeds."""
        result: EmbeddingResponse = await self._acall("aembed", config)
        return result


__all__ = ["AllProvidersFailedError", "FallbackHook", "FallbackKit"]

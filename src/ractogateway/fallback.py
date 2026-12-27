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

What triggers a fallback
------------------------
By default only *provider* failures: timeouts, connection errors, rate limits
(429), 5xx / unknown-status API errors and auth errors (credentials are per
provider).  Request problems — 4xx bad requests, guardrail violations, budget
limits, structured-output validation — are raised at once, because another
provider would not fix them.

Shared retry budget
-------------------
Every call opens one :class:`~ractogateway.resilience.RetryBudget` that all
retry layers draw from: this kit's ``retry=`` policy, each member kit's own
``retry=`` and stream restarts.  So ``retry=RetryPolicy(max_attempts=3)`` over
three kits makes at most ``3 + 2`` provider calls, not ``3 x 3`` (or ``27``
with kit-level retries too).  The default budget is ``max_attempts - 1``
retries per call (2 without a policy); pass ``retry_budget=`` an int, a
factory returning a :class:`~ractogateway.resilience.RetryBudget`, or
``None`` for the old independent per-layer retries.

Circuit breaker
---------------
After ``breaker_threshold`` consecutive provider failures a kit is skipped for
``breaker_cooldown`` seconds, so requests stop paying a dead provider's
latency (and retries).  After the cool-down one trial request is let through
(half-open); success closes the breaker, failure re-opens it.  Set
``breaker_threshold=0`` to disable.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from types import EllipsisType
from typing import Any

from ractogateway._models.chat import ChatConfig
from ractogateway._models.embedding import EmbeddingConfig, EmbeddingResponse
from ractogateway._models.stream import StreamChunk
from ractogateway.adapters.base import LLMResponse
from ractogateway.exceptions import (
    RactoGatewayAPIError,
    RactoGatewayAuthError,
    RactoGatewayError,
    RactoGatewayTimeoutError,
)
from ractogateway.resilience import (
    RetryBudget,
    RetryPolicy,
    aretry_call,
    retry_budget,
    retry_call,
)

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


_HTTP_CLIENT_ERROR_MIN = 400
_HTTP_SERVER_ERROR_MIN = 500
#: 4xx statuses that are provider-side conditions rather than bad requests.
_PROVIDER_4XX = frozenset({408, 429})


def _default_should_fallback(exc: BaseException) -> bool:
    """Fall back on provider failures only (see module docstring)."""
    if isinstance(exc, (RactoGatewayTimeoutError, RactoGatewayAuthError)):
        return True
    if isinstance(exc, AllProvidersFailedError):
        return True
    if isinstance(exc, RactoGatewayAPIError):
        status = exc.status_code
        if status is None or status >= _HTTP_SERVER_ERROR_MIN or status in _PROVIDER_4XX:
            return True
        return status < _HTTP_CLIENT_ERROR_MIN
    return False


class _Breaker:
    """Consecutive-failure circuit breaker for one kit (thread-safe)."""

    def __init__(self, threshold: int, cooldown: float) -> None:
        self.threshold = threshold
        self.cooldown = cooldown
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_in_flight = False
        self._lock = threading.Lock()

    def allow(self) -> bool:
        if self.threshold <= 0:
            return True
        with self._lock:
            if self._opened_at is None:
                return True
            if time.monotonic() - self._opened_at < self.cooldown or self._trial_in_flight:
                return False
            self._trial_in_flight = True  # half-open: one trial request
            return True

    def success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._trial_in_flight = False

    def failure(self) -> None:
        if self.threshold <= 0:
            return
        with self._lock:
            self._failures += 1
            self._trial_in_flight = False
            if self._failures >= self.threshold:
                self._opened_at = time.monotonic()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._opened_at is not None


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
        Default: provider failures only — timeouts, connection errors, 429,
        5xx and auth errors.  Bad requests (4xx), guardrail, budget and
        validation errors and programming errors are raised at once.
    on_fallback:
        Optional hook called before moving to the next kit, e.g. for logging.
    breaker_threshold:
        Consecutive provider failures that open a kit's circuit breaker
        (default 5; ``0`` disables the breaker).
    breaker_cooldown:
        Seconds an open breaker skips its kit before a half-open trial.
    retry_budget:
        Retries allowed per call across *all* layers (see module docs).
        Default ``retry.max_attempts - 1`` (2 without a policy); an int, a
        zero-argument factory returning a :class:`RetryBudget`, or ``None`` to
        disable sharing.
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
        breaker_threshold: int = 5,
        breaker_cooldown: float = 30.0,
        retry_budget: int | Callable[[], RetryBudget] | EllipsisType | None = ...,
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
        self._breakers = [_Breaker(breaker_threshold, breaker_cooldown) for _ in resolved]
        if isinstance(retry_budget, EllipsisType):
            retry_budget = max(retry.max_attempts - 1, 0) if retry is not None else 2
        if isinstance(retry_budget, int) and retry_budget < 0:
            raise ValueError("retry_budget must be >= 0.")
        self._retry_budget = retry_budget

    def _new_budget(self) -> RetryBudget | None:
        """A fresh shared budget for one call (``None`` when sharing is off)."""
        spec = self._retry_budget
        if spec is None:
            return None
        if isinstance(spec, int):
            return RetryBudget(spec)
        return spec()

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
        healthy = [(i, k) for i, k in members if self._breakers[i].allow()]
        # Every breaker open: still try the chain rather than fail without a call.
        return healthy or members

    def breaker_open(self, index: int) -> bool:
        """``True`` while the kit at *index* is skipped by its circuit breaker."""
        return self._breakers[index].is_open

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
        self._breakers[index].failure()
        errors.append((_label(kit), exc))
        if self._on_fallback is not None and position + 1 < len(members):
            self._on_fallback(index, exc, members[position + 1][0])

    def _call(self, method: str, arg: Any) -> Any:
        with retry_budget(self._new_budget()):
            return self._call_chain(method, arg)

    def _call_chain(self, method: str, arg: Any) -> Any:
        members = self._members(method)
        errors: list[tuple[str, BaseException]] = []
        for position, (index, kit) in enumerate(members):
            fn = getattr(kit, method)
            try:
                if self._retry is not None:
                    result = retry_call(functools.partial(fn, arg), self._retry)
                else:
                    result = fn(arg)
                self._breakers[index].success()
                return result
            except Exception as exc:  # noqa: BLE001 - classified by should_fallback; non-provider errors re-raised
                self._handle(exc, index, position, members, errors, kit)
        raise AllProvidersFailedError(errors) from errors[-1][1]

    async def _acall(self, method: str, arg: Any) -> Any:
        with retry_budget(self._new_budget()):
            return await self._acall_chain(method, arg)

    async def _acall_chain(self, method: str, arg: Any) -> Any:
        members = self._members(method)
        errors: list[tuple[str, BaseException]] = []
        for position, (index, kit) in enumerate(members):
            fn = getattr(kit, method)
            try:
                if self._retry is not None:
                    result = await aretry_call(functools.partial(fn, arg), self._retry)
                else:
                    result = await fn(arg)
                self._breakers[index].success()
                return result
            except Exception as exc:  # noqa: BLE001 - classified by should_fallback; non-provider errors re-raised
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

    def _stream_retry_delay(
        self, attempt: int, exc: BaseException, budget: RetryBudget | None
    ) -> float | None:
        """Backoff before restarting a stream that failed before its first chunk."""
        if self._retry is None or not self._retry.should_retry(attempt, exc):
            return None
        delay = self._retry.delay_for(attempt, exc)
        if budget is not None and not budget.try_acquire(delay):
            return None
        return delay

    def stream(self, config: ChatConfig) -> Iterator[StreamChunk]:
        """Stream from the first kit that starts successfully."""
        members = self._members("stream")
        errors: list[tuple[str, BaseException]] = []
        attempts = self._retry.max_attempts if self._retry is not None else 1
        budget = self._new_budget()
        for position, (index, kit) in enumerate(members):
            for attempt in range(1, attempts + 1):
                started = False
                try:
                    for chunk in kit.stream(config):
                        if not started:
                            started = True
                            self._breakers[index].success()
                        yield chunk
                    self._breakers[index].success()
                    return
                except Exception as exc:  # boundary: cleaned up / converted, then re-raised
                    if started:
                        raise
                    delay = self._stream_retry_delay(attempt, exc, budget)
                    if delay is not None:
                        from ractogateway import resilience

                        resilience._sleep(delay)
                        continue
                    self._handle(exc, index, position, members, errors, kit)
                    break
        raise AllProvidersFailedError(errors) from errors[-1][1]

    async def astream(self, config: ChatConfig) -> AsyncIterator[StreamChunk]:
        """Async stream from the first kit that starts successfully."""
        members = self._members("astream")
        errors: list[tuple[str, BaseException]] = []
        attempts = self._retry.max_attempts if self._retry is not None else 1
        budget = self._new_budget()
        for position, (index, kit) in enumerate(members):
            for attempt in range(1, attempts + 1):
                started = False
                try:
                    async for chunk in kit.astream(config):
                        if not started:
                            started = True
                            self._breakers[index].success()
                        yield chunk
                    self._breakers[index].success()
                    return
                except Exception as exc:  # boundary: cleaned up / converted, then re-raised
                    if started:
                        raise
                    delay = self._stream_retry_delay(attempt, exc, budget)
                    if delay is not None:
                        from ractogateway import resilience

                        await resilience._asleep(delay)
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

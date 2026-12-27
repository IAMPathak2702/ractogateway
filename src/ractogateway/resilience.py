"""Retry with exponential backoff — one policy for every provider.

Pass a :class:`RetryPolicy` to any developer kit (``retry=RetryPolicy()``)
or to :class:`~ractogateway.fallback.FallbackKit`.  Rate limits (HTTP 429),
transient server errors (5xx), timeouts and dropped connections are
retried; auth errors, bad requests and validation errors are not.

Example::

    from ractogateway import RetryPolicy
    from ractogateway import openai_developer_kit as opd

    kit = opd.OpenAIDeveloperKit(model="gpt-4o", retry=RetryPolicy(max_attempts=4))

The provider's ``Retry-After`` header wins over the computed backoff when it
is present.  It is honoured up to :attr:`RetryPolicy.max_retry_after`; a longer
instruction fails fast instead of waiting less than asked and wasting the
attempt.

Shared retry budget
-------------------
Retries can happen at several layers at once: a kit's own ``retry=``, a
:class:`~ractogateway.fallback.FallbackKit` retrying each kit, and the chain
moving from kit to kit.  Without coordination the attempts multiply
(3 kits x 3 attempts x 3 attempts).  A :class:`RetryBudget` caps the *total*
number of retries (and optionally the total time spent sleeping) for one
logical request across every layer::

    from ractogateway.resilience import RetryBudget, retry_budget

    with retry_budget(RetryBudget(max_retries=3, max_wait_seconds=20)):
        kit.chat(config)          # all nested retry loops draw from the same 3

:class:`~ractogateway.fallback.FallbackKit` opens one automatically for each
call (``retry_budget=`` on the kit).  An exhausted budget re-raises the error
at once, which lets a fallback chain move on to the next provider.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import random
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from typing import TypeVar

from pydantic import BaseModel, Field

from ractogateway.exceptions import (
    RactoGatewayAPIError,
    RactoGatewayConnectionError,
    RactoGatewayRateLimitError,
    RactoGatewayTimeoutError,
)

T = TypeVar("T")

#: HTTP statuses that are worth retrying.
#: 409 (conflict) and 425 (too early) are not retried by default: retrying them
#: can repeat non-idempotent work.  Add them via ``retry_statuses=`` if needed.
DEFAULT_RETRY_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504, 529})


class RetryPolicy(BaseModel):
    """How many times to retry a failed provider call, and how long to wait.

    Parameters
    ----------
    max_attempts:
        Total attempts including the first call.  ``1`` disables retries.
    initial_delay:
        Wait before the first retry, in seconds.
    multiplier:
        Each further retry waits ``multiplier`` times longer.
    max_delay:
        Upper bound for any single wait, in seconds.
    jitter:
        Randomise each wait between 50% and 100% of its value, so many
        clients hitting the same limit do not retry in lockstep.
    retry_statuses:
        HTTP statuses that count as transient.
    retry_on_timeout:
        Retry :class:`~ractogateway.exceptions.RactoGatewayTimeoutError`.
    retry_on_connection_error:
        Retry :class:`~ractogateway.exceptions.RactoGatewayConnectionError`.
    respect_retry_after:
        Use the provider's ``Retry-After`` value when it sends one.
    max_retry_after:
        Longest ``Retry-After`` (seconds) the policy will wait.  A longer value
        stops retrying and re-raises the rate-limit error immediately.
    """

    max_attempts: int = Field(default=3, ge=1, le=20)
    initial_delay: float = Field(default=0.5, ge=0.0)
    multiplier: float = Field(default=2.0, ge=1.0)
    max_delay: float = Field(default=30.0, gt=0.0)
    jitter: bool = True
    retry_statuses: frozenset[int] = DEFAULT_RETRY_STATUSES
    retry_on_timeout: bool = True
    retry_on_connection_error: bool = True
    respect_retry_after: bool = True
    max_retry_after: float = Field(default=120.0, gt=0.0)

    model_config = {"frozen": True}

    def is_retryable(self, exc: BaseException) -> bool:
        """Return ``True`` when *exc* is a transient provider failure."""
        if isinstance(exc, RactoGatewayTimeoutError):
            return self.retry_on_timeout
        if isinstance(exc, RactoGatewayConnectionError):
            return self.retry_on_connection_error
        if isinstance(exc, RactoGatewayRateLimitError):
            return True
        if isinstance(exc, RactoGatewayAPIError):
            return exc.status_code is not None and exc.status_code in self.retry_statuses
        return False

    def waits_too_long(self, exc: BaseException) -> bool:
        """``True`` when the provider asks to wait longer than ``max_retry_after``."""
        return (
            self.respect_retry_after
            and isinstance(exc, RactoGatewayRateLimitError)
            and exc.retry_after is not None
            and exc.retry_after > self.max_retry_after
        )

    def should_retry(self, attempt: int, exc: BaseException) -> bool:
        """Whether failed attempt *attempt* (1-based) should be retried."""
        return (
            attempt < self.max_attempts and self.is_retryable(exc) and not self.waits_too_long(exc)
        )

    def delay_for(self, attempt: int, exc: BaseException | None = None) -> float:
        """Seconds to wait after failed attempt number *attempt* (1-based)."""
        if (
            self.respect_retry_after
            and isinstance(exc, RactoGatewayRateLimitError)
            and exc.retry_after is not None
        ):
            return float(exc.retry_after)
        delay = min(self.initial_delay * (self.multiplier ** (attempt - 1)), self.max_delay)
        if self.jitter:
            delay *= 0.5 + random.random() / 2  # noqa: S311 — jitter, not crypto
        return delay


class RetryBudget:
    """A cap on retries for one logical request, shared by every retry layer.

    Parameters
    ----------
    max_retries:
        Total retries (not counting first attempts) allowed across all layers.
    max_wait_seconds:
        Optional cap on the total time spent sleeping between retries.

    Thread-safe; one budget may be shared by concurrent sub-calls.
    """

    def __init__(self, max_retries: int = 3, *, max_wait_seconds: float | None = None) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if max_wait_seconds is not None and max_wait_seconds < 0:
            raise ValueError("max_wait_seconds must be >= 0.")
        self.max_retries = max_retries
        self.max_wait_seconds = max_wait_seconds
        self._used = 0
        self._waited = 0.0
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        """Retries taken so far."""
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        """Retries left."""
        with self._lock:
            return max(self.max_retries - self._used, 0)

    @property
    def waited_seconds(self) -> float:
        """Total backoff granted so far."""
        with self._lock:
            return self._waited

    def try_acquire(self, delay: float) -> bool:
        """Claim one retry that will sleep *delay* seconds; ``False`` when exhausted."""
        with self._lock:
            if self._used >= self.max_retries:
                return False
            if self.max_wait_seconds is not None and self._waited + delay > self.max_wait_seconds:
                return False
            self._used += 1
            self._waited += delay
            return True

    def __repr__(self) -> str:
        return f"RetryBudget(used={self.used}/{self.max_retries})"


_CURRENT_BUDGET: contextvars.ContextVar[RetryBudget | None] = contextvars.ContextVar(
    "racto_retry_budget", default=None
)


def current_retry_budget() -> RetryBudget | None:
    """The :class:`RetryBudget` active in this thread / task, if any."""
    return _CURRENT_BUDGET.get()


@contextlib.contextmanager
def retry_budget(budget: RetryBudget | None) -> Iterator[RetryBudget | None]:
    """Make *budget* the shared budget for retry loops inside the block.

    An outer budget wins: nesting does not reset or enlarge it, so a kit
    inside a fallback chain cannot grant itself fresh retries.
    """
    if budget is None or _CURRENT_BUDGET.get() is not None:
        yield _CURRENT_BUDGET.get()
        return
    token = _CURRENT_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _CURRENT_BUDGET.reset(token)


def _grant(
    policy: RetryPolicy, attempt: int, exc: BaseException, stop: Callable[[], bool] | None = None
) -> float | None:
    """Seconds to wait before retrying, or ``None`` when the retry is not allowed."""
    if not policy.should_retry(attempt, exc) or (stop is not None and stop()):
        return None
    delay = policy.delay_for(attempt, exc)
    budget = _CURRENT_BUDGET.get()
    if budget is not None and not budget.try_acquire(delay):
        return None
    return delay


#: Hook used for sleeping; tests replace it to avoid real waits.
_sleep: Callable[[float], None] = time.sleep


async def _asleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def retry_call(
    fn: Callable[[], T], policy: RetryPolicy, *, stop: Callable[[], bool] | None = None
) -> T:
    """Call *fn* and retry it under *policy* while it raises retryable errors.

    Each retry also draws from the active :class:`RetryBudget`, if any.  A
    *stop* callback returning ``True`` ends the retries early.
    """
    attempt = 1
    while True:
        try:
            return fn()
        except Exception as exc:  # boundary: cleaned up / converted, then re-raised
            delay = _grant(policy, attempt, exc, stop)
            if delay is None:
                raise
            _sleep(delay)
            attempt += 1


async def aretry_call(
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    stop: Callable[[], bool] | None = None,
) -> T:
    """Async variant of :func:`retry_call`."""
    attempt = 1
    while True:
        try:
            return await fn()
        except Exception as exc:  # boundary: cleaned up / converted, then re-raised
            delay = _grant(policy, attempt, exc, stop)
            if delay is None:
                raise
            await _asleep(delay)
            attempt += 1


__all__ = [
    "DEFAULT_RETRY_STATUSES",
    "RetryBudget",
    "RetryPolicy",
    "aretry_call",
    "current_retry_budget",
    "retry_budget",
    "retry_call",
]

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
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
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


#: Hook used for sleeping; tests replace it to avoid real waits.
_sleep: Callable[[float], None] = time.sleep


async def _asleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def retry_call(fn: Callable[[], T], policy: RetryPolicy) -> T:
    """Call *fn* and retry it under *policy* while it raises retryable errors."""
    attempt = 1
    while True:
        try:
            return fn()
        except Exception as exc:
            if not policy.should_retry(attempt, exc):
                raise
            _sleep(policy.delay_for(attempt, exc))
            attempt += 1


async def aretry_call(fn: Callable[[], Awaitable[T]], policy: RetryPolicy) -> T:
    """Async variant of :func:`retry_call`."""
    attempt = 1
    while True:
        try:
            return await fn()
        except Exception as exc:
            if not policy.should_retry(attempt, exc):
                raise
            await _asleep(policy.delay_for(attempt, exc))
            attempt += 1


__all__ = ["DEFAULT_RETRY_STATUSES", "RetryPolicy", "aretry_call", "retry_call"]

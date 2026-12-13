"""Distributed fixed-window rate limiter backed by Redis.

Each request adds to a counter stored at
``"{key_prefix}:{user_id}:{unix_minute}"`` which expires after 60 seconds.

Algorithm and guarantees
------------------------
This is a **fixed one-minute window**, not a sliding window or token bucket.
A caller can spend up to ``max_tokens_per_minute`` at the end of one minute
and again at the start of the next, so short bursts of up to 2x the limit are
possible across a window boundary.

Check-and-increment runs as a single Lua script, so it is atomic across every
worker sharing the Redis instance: concurrent requests can never push a window
past its limit.

Example::

    from ractogateway.redis import RedisRateLimiter, RateLimitConfig

    limiter = RedisRateLimiter(
        url="redis://localhost:6379/0",
        config=RateLimitConfig(max_tokens_per_minute=5_000),
    )

    if not limiter.check_and_consume(user_id="user_42", tokens=estimated_tokens):
        raise RuntimeError("Rate limit exceeded — try again in a minute.")
"""

from __future__ import annotations

import threading
import time
from typing import Any

from ractogateway.redis._models import RateLimitConfig


def _require_redis() -> Any:
    try:
        import redis as redis_lib
    except ImportError as exc:
        raise ImportError(
            "The 'redis' package is required for RedisRateLimiter. "
            "Install it with:  pip install ractogateway[redis]"
        ) from exc
    return redis_lib


#: KEYS[1] = window key, ARGV[1] = tokens, ARGV[2] = limit, ARGV[3] = ttl seconds.
#: Returns 1 when consumed, 0 when the request would exceed the limit.
_CONSUME_LUA = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local tokens = tonumber(ARGV[1])
if current + tokens > tonumber(ARGV[2]) then
  return 0
end
local after = redis.call('INCRBY', KEYS[1], tokens)
if after == tokens then
  redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
end
return 1
"""


class RedisRateLimiter:
    """Fleet-wide token-budget rate limiter backed by a shared Redis instance.

    Parameters
    ----------
    url:
        Redis connection URL.  Ignored when *client* is provided.
    client:
        Pre-built ``redis.Redis`` client.  Useful for connection-pool sharing
        or unit-test mocking.
    config:
        :class:`~ractogateway.redis.RateLimitConfig` controlling the token
        budget and Redis key namespace.  Defaults are applied when ``None``.
    """

    def __init__(
        self,
        *,
        url: str = "redis://localhost:6379/0",
        client: Any | None = None,
        config: RateLimitConfig | None = None,
    ) -> None:
        self._url = url
        self._provided_client = client
        self._config = config or RateLimitConfig()
        self._cached_client: Any | None = None
        self._script: Any | None = None
        self._init_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _client(self) -> Any:
        if self._provided_client is not None:
            return self._provided_client
        if self._cached_client is None:
            with self._init_lock:
                if self._cached_client is None:
                    self._cached_client = _require_redis().from_url(
                        self._url, decode_responses=True
                    )
        return self._cached_client

    def _current_key(self, user_id: str) -> str:
        """Build the Redis key for the current 60-second window."""
        unix_minute = int(time.time()) // 60
        return f"{self._config.key_prefix}:{user_id}:{unix_minute}"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_and_consume(self, user_id: str, tokens: int = 1) -> bool:
        """Atomically consume *tokens* from *user_id*'s current-minute budget.

        Returns ``True`` when the tokens were consumed, or ``False`` (nothing
        consumed) when they would push the window past the limit.  The check
        and the increment run in one Lua script, so concurrent callers on any
        number of workers cannot overshoot the limit inside a window.

        Parameters
        ----------
        user_id:
            Opaque identifier for the caller (e.g. API key, user UUID).
        tokens:
            Number of tokens to consume.  Defaults to ``1`` for request-count
            limiting; pass the estimated LLM token count for cost-based limiting.
        """
        if tokens <= 0:
            return True
        cli = self._client()
        if self._script is None:
            self._script = cli.register_script(_CONSUME_LUA)
        result = self._script(
            keys=[self._current_key(user_id)],
            args=[int(tokens), int(self._config.max_tokens_per_minute), 60],
        )
        return bool(int(result))

    def get_remaining(self, user_id: str) -> int:
        """Return the remaining token budget for the current minute.

        Returns ``max_tokens_per_minute`` if the user has not made any requests
        in the current window.
        """
        key = self._current_key(user_id)
        raw = self._client().get(key)
        used = int(raw) if raw is not None else 0
        return max(0, self._config.max_tokens_per_minute - used)

    def reset(self, user_id: str) -> None:
        """Delete *all* rate-limit keys for *user_id* (current and any stale windows).

        Intended for admin / testing use.  Uses SCAN to avoid blocking.
        """
        cli = self._client()
        pattern = f"{self._config.key_prefix}:{user_id}:*"
        cursor = 0
        while True:
            cursor, keys = cli.scan(cursor, match=pattern, count=100)
            if keys:
                cli.delete(*keys)
            if cursor == 0:
                break

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"RedisRateLimiter(max_tpm={self._config.max_tokens_per_minute}, "
            f"prefix={self._config.key_prefix!r})"
        )

"""Distributed sliding-window rate limiter backed by Redis.

Algorithm and guarantees
------------------------
The default is a **sliding-window log**: every admitted request is stored in
a per-user sorted set, scored by the Redis server's clock, together with its
token count.  A request is admitted only when the tokens used in the *last*
``window_seconds`` (not the current calendar minute) plus the new tokens stay
within ``max_tokens_per_minute``.  There is no window boundary to exploit, so
the 2x burst of a fixed window cannot happen.

* **Atomic.**  Pruning, summing, checking and recording run in one Lua script,
  so concurrent requests on any number of workers cannot overshoot the limit.
* **One clock.**  Timestamps come from ``redis.call('TIME')`` inside the
  script, so clock skew between workers does not matter.
* **Cluster-safe.**  Both keys of a user share a ``{hash tag}``.
* **Bounded memory.**  Entries older than the window are removed on every
  call and the keys expire after one idle window.

``algorithm="fixed"`` keeps the pre-0.4.3 fixed one-minute window (cheaper:
one counter per user, but bursts of up to 2x the limit across a minute
boundary).

Example::

    from ractogateway.redis import RedisRateLimiter, RateLimitConfig

    limiter = RedisRateLimiter(
        url="redis://localhost:6379/0",
        config=RateLimitConfig(max_tokens_per_minute=5_000),
    )

    if not limiter.check_and_consume(user_id="user_42", tokens=estimated_tokens):
        raise RuntimeError("Rate limit exceeded — try again shortly.")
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


#: Fixed window.  KEYS[1] = window key; ARGV = tokens, limit, ttl seconds.
#: Returns 1 when consumed, 0 when the request would exceed the limit.
_FIXED_LUA = """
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

#: Sliding-window log.
#: KEYS[1] = sorted set of "<seq>:<tokens>" members scored by time (ms),
#: KEYS[2] = sequence counter (unique members for identical timestamps).
#: ARGV = tokens, limit, window ms, mode ("consume" | "peek").
#: Returns {admitted (1/0), tokens used in the window after this call}.
_SLIDING_LUA = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local tokens = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local window = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - window)
local used = 0
for _, member in ipairs(redis.call('ZRANGE', KEYS[1], 0, -1)) do
  used = used + tonumber(string.match(member, ':(%d+)$'))
end
if ARGV[4] == 'peek' then
  return {1, used}
end
if used + tokens > limit then
  return {0, used}
end
local seq = redis.call('INCR', KEYS[2])
redis.call('ZADD', KEYS[1], now, seq .. ':' .. tokens)
redis.call('PEXPIRE', KEYS[1], window)
redis.call('PEXPIRE', KEYS[2], window)
return {1, used + tokens}
"""


def _first(result: Any) -> int:
    """Admitted flag from either script (an int, or a ``[flag, used]`` reply)."""
    if isinstance(result, (list, tuple)):
        return int(result[0])
    return int(result)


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
        budget, window, algorithm and key namespace.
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

    @property
    def config(self) -> RateLimitConfig:
        """The active configuration."""
        return self._config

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

    @property
    def _sliding(self) -> bool:
        return self._config.algorithm == "sliding"

    def _window_ms(self) -> int:
        return int(self._config.window_seconds * 1000)

    def _current_key(self, user_id: str) -> str:
        """Redis key for the current fixed window (``algorithm="fixed"``)."""
        window = max(int(self._config.window_seconds), 1)
        bucket = int(time.time()) // window
        return f"{self._config.key_prefix}:{user_id}:{bucket}"

    def _sliding_keys(self, user_id: str) -> list[str]:
        """Sorted-set and sequence keys; the hash tag keeps them on one cluster slot."""
        base = f"{self._config.key_prefix}:{{{user_id}}}:sw"
        return [base, f"{base}:seq"]

    def _run(self, keys: list[str], args: list[Any]) -> Any:
        cli = self._client()
        if self._script is None:
            self._script = cli.register_script(_SLIDING_LUA if self._sliding else _FIXED_LUA)
        return self._script(keys=keys, args=args)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_and_consume(self, user_id: str, tokens: int = 1) -> bool:
        """Atomically consume *tokens* from *user_id*'s budget for the window.

        Returns ``True`` when the tokens were consumed, or ``False`` (nothing
        consumed) when they would push the window past the limit.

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
        limit = int(self._config.max_tokens_per_minute)
        if self._sliding:
            result = self._run(
                self._sliding_keys(user_id), [int(tokens), limit, self._window_ms(), "consume"]
            )
        else:
            result = self._run(
                [self._current_key(user_id)],
                [int(tokens), limit, max(int(self._config.window_seconds), 1)],
            )
        return bool(_first(result))

    def get_remaining(self, user_id: str) -> int:
        """Tokens still available to *user_id* in the window right now."""
        limit = self._config.max_tokens_per_minute
        if self._sliding:
            result = self._run(self._sliding_keys(user_id), [0, limit, self._window_ms(), "peek"])
            used = int(result[1]) if isinstance(result, (list, tuple)) else 0
        else:
            raw = self._client().get(self._current_key(user_id))
            used = int(raw) if raw is not None else 0
        return max(0, limit - used)

    def reset(self, user_id: str) -> None:
        """Delete every rate-limit key for *user_id* (admin / testing use)."""
        cli = self._client()
        if self._sliding:
            cli.delete(*self._sliding_keys(user_id))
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
            f"algorithm={self._config.algorithm!r}, prefix={self._config.key_prefix!r})"
        )

"""RedisExactCache, RedisChatMemory and TokenTruncator against an in-memory fake Redis."""

from __future__ import annotations

import fnmatch
from typing import Any

import pytest

from ractogateway._models.chat import ChatConfig, Message, MessageRole
from ractogateway.adapters.base import LLMResponse


class FakeRedis:
    """The subset of redis-py used by ractogateway.redis (strings, lists, scan)."""

    def __init__(self) -> None:
        self.kv: dict[Any, Any] = {}
        self.ttl: dict[Any, int] = {}

    @staticmethod
    def _k(key: Any) -> str:
        return key.decode() if isinstance(key, bytes) else str(key)

    def get(self, key: Any) -> Any:
        return self.kv.get(self._k(key))

    def set(self, key: Any, value: Any, ex: int | None = None) -> None:
        self.kv[self._k(key)] = value.encode() if isinstance(value, str) else value
        if ex is not None:
            self.ttl[self._k(key)] = ex

    def delete(self, *keys: Any) -> int:
        n = 0
        for key in keys:
            n += self.kv.pop(self._k(key), None) is not None
        return n

    def scan(self, cursor: int, match: Any = None, count: int = 100) -> tuple[int, list[str]]:
        pattern = self._k(match) if match is not None else "*"
        return 0, [k for k in self.kv if fnmatch.fnmatch(k, pattern)]

    def rpush(self, key: str, value: str) -> None:
        self.kv.setdefault(key, []).append(value)

    def ltrim(self, key: str, start: int, end: int) -> None:
        items = self.kv.get(key, [])
        end = len(items) + end + 1 if end < 0 else end + 1
        start = max(len(items) + start, 0) if start < 0 else start
        self.kv[key] = items[start:end]

    def expire(self, key: str, seconds: int) -> None:
        self.ttl[key] = seconds

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        items = self.kv.get(key, [])
        return items[start:] if end == -1 else items[start : end + 1]

    def llen(self, key: str) -> int:
        return len(self.kv.get(key, []))

    def pipeline(self, transaction: bool = True) -> FakePipe:
        return FakePipe(self)


class FakePipe:
    def __init__(self, redis: FakeRedis) -> None:
        self.redis = redis
        self.ops: list[tuple[str, tuple[Any, ...]]] = []

    def __enter__(self) -> FakePipe:
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        def queue(*args: Any) -> None:
            self.ops.append((name, args))

        return queue

    def execute(self) -> list[Any]:
        return [getattr(self.redis, name)(*args) for name, args in self.ops]


class TestRedisExactCache:
    def test_roundtrip_ttl_copy_and_stats(self) -> None:
        from ractogateway.redis import RedisExactCache

        fake = FakeRedis()
        cache = RedisExactCache(client=fake, ttl_seconds=60, key_prefix="t")
        assert cache.get_key("k") is None
        cache.put_key("k", LLMResponse(content="hello", cost_usd=0.2, raw=object()))
        hit = cache.get_key("k")
        assert hit is not None and hit.content == "hello"
        assert hit.cache_hit and hit.cost_usd == 0.0 and hit.provider_calls == 0
        assert fake.ttl["t:k"] == 60
        assert cache.stats.hits == 1 and cache.stats.misses == 1 and len(cache) == 1
        assert cache.invalidate_key("k") and cache.get_key("k") is None

    def test_legacy_positional_api_and_clear(self) -> None:
        from ractogateway.redis import RedisExactCache

        cache = RedisExactCache(client=FakeRedis())
        cache.put("q", "sys", "gpt-4o", 0.0, 100, LLMResponse(content="a"))
        hit = cache.get("q", "sys", "gpt-4o", 0.0, 100)
        assert hit is not None and hit.content == "a"
        assert cache.get("q", "sys", "gpt-4o", 0.5, 100) is None
        cache.clear()
        assert len(cache) == 0 and cache.stats.hits == 0

    def test_client_built_once_from_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import ractogateway.redis.exact_cache as mod

        built: list[str] = []

        class Lib:
            @staticmethod
            def from_url(url: str, decode_responses: bool = False) -> FakeRedis:
                built.append(url)
                return FakeRedis()

        monkeypatch.setattr(mod, "_require_redis", lambda: Lib)
        cache = mod.RedisExactCache(url="redis://x/0")
        for _ in range(3):
            cache.get_key("k")
        assert built == ["redis://x/0"]


class TestRedisChatMemory:
    def test_append_trim_history_and_clear(self) -> None:
        from ractogateway.redis import ChatMemoryConfig, RedisChatMemory

        fake = FakeRedis()
        mem = RedisChatMemory(client=fake, config=ChatMemoryConfig(max_turns=2, ttl_seconds=30))
        for i in range(6):
            mem.append("c1", "user" if i % 2 == 0 else "assistant", f"m{i}")
        history = mem.get_history("c1")
        assert [h["content"] for h in history] == ["m2", "m3", "m4", "m5"]
        assert mem.count("c1") == 4
        assert 30 in fake.ttl.values()
        fake.kv[mem._key("c1")].append("{not json")
        assert len(mem.get_history("c1")) == 4  # corrupt entry skipped
        mem.clear("c1")
        assert mem.get_history("c1") == [] and mem.count("c1") == 0


class TestTokenTruncator:
    def _history(self, n: int) -> list[Message]:
        return [
            Message(
                role=MessageRole.USER if i % 2 == 0 else MessageRole.ASSISTANT,
                content=f"m{i} " * 50,
            )
            for i in range(n)
        ]

    def test_fits_returns_same_object(self) -> None:
        from ractogateway.truncation import TokenTruncator, TruncationConfig

        cfg = ChatConfig(user_message="hi", history=self._history(3))
        assert (
            TokenTruncator(TruncationConfig(max_context_tokens=100_000)).truncate(cfg, "x") is cfg
        )

    def test_drops_middle_keeps_anchors(self) -> None:
        from ractogateway.truncation import TokenTruncator, TruncationConfig

        history = self._history(20)
        cfg = ChatConfig(user_message="latest question", history=history)
        truncator = TokenTruncator(
            TruncationConfig(
                max_context_tokens=400, safety_margin=0, keep_first_n=2, keep_last_n=2
            )
        )
        out = truncator.truncate(cfg, "gpt-4o")
        assert out.user_message == "latest question"
        assert out.history[:2] == history[:2] and out.history[-2:] == history[-2:]
        assert len(out.history) < len(history)
        total = sum(truncator.estimate_tokens(m.content) for m in out.history)
        assert total + truncator.estimate_tokens(out.user_message) <= 400

    def test_model_limit_lookup(self) -> None:
        from ractogateway.truncation import TruncationConfig

        assert TruncationConfig().resolve_limit("gpt-4o") > 8192
        assert TruncationConfig().resolve_limit("totally-unknown-model") == 8192

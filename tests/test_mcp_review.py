"""Regressions for the MCP review: key scoping, lost connections, masking, quotas, slots."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from ractogateway import ToolRegistry
from ractogateway.mcp import MCPServerSettings
from ractogateway.mcp._models import MCPToolResult
from ractogateway.mcp._runtime import IDEMPOTENCY_META_KEY, ServerRuntime
from ractogateway.mcp.session import _connection_lost


class _Request:
    def __init__(self, host: str, session: str | None) -> None:
        self.scope: dict[str, Any] = {}
        self.client = SimpleNamespace(host=host)
        self.headers = {"mcp-session-id": session} if session else {}
        self.query_params: dict[str, str] = {}


def _raw(host: str = "10.0.0.1", session: str | None = "s1", key: str | None = None) -> Any:
    return SimpleNamespace(
        request=_Request(host, session),
        session=SimpleNamespace(client_params=None),
        meta={IDEMPOTENCY_META_KEY: key} if key else {},
        request_id=None,
        protocol_version="2025-06-18",
    )


def _counter() -> tuple[ToolRegistry, list[int]]:
    registry = ToolRegistry()
    runs: list[int] = []

    def charge() -> str:
        """Charge once."""
        runs.append(1)
        return f"count={len(runs)}"

    registry.register(charge)
    return registry, runs


def _runtime(transport: str = "streamable-http", **settings: Any) -> ServerRuntime:
    return ServerRuntime(MCPServerSettings(**settings), transport)


async def test_anonymous_keys_are_not_shared_between_clients() -> None:
    registry, _ = _counter()
    runtime = _runtime()

    async def call(**raw: Any) -> str:
        return (await runtime.call_tool(_raw(key="k", **raw), registry, "charge", {})).content

    assert await call(host="10.0.0.1", session="a") == "count=1"
    assert await call(host="10.0.0.2", session="b") == "count=2"
    # The same client retrying after a reconnect (new session) is still recognised.
    assert await call(host="10.0.0.1", session="c") == "count=1"


async def test_duplicates_do_not_use_up_the_rate_limit() -> None:
    registry, runs = _counter()
    runtime = _runtime(rate_limit_per_minute=2)
    for _ in range(5):
        result = await runtime.call_tool(_raw(key="k"), registry, "charge", {})
        assert result.content == "count=1"
    assert (await runtime.call_tool(_raw(), registry, "charge", {})).content == "count=2"
    refused = await runtime.call_tool(_raw(), registry, "charge", {})
    assert refused.is_error and "Rate limit" in refused.content
    assert len(runs) == 2


@pytest.mark.parametrize("transport", ["stdio", "sse", "streamable-http"])
async def test_errors_are_masked_over_http_and_never_logged_in_full(
    transport: str, caplog: pytest.LogCaptureFixture
) -> None:
    registry = ToolRegistry()

    def boom() -> str:
        """Fail."""
        raise ValueError("password=hunter2")

    registry.register(boom)
    with caplog.at_level(logging.INFO, logger="ractogateway.mcp.server"):
        result = await _runtime(transport).call_tool(_raw(), registry, "boom", {})
        shown = await _runtime(transport, mask_errors=False).call_tool(
            _raw(), registry, "boom", {}
        )
    assert ("hunter2" in result.content) is (transport == "stdio")
    assert "hunter2" in shown.content  # an explicit choice wins
    assert "ValueError" in caplog.text and "hunter2" not in caplog.text


async def test_timed_out_threads_keep_their_concurrency_slot() -> None:
    registry = ToolRegistry()
    release = threading.Event()
    running = [0, 0]  # now, peak
    lock = threading.Lock()

    def slow() -> str:
        """Block until released."""
        with lock:
            running[0] += 1
            running[1] = max(running)
        release.wait(10)
        with lock:
            running[0] -= 1
        return "done"

    registry.register(slow)
    runtime = _runtime(max_concurrency=2, tool_timeout=0.1)
    started = time.monotonic()
    results = await asyncio.gather(
        *(runtime.call_tool(_raw(), registry, "slow", {}) for _ in range(6))
    )
    assert time.monotonic() - started < 5  # waiting for a slot is bounded too
    assert all(r.is_error for r in results)
    assert running[1] == 2
    release.set()
    for _ in range(100):
        await asyncio.sleep(0.02)
        if running[0] == 0:
            break
    result = await runtime.call_tool(_raw(), registry, "slow", {})
    assert result.content == "done"  # the slots came back


@pytest.mark.parametrize("limit", [10, 50, 200])
async def test_truncated_output_stays_within_the_limit(limit: int) -> None:
    registry = ToolRegistry()

    def long() -> str:
        """Return a lot."""
        return "x" * 5000

    registry.register(long)
    result: MCPToolResult = await _runtime(max_output_chars=limit).call_tool(
        _raw(), registry, "long", {}
    )
    assert len(result.content) == limit
    assert ("truncated" in result.content) is (limit >= 50)


def test_only_connection_errors_reset_the_session() -> None:
    lost = [
        ConnectionError("x"),
        BrokenPipeError(),
        EOFError(),
        type("ClosedResourceError", (Exception,), {})(),
    ]
    kept = [
        TypeError("x"),
        ValueError("bad json"),
        RuntimeError("x"),
        KeyError("x"),
        TimeoutError(),
        None,
    ]
    assert [_connection_lost(e) for e in lost] == [True] * len(lost)
    assert [_connection_lost(e) for e in kept] == [False] * len(kept)

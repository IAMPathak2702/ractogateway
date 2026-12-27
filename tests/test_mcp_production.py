"""Sessions, users, run-once calls, resources / prompts and limits over real transports."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("mcp")
pytest.importorskip("starlette")
uvicorn = pytest.importorskip("uvicorn")

from ractogateway import ToolRegistry
from ractogateway.mcp import (
    MCPClientConfig,
    MCPContext,
    MCPMultiClient,
    MCPServerSettings,
    MCPSession,
    RactoMCPClient,
    RactoMCPServer,
)
from ractogateway.tools import tool

PATHS = {"sse": "/sse", "streamable-http": "/mcp"}


@contextlib.contextmanager
def serve(
    server: RactoMCPServer, transport: Any = "streamable-http", port: int = 0, **options: Any
) -> Iterator[int]:
    app = server.get_asgi_app(transport, **options)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        runner = uvicorn.Server(
            uvicorn.Config(app, log_level="critical", timeout_graceful_shutdown=1)
        )
        thread = threading.Thread(target=runner.run, args=([sock],), daemon=True)
        thread.start()
        deadline = time.monotonic() + 15
        while not runner.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert runner.started
        try:
            yield sock.getsockname()[1]
        finally:
            runner.should_exit = True
            thread.join(10)


def config(port: int, transport: Any = "streamable-http", token: str = "") -> MCPClientConfig:
    return MCPClientConfig(
        transport=transport,
        url=f"http://127.0.0.1:{port}{PATHS[transport]}",
        headers={"Authorization": f"Bearer {token}"} if token else {},
        timeout=20,
    )


def shop(runs: list[str] | None = None, **settings: Any) -> RactoMCPServer:
    server = RactoMCPServer("shop", settings=MCPServerSettings(**settings))
    log = runs if runs is not None else []

    @server.tool
    def visit(ctx: MCPContext) -> dict[str, Any]:
        """Say what the server remembers."""
        ctx.state["seen"] = ctx.state.get("seen", 0) + 1
        ctx.user_state["total"] = ctx.user_state.get("total", 0) + 1
        return {
            "user": ctx.user,
            "call": ctx.call_number,
            "user_call": ctx.user_call_number,
            "session_seen": ctx.state["seen"],
            "client": ctx.client_name,
            "session": ctx.session_id,
        }

    @server.tool(annotations={"destructiveHint": True})
    def charge(order: str, delay: float = 0.0) -> str:
        """Charge an order."""
        time.sleep(delay)
        log.append(order)
        return f"charged {order} #{len(log)}"

    @server.tool
    async def flaky() -> str:
        """Fail the first time."""
        log.append("flaky")
        if log.count("flaky") == 1:
            raise RuntimeError("secret detail")
        return "ok"

    return server


async def _visit(client: Any) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((await client.call_tool("visit")).content)
    return result


# ---------------------------------------------------------------- memory


@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
async def test_session_is_remembered_and_isolated(transport: str) -> None:
    with serve(shop(), transport) as port:
        cfg = config(port, transport)
        async with RactoMCPClient(cfg) as client:
            first, second = await _visit(client), await _visit(client)
        async with RactoMCPClient(cfg) as other:
            stranger = await _visit(other)
    assert (first["call"], second["call"]) == (1, 2)
    assert second["session_seen"] == 2
    assert first["session"] == second["session"] and first["client"]
    assert stranger["call"] == 1 and stranger["session"] != first["session"]


async def test_users_are_remembered_across_sessions() -> None:
    with serve(shop(), auth_tokens={"tok-a": "alice", "tok-b": "bob"}) as port:
        seen = []
        for token in ("tok-a", "tok-a", "tok-b"):
            async with RactoMCPClient(config(port, token=token)) as client:
                seen.append(await _visit(client))
        with pytest.raises(ConnectionError):
            async with RactoMCPClient(config(port, token="nope")):  # noqa: S106
                pass
    assert [(s["user"], s["call"], s["user_call"]) for s in seen] == [
        ("alice", 1, 1),
        ("alice", 1, 2),  # new session, same user
        ("bob", 1, 1),
    ]


async def test_token_verifier() -> None:
    async def verify(token: str) -> str | None:
        return token.removeprefix("jwt-") if token.startswith("jwt-") else None

    with serve(shop(), token_verifier=verify) as port:
        async with RactoMCPClient(config(port, token="jwt-carol")) as client:  # noqa: S106
            assert (await _visit(client))["user"] == "carol"
        with pytest.raises(ConnectionError):
            async with RactoMCPClient(config(port, token="other")):  # noqa: S106
                pass


async def test_persistent_session_registry_and_multi() -> None:
    with serve(shop()) as port:
        cfg = config(port)

        def use(target: Any) -> list[int]:
            with MCPSession(target) as session:
                visit = session.to_registry().get_callable("visit")
                assert visit is not None
                return [json.loads(visit())["call"] for _ in range(3)]

        assert await asyncio.to_thread(use, cfg) == [1, 2, 3]
        assert await asyncio.to_thread(use, [cfg]) == [1, 2, 3]
        async with MCPMultiClient([cfg]) as multi:
            assert (await multi.call_tool("charge", {"order": "x"}, idempotency_key="k")).content


def test_persistent_session_reconnects_after_restart() -> None:
    first = serve(shop())
    port = first.__enter__()
    session = MCPSession(config(port)).__enter__()
    try:
        assert not session.call_tool("visit").is_error
        first.__exit__(None, None, None)
        with pytest.raises(Exception):  # noqa: B017 - type depends on SDK and timing
            session.call_tool("visit")
        with serve(shop(), port=port):
            assert json.loads(session.call_tool("visit").content)["call"] == 1
    finally:
        session.close()
    with pytest.raises(RuntimeError, match="not open"):
        session.call_tool("visit")


def test_persistent_session_connection_error() -> None:
    with pytest.raises(ConnectionError), MCPSession(config(9)):
        pass


# -------------------------------------------------------------- run once


class _Raw:
    """Minimal JSON-RPC client, to control ids and headers exactly."""

    def __init__(self, port: int, token: str = "") -> None:
        self.url = f"http://127.0.0.1:{port}/mcp"
        self.headers = {
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
        }
        if token:
            self.headers["authorization"] = f"Bearer {token}"
        params = {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "raw", "version": "1"},
        }
        headers, _ = self.post({"id": 1, "method": "initialize", "params": params})
        if headers["mcp-session-id"]:
            self.headers["mcp-session-id"] = headers["mcp-session-id"]
        self.headers["mcp-protocol-version"] = "2025-06-18"
        self.post({"method": "notifications/initialized"})

    def post(self, body: dict[str, Any]) -> tuple[Any, str]:
        data = json.dumps({"jsonrpc": "2.0", **body}).encode()
        request = urllib.request.Request(self.url, data, self.headers)  # noqa: S310
        with urllib.request.urlopen(request, timeout=15) as reply:  # noqa: S310
            return reply.headers, reply.read().decode()

    def call(self, request_id: int, name: str, **arguments: Any) -> dict[str, Any]:
        params = {"name": name, "arguments": arguments}
        _, text = self.post({"id": request_id, "method": "tools/call", "params": params})
        line = next(ln for ln in text.splitlines() if ln.startswith("data: {"))
        result: dict[str, Any] = json.loads(line[6:])["result"]
        return result


def test_resent_request_runs_once() -> None:
    runs: list[str] = []
    with serve(shop(runs)) as port:
        raw = _Raw(port)
        replies = [raw.call(7, "charge", order="A") for _ in range(2)]
        assert replies[0] == replies[1] and runs == ["A"]
        raw.call(8, "charge", order="A")  # a new request is a new charge
        assert runs == ["A", "A"]
        _Raw(port).call(7, "charge", order="B")  # ids are per session
        assert runs == ["A", "A", "B"]
        assert raw.call(9, "flaky")["isError"]  # failures are not remembered
        assert not raw.call(9, "flaky")["isError"]


async def test_idempotency_key_survives_timeout_and_reconnect() -> None:
    runs: list[str] = []
    args = {"order": "A", "delay": 0.8}
    with serve(shop(runs)) as port:
        with pytest.raises((asyncio.TimeoutError, ConnectionError)):
            async with RactoMCPClient(config(port)) as client:
                await asyncio.wait_for(client.call_tool("charge", args, idempotency_key="k"), 0.3)
        async with RactoMCPClient(config(port)) as client:  # retry on a new connection
            retry = await client.call_tool("charge", args, idempotency_key="k")
            assert retry.content == "charged A #1"
            clash = await client.call_tool("charge", {"order": "B"}, idempotency_key="k")
            assert clash.is_error and "different call" in clash.content
    assert runs == ["A"]


async def test_idempotency_keys_are_private_to_a_user() -> None:
    runs: list[str] = []
    with serve(shop(runs), auth_tokens={"a": "alice", "b": "bob"}) as port:
        for token in ("a", "b", "a"):
            async with RactoMCPClient(config(port, token=token)) as client:
                await client.call_tool("charge", {"order": token}, idempotency_key="same")
    assert runs == ["a", "b"]


def test_stolen_session_id_is_refused() -> None:
    with serve(shop(), auth_tokens={"a": "alice", "b": "bob"}) as port:
        alice, bob = _Raw(port, "a"), _Raw(port, "b")
        alice.call(2, "visit")
        bob.headers["mcp-session-id"] = alice.headers["mcp-session-id"]
        reply = bob.call(3, "visit")
    assert reply["isError"] and "another user" in reply["content"][0]["text"]


# ---------------------------------------------------------------- limits


async def test_limits() -> None:
    server = shop(rate_limit_per_minute=4, tool_timeout=0.3, max_output_chars=5, mask_errors=True)
    with serve(server) as port:
        async with RactoMCPClient(config(port)) as client:
            slow = await client.call_tool("charge", {"order": "A", "delay": 1.0})
            assert slow.is_error and "timed out" in slow.content
            masked = await client.call_tool("flaky")
            assert masked.is_error and "secret" not in masked.content
            assert "truncated" in (await client.call_tool("charge", {"order": "long"})).content
            await client.call_tool("flaky")
            limited = await client.call_tool("flaky")
            assert limited.is_error and "Rate limit" in limited.content


async def test_max_concurrency() -> None:
    active, peak = 0, 0
    server = RactoMCPServer("s", settings=MCPServerSettings(max_concurrency=2))

    @server.tool
    async def work() -> str:
        """Work."""
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return "ok"

    with serve(server) as port:
        async with RactoMCPClient(config(port)) as client:
            await asyncio.gather(*(client.call_tool("work") for _ in range(6)))
    assert peak == 2


def test_stateless_mode_ignores_client_session_ids() -> None:
    with serve(shop(stateless=True)) as port:
        raw = _Raw(port)
        raw.headers["mcp-session-id"] = "made-up"
        replies = [json.loads(raw.call(i, "visit")["content"][0]["text"]) for i in (2, 3)]
    assert [(r["session"], r["call"]) for r in replies] == [(None, 1), (None, 1)]


def test_health_needs_no_token_but_mcp_does() -> None:
    with serve(shop(), auth_token="t", allowed_hosts=["x"]) as port:  # noqa: S106
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as reply:  # noqa: S310
            assert json.loads(reply.read()) == {"status": "ok"}
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/mcp", timeout=5)  # noqa: S310


def test_empty_user_token_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        shop().get_asgi_app("sse", auth_tokens={"": "alice"})


# --------------------------------------------- resources, prompts, decorators


async def test_resources_and_prompts() -> None:
    server = RactoMCPServer("content")

    @server.resource("config://app", mime_type="application/json")
    def app_config() -> dict[str, int]:
        """App config."""
        return {"v": 1}

    @server.resource("orders://{order_id}/pdf", mime_type="application/pdf")
    def pdf(order_id: int, ctx: MCPContext) -> bytes:
        """Order PDF."""
        assert ctx.transport == "streamable-http"
        return b"%PDF" + bytes([order_id, 255])

    @server.resource("files://{name}")
    def file(name: str) -> str:
        """File."""
        return name

    @server.prompt
    def review(code: str, style: str = "short") -> list[dict[str, str]]:
        """Review code."""
        return [
            {"role": "user", "content": f"Review {code} ({style})"},
            {"role": "assistant", "content": "Sure."},
        ]

    with serve(server) as port:
        async with RactoMCPClient(config(port)) as client:
            assert set(await client.list_resources()) == {
                "config://app",
                "orders://{order_id}/pdf",
                "files://{name}",
            }
            assert await client.read_resource("config://app") == '{"v":1}'
            assert await client.read_resource("orders://7/pdf") == b"%PDF\x07\xff"
            assert await client.read_resource("files://a%20b") == "a b"
            for bad in ("files://%2e%2e%2fetc", "orders://x/pdf", "nope://x"):
                with pytest.raises(Exception, match=r"not found|Invalid arguments"):
                    await client.read_resource(bad)
            assert await client.list_prompts() == {"review": "Review code."}
            messages = await client.get_prompt("review", {"code": "x=1"})
            assert [(m.role.value, m.content) for m in messages] == [
                ("user", "Review x=1 (short)"),
                ("assistant", "Sure."),
            ]
            with pytest.raises(Exception, match="Unknown prompt"):
                await client.get_prompt("nope")


def test_context_parameter_is_hidden_everywhere() -> None:
    @tool(name="renamed", description="Custom")
    async def decorated(x: int, ctx: MCPContext) -> int:
        return x

    registry = ToolRegistry()
    registry.register(decorated)
    direct = RactoMCPServer("s")
    direct.add_tool(decorated)
    for server in (RactoMCPServer.from_registry(registry), direct):
        schema = server._schemas["renamed"]
        assert schema.description == "Custom"
        assert list(schema.to_json_schema()["properties"]) == ["x"]


def test_resource_arguments_must_match_uri() -> None:
    with pytest.raises(ValueError, match="takes"):

        @RactoMCPServer("s").resource("a://{x}")
        def wrong(y: str) -> str:
            return y


async def test_progress() -> None:
    server = RactoMCPServer("p")

    @server.tool
    async def steps(ctx: MCPContext) -> str:
        """Report progress."""
        await ctx.report_progress(1, 2, "half")
        return "done"

    updates: list[tuple[float, float | None, str | None]] = []

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        updates.append((progress, total, message))

    with serve(server) as port:
        async with RactoMCPClient(config(port)) as client:
            assert (await client.call_tool("steps")).content == "done"  # not requested: no-op
            await client._require_session().call_tool("steps", {}, progress_callback=on_progress)
            await asyncio.sleep(0.1)
    assert updates == [(1, 2, "half")]

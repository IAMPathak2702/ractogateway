"""End-to-end MCP tests: real servers, real transports, no mocks of the ``mcp`` SDK.

Run against both supported SDK majors (1.x and 2.x).
"""

from __future__ import annotations

import asyncio
import functools
import json
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

pytest.importorskip("mcp")

from ractogateway import ChatConfig, ToolRegistry
from ractogateway.adapters.base import FinishReason, LLMResponse, ToolCallResult
from ractogateway.mcp import (
    MCPAgent,
    MCPClientConfig,
    MCPMultiClient,
    MCPToolError,
    MCPToolResult,
    RactoMCPClient,
    RactoMCPServer,
)
from ractogateway.mcp.client import _mcp_tool_to_schema
from ractogateway.mcp.server import _dispatch
from ractogateway.tools import tool

SERVER = '''
import os, subprocess, sys, time
from typing import Optional
from pydantic import BaseModel
from ractogateway import ToolRegistry
from ractogateway.mcp import RactoMCPServer

r = ToolRegistry()

class Point(BaseModel):
    x: int
    title: str = "t"

@r.register
def add(a: int, b: int = 1) -> int:
    """Add."""
    return a + b

@r.register
def optional(q: Optional[str] = None) -> str:
    """Optional."""
    return repr(q)

@r.register
def point(p: Point, tags: list[str]) -> str:
    """Point."""
    return f"{type(p).__name__} {p.x} {tags}"

@r.register
def info() -> dict:
    """Info."""
    return {"ok": True, "n": None, "u": "\\u00e9"}

@r.register
def noisy() -> str:
    """Write to stdout from Python and from a child process."""
    print("not json-rpc")
    subprocess.run([sys.executable, "-c", "print('child noise')"], check=True)
    return "clean"

@r.register
def boom() -> str:
    """Raise."""
    raise RuntimeError("kaput")

@r.register
def env(key: str) -> str:
    """Env."""
    return str(os.environ.get(key))

RactoMCPServer.from_registry(r, name="srv", version="9.9.9", description="help text").run()
'''


@pytest.fixture(scope="module")
def stdio_config(tmp_path_factory: pytest.TempPathFactory) -> MCPClientConfig:
    path = tmp_path_factory.mktemp("mcp") / "server.py"
    path.write_text(SERVER, encoding="utf-8")
    return MCPClientConfig(transport="stdio", command=sys.executable, args=[str(path)], timeout=60)


# ------------------------------------------------------------------ stdio


async def test_stdio_tool_calls(
    stdio_config: MCPClientConfig,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("RACTO_TEST_SECRET", "s3cret")
    async with RactoMCPClient(stdio_config) as client:
        assert (await client.call_tool("add", {"a": 2})).content == "3"
        assert (await client.call_tool("optional", {"q": None})).content == "None"
        nested = await client.call_tool("point", {"p": {"x": 1}, "tags": ["a"]})
        assert nested.content == "Point 1 ['a']"
        assert (await client.call_tool("info")).content == '{"ok":true,"n":null,"u":"é"}'

        assert (await client.call_tool("noisy")).content == "clean"
        assert "Failed to parse JSONRPC" not in caplog.text

        boom = await client.call_tool("boom")
        assert boom.is_error and boom.content == "RuntimeError: kaput"
        bad = await client.call_tool("add", {"a": "zz"})
        assert bad.is_error and "Invalid arguments" in bad.content
        missing = await client.call_tool("nope")
        assert missing.is_error and "Unknown tool" in missing.content

        # Secrets in our environment are not handed to third-party servers.
        assert (await client.call_tool("env", {"key": "RACTO_TEST_SECRET"})).content == "None"

        with pytest.raises(RuntimeError, match="already connected"):
            await client._connect()

        point = next(t for t in await client.list_tools() if t.name == "point")
    props = point.to_json_schema()["properties"]
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}
    # A nested field that happens to be called "title" is not dropped.
    assert set(props["p"]["properties"]) == {"x", "title"}


def test_stdio_stdout_carries_only_json(stdio_config: MCPClientConfig) -> None:
    """What a tool prints must not reach the client, not even at shutdown."""

    def line(method: str, params: dict[str, Any], **extra: Any) -> bytes:
        message = {"jsonrpc": "2.0", "method": method, "params": params, **extra}
        return json.dumps(message).encode() + b"\n"

    client = {"name": "raw", "version": "1"}
    hello = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": client}
    with subprocess.Popen(  # noqa: S603 - our own test server
        [sys.executable, *stdio_config.args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as server:
        assert server.stdin and server.stdout
        server.stdin.write(line("initialize", hello, id=1))
        server.stdin.flush()
        assert json.loads(server.stdout.readline())["id"] == 1
        server.stdin.write(line("notifications/initialized", {}))
        server.stdin.write(line("tools/call", {"name": "noisy", "arguments": {}}, id=2))
        server.stdin.flush()
        assert json.loads(server.stdout.readline())["id"] == 2
        rest, errors = server.communicate(timeout=30)  # closes stdin: the server stops
    assert rest == b""
    assert b"not json-rpc" in errors and b"child noise" in errors


class _Kit:
    """Requests two tools on the first turn, then answers."""

    def __init__(self) -> None:
        self.configs: list[ChatConfig] = []

    def chat(self, config: ChatConfig) -> LLMResponse:
        self.configs.append(config)
        if len(self.configs) == 1:
            return LLMResponse(
                finish_reason=FinishReason.TOOL_CALL,
                tool_calls=[
                    ToolCallResult(name="add", arguments={"a": 2, "b": 3}),
                    ToolCallResult(name="boom", arguments={}),
                ],
                usage={"total_tokens": 10},
            )
        return LLMResponse(content="5", usage={"total_tokens": 7})

    async def achat(self, config: ChatConfig) -> LLMResponse:
        return self.chat(config)


def _check_agent_run(kit: _Kit, response: LLMResponse) -> None:
    assert response.content == "5"
    assert response.usage["total_tokens"] == 17
    follow_up = kit.configs[1]
    assert follow_up.history[0].content == "What is 2+3?"  # the question is not lost
    assert all(m.content for m in follow_up.history)  # providers reject empty messages
    assert "add(a=2, b=3) -> 5" in follow_up.user_message
    assert "kaput" in follow_up.user_message
    assert "<tool_results>" in follow_up.user_message


async def test_agent_arun_with_remote_registry(stdio_config: MCPClientConfig) -> None:
    async with RactoMCPClient(stdio_config) as client:
        registry = await client.to_registry()
    kit = _Kit()
    # The kit's own tool loop must stay off, otherwise tools would run twice.
    config = ChatConfig(user_message="What is 2+3?", auto_execute_tools=True)
    _check_agent_run(kit, await MCPAgent(kit, registry).arun(config))
    assert not kit.configs[0].auto_execute_tools


def test_agent_from_mcp_sync(stdio_config: MCPClientConfig) -> None:
    kit = _Kit()
    agent = MCPAgent.from_mcp(kit, [stdio_config])
    _check_agent_run(kit, agent.run(ChatConfig(user_message="What is 2+3?")))


def test_registry_sync_and_remote_error(stdio_config: MCPClientConfig) -> None:
    registry = RactoMCPClient(stdio_config).to_registry_sync()
    boom = registry.get_callable("boom")
    assert boom is not None
    with pytest.raises(MCPToolError, match="kaput"):
        boom()


def test_agent_rejects_tool_list() -> None:
    with pytest.raises(TypeError, match="to_registry_sync"):
        MCPAgent(_Kit(), [])  # type: ignore[arg-type]


# ------------------------------------------------------------- connection errors


async def test_failed_connection_is_clean(stdio_config: MCPClientConfig) -> None:
    missing = MCPClientConfig(transport="stdio", command="no-such-command-xyz")
    with pytest.raises(ConnectionError, match="no-such-command-xyz"):
        async with MCPMultiClient([stdio_config, missing]):
            pass
    # Nothing leaked into this task: it is still usable.
    await asyncio.sleep(0.05)
    async with MCPMultiClient([stdio_config]) as multi:
        assert (await multi.call_tool("add", {"a": 1})).content == "2"


async def test_connection_error_hides_query_string() -> None:
    cfg = MCPClientConfig(
        transport="sse",
        url="http://127.0.0.1:9/sse?key=topsecret",
        headers={"Authorization": "Bearer topsecret"},
    )
    assert "Bearer" not in repr(cfg)
    with pytest.raises(ConnectionError, match="Could not connect") as err:
        async with RactoMCPClient(cfg):
            pass
    assert "topsecret" not in str(err.value)


@pytest.mark.parametrize("outer", [True, False])
async def test_unresponsive_server_times_out(outer: bool) -> None:
    cfg = MCPClientConfig(
        transport="stdio",
        command=sys.executable,
        args=["-c", "import time; time.sleep(30)"],
        timeout=None if outer else 0.5,
    )

    async def connect() -> None:
        async with RactoMCPClient(cfg):
            pass

    with pytest.raises(asyncio.TimeoutError if outer else ConnectionError):
        await asyncio.wait_for(connect(), 0.5 if outer else 20)


# ------------------------------------------------------------------- HTTP


def _slow_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.register
    def slow() -> str:
        """Block for a while."""
        time.sleep(0.4)
        return "done"

    return registry


@pytest.fixture(params=["sse", "streamable-http"])
def http_server(request: pytest.FixtureRequest) -> Iterator[SimpleNamespace]:
    pytest.importorskip("starlette")
    uvicorn = pytest.importorskip("uvicorn")
    app = RactoMCPServer.from_registry(_slow_registry(), name="http").get_asgi_app(
        request.param,
        auth_token="tok",  # noqa: S106
    )
    errors: list[BaseException] = []

    async def recording(scope: Any, receive: Any, send: Any) -> None:
        try:
            await app(scope, receive, send)
        except Exception as exc:
            errors.append(exc)
            raise

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(recording, log_level="error", timeout_graceful_shutdown=1)
        )
        thread = threading.Thread(target=server.run, args=([sock],), daemon=True)
        thread.start()
        deadline = time.monotonic() + 15
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started
        path = "sse" if request.param == "sse" else "mcp"
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/{path}"
        yield SimpleNamespace(transport=request.param, url=url, errors=errors)
        server.should_exit = True
        thread.join(10)


async def test_http_auth_and_concurrency(http_server: SimpleNamespace) -> None:
    cfg = MCPClientConfig(
        transport=http_server.transport,
        url=http_server.url,
        headers={"Authorization": "bearer tok"},
        timeout=30,
    )
    async with RactoMCPClient(cfg) as client:
        t0 = time.monotonic()
        results = await asyncio.gather(*(client.call_tool("slow") for _ in range(4)))
        elapsed = time.monotonic() - t0
    assert [r.content for r in results] == ["done"] * 4
    assert elapsed < 1.4, "blocking tools must not run one after another"  # serial: 1.6s

    with pytest.raises(ConnectionError, match="Could not connect"):
        async with RactoMCPClient(cfg.model_copy(update={"headers": {}})):
            pass
    await asyncio.sleep(0.2)
    assert http_server.errors == []  # a client disconnect is not a server error


# ------------------------------------------------------------- unit-level cases


def _fake_tool(schema: dict[str, Any]) -> Any:
    return SimpleNamespace(name="t", description=None, inputSchema=schema)


def test_schema_conversion_keeps_third_party_schemas() -> None:
    props = {
        "nullable": {"type": ["string", "null"]},
        "union": {"anyOf": [{"type": "null"}, {"type": "integer"}]},
        "level": {"type": "integer", "enum": [1, 2]},
        "ref": {"$ref": "#/definitions/Pt"},
        "anything": True,
    }
    schema = _mcp_tool_to_schema(
        _fake_tool(
            {
                "type": "object",
                "properties": props,
                "definitions": {"Pt": {"type": "object", "properties": {"x": {"type": "number"}}}},
            }
        )
    )
    types = {p.name: p.type for p in schema.parameters}
    assert types == {
        "nullable": "string",
        "union": "integer",
        "level": "integer",
        "ref": "object",
        "anything": "string",
    }
    out = schema.to_json_schema()["properties"]
    assert out["nullable"] == props["nullable"]
    assert out["level"]["enum"] == [1, 2]
    assert out["ref"]["properties"] == {"x": {"type": "number"}}


async def test_list_tools_follows_pagination() -> None:
    pages = {None: (["a"], "p2"), "p2": (["b"], "p2")}  # p2 repeats: must not loop forever

    class Session:
        async def list_tools(self, params: Any = None) -> Any:
            names, cursor = pages[params.cursor if params else None]
            tools = [SimpleNamespace(name=n, description="", inputSchema={}) for n in names]
            return SimpleNamespace(tools=tools, nextCursor=cursor)

    client = RactoMCPClient(MCPClientConfig(transport="stdio", command="x"))
    client._session = Session()
    assert [t.name for t in await client.list_tools()] == ["a", "b"]


async def test_call_tool_non_text_content() -> None:
    from mcp.types import CallToolResult, ImageContent

    results = [
        CallToolResult(content=[ImageContent(type="image", data="AA==", mimeType="image/png")]),
        CallToolResult(content=[], structuredContent={"n": 1}),
    ]

    class Session:
        async def call_tool(self, name: str, arguments: Any) -> Any:
            return results.pop(0)

    client = RactoMCPClient(MCPClientConfig(transport="stdio", command="x"))
    client._session = Session()
    assert (await client.call_tool("img")).content == "[image: image/png]"
    structured = await client.call_tool("data")
    assert structured.content == '{"n": 1}'
    assert structured.structured_content == {"n": 1}


class _Row(BaseModel):
    n: int


async def test_dispatch_callable_kinds_and_results() -> None:
    async def double(a: int) -> int:
        return a * 2

    def failed() -> MCPToolResult:
        """Failed."""
        return MCPToolResult(content="no", is_error=True)

    def rows() -> list[_Row]:
        """Rows."""
        return [_Row(n=1)]

    registry = ToolRegistry()
    registry.register(failed)
    registry.register(rows)
    registry.register(double)
    # partials and async __call__ objects are not coroutine functions themselves
    registry._callables["double"] = lambda **kw: functools.partial(double, **kw)()
    assert (await _dispatch(registry, "double", {"a": 4})).content == "8"
    assert (await _dispatch(registry, "failed", {})).is_error
    assert (await _dispatch(registry, "rows", {})).content == '[{"n":1}]'


def test_add_tool_respects_decorator_and_does_not_rename_it() -> None:
    @tool(name="public", description="Public tool")
    def internal(x: int) -> int:
        return x

    server = RactoMCPServer("s")
    server.add_tool(internal)
    server.add_tool(internal, name="alias")
    assert server.tool_names == ["alias", "public"]
    assert server._schemas["public"].name == "public"
    assert internal._tool_schema.name == "public"  # type: ignore[attr-defined]

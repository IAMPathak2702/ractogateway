"""One regression test per bug reported against the released MCP server.

Every case runs over real HTTP with the plain ``mcp`` client underneath.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Coroutine
from datetime import date
from enum import Enum
from typing import Any

import pytest
from pydantic import BaseModel

pytest.importorskip("mcp")
pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from ractogateway.mcp import RactoMCPClient, RactoMCPServer
from ractogateway.mcp._compat import sdk_attr
from ractogateway.tools import ToolRegistry, tool
from tests.test_mcp_production import config, serve


class Color(Enum):
    RED = "red"


class Book(BaseModel):
    title: str
    pages: int = 1


def _server() -> RactoMCPServer:
    server = RactoMCPServer("bugs", version="7.8.9", description="How to use it")

    @server.tool
    def slow() -> str:
        """Block."""
        time.sleep(0.5)
        return "done"

    @server.tool
    def types(color: Color, day: date, book: Book, **extra: Any) -> dict[str, Any]:
        """Report argument types."""
        named = {"color": color, "day": day, "book": book}
        return {**{k: type(v).__name__ for k, v in named.items()}, "extra": extra}

    @server.tool
    def result() -> dict[str, Any]:
        """Return a dict."""
        return {"ok": True, "v": None}

    async def later() -> str:
        return "awaited"

    @server.tool
    def wrapper() -> Any:
        """Return a coroutine from a sync function."""
        return later()

    @server.tool
    def nullable(x: str | None, y: int | None) -> str:
        """Take null."""
        return repr((x, y))

    @server.tool
    def variadic(a: int, *args: str, **kwargs: str) -> str:
        """Take anything."""
        return repr((a, args, kwargs))

    @server.tool
    def documented(city: str, unit: str = "c") -> str:
        """Get the weather.

        Call this only for real cities.

        Args:
            city: Name of the city,
                with its country.
            unit (str): Either c or f.

        Returns:
            A sentence.
        """
        return city + unit

    @tool(name="nice_name", description="Nice")
    def ugly() -> str:
        return "ok"

    server.add_tool(ugly)
    return server


Check = Callable[[RactoMCPClient], Awaitable[None]]


def connected(check: Check) -> Callable[[], Coroutine[Any, Any, None]]:
    """Run *check* with a client (a fixture would close it from another task)."""

    async def _run() -> None:
        with serve(_server()) as port:
            async with RactoMCPClient(config(port)) as client:
                await check(client)

    _run.__name__ = check.__name__
    return _run


async def _schemas(client: RactoMCPClient) -> dict[str, Any]:
    """Tools exactly as the server sends them."""
    listed = await client._session.list_tools()  # type: ignore[union-attr]
    return {t.name: t for t in listed.tools}


async def test_01_sse_disconnect_is_not_a_server_error(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _server()
    app = server.get_asgi_app("sse")
    errors: list[Exception] = []

    async def recording(scope: Any, receive: Any, send: Any) -> None:
        try:
            await app(scope, receive, send)
        except Exception as exc:
            errors.append(exc)
            raise

    monkeypatch.setattr(server, "get_asgi_app", lambda *_, **__: recording)
    with serve(server, "sse") as port:
        async with RactoMCPClient(config(port, "sse")) as sse:
            assert (await sse.call_tool("nice_name")).content == "ok"
        await asyncio.sleep(0.3)
    assert errors == []


@connected
async def test_02_sync_tools_do_not_block(client: RactoMCPClient) -> None:
    started = time.monotonic()
    await asyncio.gather(*(client.call_tool("slow") for _ in range(4)))
    assert time.monotonic() - started < 1.6  # one after another: 2.0s


@connected
async def test_03_arguments_are_converted(client: RactoMCPClient) -> None:
    arguments = {"color": "red", "day": "2026-01-02", "book": {"title": "T"}, "more": 1}
    reply = await client.call_tool("types", arguments)
    assert json.loads(reply.content) == {
        "color": "Color",
        "day": "date",
        "book": "Book",
        "extra": {"more": 1},
    }


@connected
async def test_04_title_field_stays_in_schema(client: RactoMCPClient) -> None:
    schema = sdk_attr((await _schemas(client))["types"], "inputSchema", "input_schema")
    assert schema["properties"]["book"]["properties"]["title"] == {"type": "string"}


@connected
async def test_05_results_are_json(client: RactoMCPClient) -> None:
    assert (await client.call_tool("result")).content == '{"ok":true,"v":null}'


@connected
async def test_06_returned_coroutine_is_awaited(client: RactoMCPClient) -> None:
    assert (await client.call_tool("wrapper")).content == "awaited"


@connected
async def test_07_required_nullable_accepts_null(client: RactoMCPClient) -> None:
    schema = sdk_attr((await _schemas(client))["nullable"], "inputSchema", "input_schema")
    assert schema["required"] == ["x", "y"]
    assert schema["properties"]["x"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert (await client.call_tool("nullable", {"x": None, "y": None})).content == "(None, None)"


@connected
async def test_08_variadics_are_not_parameters(client: RactoMCPClient) -> None:
    schema = sdk_attr((await _schemas(client))["variadic"], "inputSchema", "input_schema")
    assert list(schema["properties"]) == ["a"] and schema["required"] == ["a"]
    assert (await client.call_tool("variadic", {"a": "1"})).content == "(1, (), {})"
    assert (await client.call_tool("variadic", {})).is_error


async def test_09_version_and_instructions_are_sent() -> None:
    from mcp import ClientSession

    seen: list[Any] = []
    original = ClientSession.initialize

    async def spy(self: Any) -> Any:
        seen.append(await original(self))
        return seen[-1]

    with pytest.MonkeyPatch.context() as patch, serve(_server()) as port:
        patch.setattr(ClientSession, "initialize", spy)
        async with RactoMCPClient(config(port)):
            pass
    info = sdk_attr(seen[0], "serverInfo", "server_info")
    assert (info.version, seen[0].instructions) == ("7.8.9", "How to use it")


@connected
async def test_10_decorator_name_and_description(client: RactoMCPClient) -> None:
    tools = await _schemas(client)
    assert "ugly" not in tools and tools["nice_name"].description == "Nice"


@connected
async def test_11_docstrings_are_complete(client: RactoMCPClient) -> None:
    documented = (await _schemas(client))["documented"]
    assert documented.description == (
        "Get the weather.\n\nCall this only for real cities.\n\nReturns:\n    A sentence."
    )
    properties = sdk_attr(documented, "inputSchema", "input_schema")["properties"]
    assert properties["city"]["description"] == "Name of the city, with its country."
    assert properties["unit"]["description"] == "Either c or f."


def test_docstring_styles_and_limits() -> None:
    registry = ToolRegistry()

    @registry.register
    def numpy_style(city: str) -> str:
        """Summary.

        Parameters
        ----------
        city : str
            Name of
            the city.

        Returns
        -------
        str
            A sentence.
        """
        return city

    @registry.register
    def sphinx_style(city: str) -> str:
        """Summary.

        :param str city: Name of
            the city.
        :return: A sentence.
        """
        return city

    @registry.register
    def long() -> None: ...

    long.__doc__ = "x" * 5000
    registry.register(long)
    registry.register(Book)

    numpy_schema, sphinx, long_schema, book = registry.schemas
    assert numpy_schema.parameters[0].description == "Name of the city."
    assert numpy_schema.description == "Summary.\n\nReturns\n-------\nstr\n    A sentence."
    assert sphinx.parameters[0].description == "Name of the city."
    assert sphinx.description == "Summary.\n\n:return: A sentence."
    assert len(long_schema.description) == 1024
    assert book.description == "Book"  # not BaseModel's own docstring

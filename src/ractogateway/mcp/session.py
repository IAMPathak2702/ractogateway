"""MCPSession — one long-lived MCP connection usable from sync and async code.

``RactoMCPClient(...).to_registry_sync()`` opens a new connection for every tool
call, so a server sees a new client each time and cannot remember it.  A
registry from ``MCPSession`` keeps one connection open::

    with MCPSession(config) as session:
        agent = MCPAgent(kit, session.to_registry())
        agent.run(ChatConfig(user_message="..."))
"""

from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from typing_extensions import Self

from ractogateway.mcp._models import MCPClientConfig, MCPToolError, MCPToolResult
from ractogateway.mcp.client import RactoMCPClient
from ractogateway.mcp.multi_client import MCPMultiClient
from ractogateway.tools.registry import ToolRegistry, ToolSchema

T = TypeVar("T")

# JSON-RPC codes meaning the connection or session is gone: "connection closed"
# and "session terminated" (SDK 1.x uses the positive value).
_LOST_CODES = frozenset({-32000, -32600, 32600})
# Exceptions of the SDK, anyio and httpx that mean the same (by name: all optional).
_LOST_ERRORS = frozenset(
    {
        "BrokenResourceError",
        "ClosedResourceError",
        "ConnectionClosedError",
        "EndOfStream",
        "NetworkError",
        "RemoteProtocolError",
        "SessionNotFoundError",
    }
)


def _connection_lost(exc: BaseException | None) -> bool:
    """Whether *exc* says the connection is gone.  Anything unknown keeps it open."""
    if isinstance(exc, TimeoutError):  # an OSError, but the connection still works
        return False
    if isinstance(exc, (OSError, EOFError)):
        return True
    if any(cls.__name__ in _LOST_ERRORS for cls in type(exc).__mro__):
        return True
    return getattr(getattr(exc, "error", exc), "code", None) in _LOST_CODES


class MCPSession:
    """Persistent connection to one or more MCP servers, run on a background thread.

    A lost connection is reopened on the *next* call.  The failed call itself is
    never repeated automatically, because the server may already have run it; pass
    ``idempotency_key`` to :meth:`call_tool` to make your own retry safe.

    Parameters
    ----------
    config:
        One server config, or a list to merge several servers.
    """

    def __init__(self, config: MCPClientConfig | list[MCPClientConfig]) -> None:
        self._config = config
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client: RactoMCPClient | MCPMultiClient | None = None
        self._owner: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._lock = asyncio.Lock()

    def __enter__(self) -> Self:
        if self._loop is not None:
            raise RuntimeError("MCPSession is already open.")
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="ractogateway-mcp-session", daemon=True
        )
        self._thread.start()
        connected = False
        try:
            self._run(self._connected)
            connected = True
        finally:
            if not connected:
                self.close()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the connection and stop the background thread."""
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        try:
            self._run(self._shutdown)
        finally:
            self._loop = self._thread = None
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()

    def _run(self, factory: Callable[[], Coroutine[Any, Any, T]]) -> T:
        if self._loop is None:
            raise RuntimeError("MCPSession is not open. Use 'with MCPSession(...) as session:'.")
        return asyncio.run_coroutine_threadsafe(factory(), self._loop).result()

    # -- on the background loop ------------------------------------------------

    async def _own(self, ready: asyncio.Future[RactoMCPClient | MCPMultiClient]) -> None:
        """Enter and exit the connection in one task, as the SDK's cancel scopes require."""
        client = (
            MCPMultiClient(self._config)
            if isinstance(self._config, list)
            else RactoMCPClient(self._config)
        )
        async with client:
            ready.set_result(client)
            await self._stop.wait()

    async def _connected(self) -> RactoMCPClient | MCPMultiClient:
        async with self._lock:
            if self._owner is not None and self._owner.done():
                await self._shutdown()  # the connection ended by itself
            if self._client is None:
                self._stop = asyncio.Event()
                ready: asyncio.Future[RactoMCPClient | MCPMultiClient] = (
                    asyncio.get_running_loop().create_future()
                )
                self._owner = asyncio.create_task(self._own(ready))
                pending: set[asyncio.Future[Any]] = {ready, self._owner}
                await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                if not ready.done():
                    self._owner.result()  # raises the connection error
                self._client = ready.result()
            return self._client

    async def _shutdown(self) -> None:
        owner, self._owner, self._client = self._owner, None, None
        self._stop.set()
        if owner is not None:
            # Errors while closing a dead connection carry no information.
            await asyncio.gather(owner, return_exceptions=True)

    async def _call(
        self, name: str, arguments: dict[str, Any] | None, key: str | None
    ) -> MCPToolResult:
        client = await self._connected()
        try:
            return await client.call_tool(name, arguments, idempotency_key=key)
        finally:
            if _connection_lost(sys.exc_info()[1]) and self._client is client:
                await self._shutdown()

    async def _list(self) -> list[ToolSchema]:
        return await (await self._connected()).list_tools()

    # -- public API --------------------------------------------------------------

    def list_tools(self) -> list[ToolSchema]:
        """Tool schemas of the connected server(s)."""
        return self._run(self._list)

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> MCPToolResult:
        """Call a tool over the open connection (blocking; thread-safe)."""
        return self._run(lambda: self._call(name, arguments, idempotency_key))

    def to_registry(self) -> ToolRegistry:
        """Registry whose tools use this connection while the session is open."""
        registry = ToolRegistry()
        for schema in self.list_tools():
            registry._tools[schema.name] = schema
            registry._callables[schema.name] = self._remote(schema.name)
        return registry

    def _remote(self, name: str) -> Callable[..., str]:
        def _call(**kwargs: Any) -> str:
            result = self.call_tool(name, kwargs)
            if result.is_error:
                raise MCPToolError(result.content or f"MCP tool {name!r} failed")
            return result.content

        _call.__name__ = name
        return _call

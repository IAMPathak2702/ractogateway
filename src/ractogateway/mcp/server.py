"""RactoMCPServer — expose a ToolRegistry as a Model Context Protocol server.

Uses the low-level ``mcp.server.Server`` API so that our own
``ToolSchema.to_json_schema()`` schemas are forwarded verbatim to every
MCP client — no re-introspection via FastMCP, no drift.

Requires the ``mcp`` package::

    pip install ractogateway[mcp]

The HTTP transports (SSE, streamable HTTP) additionally require starlette + uvicorn::

    pip install ractogateway[mcp-sse]

Quick start (stdio — for Claude Desktop / subprocess)::

    from ractogateway import ToolRegistry
    from ractogateway.mcp import RactoMCPServer

    registry = ToolRegistry()

    @registry.register
    def search(query: str, limit: int = 5) -> str:
        '''Search the knowledge base.'''
        return f"top {limit} results for {query!r}"

    server = RactoMCPServer.from_registry(registry, name="my-tools")
    server.run()  # blocks; talks MCP via stdin/stdout

Claude Desktop ``claude_desktop_config.json``::

    {
      "mcpServers": {
        "my-tools": {
          "command": "python",
          "args": ["-m", "my_package.server"]
        }
      }
    }
"""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
from collections.abc import Callable, Mapping
from typing import Any, Literal

from ractogateway.mcp._compat import protected_stdio, sdk_is_v2
from ractogateway.mcp._content import Resource, content_handlers, uri_pattern
from ractogateway.mcp._http import (
    HTTPTransport,
    MCPHTTPGuard,
    TokenVerifier,
    is_loopback_host,
    sse_app,
    streamable_http_app,
)
from ractogateway.mcp._models import MCPToolResult
from ractogateway.mcp._runtime import (
    MCPServerSettings,
    ServerRuntime,
    as_tool_result,
    bind_context,
    invoke,
)
from ractogateway.tools.registry import ToolRegistry, ToolSchema

# ---------------------------------------------------------------------------
# Lazy provider imports
# ---------------------------------------------------------------------------


def _require_mcp_server() -> tuple[Any, Any]:
    """Lazily import ``mcp.server.Server`` and ``mcp.types``."""
    try:
        import mcp.types as mcp_types
        from mcp.server import Server

        return Server, mcp_types
    except ImportError as exc:
        raise ImportError(
            "The 'mcp' package is required for RactoMCPServer.\n"
            "Install it with:  pip install ractogateway[mcp]"
        ) from exc


def _require_mcp_stdio() -> Any:
    """Lazily import the stdio server context manager."""
    try:
        from mcp.server.stdio import stdio_server

        return stdio_server
    except ImportError as exc:
        raise ImportError(
            "The 'mcp' package is required for RactoMCPServer.\n"
            "Install it with:  pip install ractogateway[mcp]"
        ) from exc


def _require_mcp_http_server() -> Any:
    """Check that the HTTP server extras are installed; return ``uvicorn``."""
    try:
        import starlette.applications  # noqa: F401
        import uvicorn

        return uvicorn
    except ImportError as exc:
        raise ImportError(
            "HTTP transports require extra packages.\n"
            "Install with:  pip install ractogateway[mcp-sse]"
        ) from exc


async def _dispatch(registry: ToolRegistry, name: str, arguments: dict[str, Any]) -> MCPToolResult:
    """Run one tool call without a client; every failure becomes an ``is_error`` result."""
    settings = MCPServerSettings()
    return await as_tool_result(invoke(registry, name, arguments, settings), settings)


# ---------------------------------------------------------------------------
# RactoMCPServer
# ---------------------------------------------------------------------------


class RactoMCPServer:
    """Expose a :class:`~ractogateway.tools.registry.ToolRegistry` (or
    individual functions) as a Model Context Protocol server.

    Supported transports
    --------------------
    * **stdio** *(default)* — standard I/O; ideal for Claude Desktop and
      any subprocess-based MCP client.
    * **streamable-http** — the current MCP HTTP transport, served at ``/mcp``.
    * **sse** — the older HTTP Server-Sent Events transport, served at ``/sse``.

    Both HTTP transports require ``pip install ractogateway[mcp-sse]``.

    Parameters
    ----------
    name:
        Server name visible to MCP clients.
    description:
        Optional human-readable description.
    version:
        Server version string.
    settings:
        Timeouts, rate limits and other production limits
        (:class:`~ractogateway.mcp.MCPServerSettings`).

    Example
    -------
    ::

        from ractogateway.mcp import MCPContext, RactoMCPServer

        server = RactoMCPServer("shop")

        @server.tool
        def add_to_cart(item: str, ctx: MCPContext) -> str:
            '''Add an item to the cart of this session.'''
            cart = ctx.state.setdefault("cart", [])
            cart.append(item)
            return f"{len(cart)} item(s)"

        @server.resource("orders://{order_id}")
        def order(order_id: int) -> dict:
            '''One order.'''
            return {"id": order_id}

        @server.prompt
        def summarise(topic: str) -> str:
            '''Ask for a summary.'''
            return f"Summarise {topic} in three bullets."

        server.run()  # stdio, blocking
    """

    def __init__(
        self,
        name: str,
        *,
        description: str = "",
        version: str = "0.1.0",
        settings: MCPServerSettings | None = None,
    ) -> None:
        self._name = name
        self._settings = settings or MCPServerSettings()
        self._annotations: dict[str, dict[str, Any]] = {}
        self._resources: dict[str, Resource] = {}
        self._resource_registry = ToolRegistry()
        self._prompt_registry = ToolRegistry()
        self._description = description
        self._version = version
        # Internal O(1) lookup maps: name → schema / callable
        # (views of one registry, which also validates and coerces arguments).
        self._registry = ToolRegistry()
        self._schemas: dict[str, ToolSchema] = self._registry._tools
        self._callables: dict[str, Callable[..., Any]] = self._registry._callables

    # ------------------------------------------------------------------
    # Class-method constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_registry(
        cls,
        registry: ToolRegistry,
        *,
        name: str = "ractogateway-server",
        description: str = "RactoGateway MCP Server",
        version: str = "0.1.0",
        settings: MCPServerSettings | None = None,
    ) -> RactoMCPServer:
        """Build a server from a populated :class:`~ractogateway.tools.registry.ToolRegistry`.

        Every registered callable becomes an MCP tool.  Tools registered
        only as Pydantic models (no backing callable) are silently skipped.

        Parameters
        ----------
        registry:
            A ToolRegistry with one or more registered tools.
        name:
            MCP server name shown to clients.
        description:
            Optional server description.
        version:
            Server version string.
        settings:
            Production limits.

        Returns
        -------
        RactoMCPServer
            Ready-to-run server instance.
        """
        server = cls(name=name, description=description, version=version, settings=settings)
        for schema in registry.schemas:
            fn = registry.get_callable(schema.name)
            if fn is None:
                continue
            if bind_context(fn) is not fn:
                server.add_tool(fn, name=schema.name, description=schema.description)
                continue
            server._schemas[schema.name] = schema
            server._callables[schema.name] = fn
            server._registry._arg_models[schema.name] = registry._arg_models.get(schema.name)
        return server

    # ------------------------------------------------------------------
    # Tool registration
    # ------------------------------------------------------------------

    def add_tool(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        annotations: Mapping[str, Any] | None = None,
    ) -> None:
        """Register a single function as an MCP tool.

        The function's type annotations drive the JSON Schema; its docstring
        provides the description (overridable via *description*).

        Parameters
        ----------
        fn:
            The callable to expose.  Both sync and ``async`` functions are
            supported.
        name:
            Override the tool name (defaults to ``fn.__name__``).
        description:
            Override the tool description (defaults to the docstring).
        annotations:
            MCP behaviour hints, e.g. ``{"readOnlyHint": True}``.
        """
        declared: ToolSchema | None = getattr(fn, "_tool_schema", None)
        if declared is not None:
            name = name or declared.name
            description = description or declared.description
        name = name or getattr(fn, "__name__", type(fn).__name__)
        self._registry.register(bind_context(fn), name=name, description=description)
        self._annotations[name] = dict(annotations or {})

    def tool(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        annotations: Mapping[str, Any] | None = None,
    ) -> Any:
        """Decorator form of :meth:`add_tool`: ``@server.tool`` or ``@server.tool(name=...)``."""

        def _register(target: Callable[..., Any]) -> Callable[..., Any]:
            self.add_tool(target, name=name, description=description, annotations=annotations)
            return target

        return _register if fn is None else _register(fn)

    def resource(
        self,
        uri: str,
        *,
        name: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator exposing a function as a readable resource.

        ``{placeholders}`` in *uri* become function arguments, coerced to their
        type hints.  Strings are sent as text, ``bytes`` as a binary blob and
        everything else as JSON.
        """

        def _register(fn: Callable[..., Any]) -> Callable[..., Any]:
            bound = bind_context(fn)
            pattern = uri_pattern(uri)
            wanted = set(inspect.signature(bound).parameters)
            given = set(pattern.groupindex) if pattern else set()
            if wanted != given:
                raise ValueError(
                    f"Resource {uri!r} provides {sorted(given)} but "
                    f"{fn.__name__}() takes {sorted(wanted)}."
                )
            self._resource_registry.register(bound, name=uri, description=description)
            schema = self._resource_registry.tools[uri]
            self._resources[uri] = Resource(
                uri=uri,
                name=name or fn.__name__,
                description=schema.description,
                mime_type=mime_type or "text/plain",
                pattern=pattern,
            )
            return fn

        return _register

    def prompt(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Any:
        """Decorator exposing a function as a prompt template.

        Return a string, a ``Message``, a
        ``{"role": ..., "content": ...}`` dict, or a list of these.
        """

        def _register(target: Callable[..., Any]) -> Callable[..., Any]:
            self._prompt_registry.register(
                bind_context(target), name=name or target.__name__, description=description
            )
            return target

        return _register if fn is None else _register(fn)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def run(
        self,
        transport: Literal["stdio", "sse", "streamable-http"] = "stdio",
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        auth_token: str | None = None,
        auth_tokens: Mapping[str, str] | None = None,
        token_verifier: TokenVerifier | None = None,
        allowed_origins: list[str] | None = None,
        allow_unauthenticated: bool = False,
    ) -> None:
        """Start the MCP server (blocking).

        Parameters
        ----------
        transport:
            ``"stdio"`` — standard I/O (default; integrates with Claude
            Desktop and subprocess clients).
            ``"streamable-http"`` — current MCP HTTP transport at ``/mcp``.
            ``"sse"`` — older HTTP Server-Sent Events transport at ``/sse``.
            (HTTP requires ``pip install ractogateway[mcp-sse]``.)
        host:
            Bind host for HTTP transports. Defaults to loopback (``127.0.0.1``).
        port:
            Bind port for HTTP transports.
        auth_token:
            Bearer token clients must send (``Authorization: Bearer <token>``).
            Falls back to the ``RACTOGATEWAY_MCP_TOKEN`` environment variable.
            **Required** when binding to a non-loopback host, because every
            registered tool becomes remotely callable.
        auth_tokens:
            ``{token: user}`` — one token per user, so tools can see who is
            calling (``MCPContext.user``).
        token_verifier:
            Function that checks a token (a JWT, a database lookup, ...) and
            returns the user id, or ``None`` to reject it.  May be ``async``.
        allowed_origins:
            Browser ``Origin`` values allowed to connect. By default requests
            carrying any ``Origin`` header are rejected (DNS-rebinding
            protection); non-browser MCP clients send no Origin.
        allow_unauthenticated:
            Explicitly allow a non-loopback bind without a token (not
            recommended — only behind your own authenticating proxy).
        """
        if transport == "stdio":
            asyncio.run(self._run_stdio())
        elif transport in ("sse", "streamable-http"):
            token = auth_token
            if not auth_tokens and token_verifier is None:
                token = token or os.environ.get("RACTOGATEWAY_MCP_TOKEN") or None
            authenticated = bool(token or auth_tokens or token_verifier)
            if not is_loopback_host(host) and not authenticated and not allow_unauthenticated:
                raise ValueError(
                    f"Refusing to expose MCP tools on {host!r} without authentication. "
                    "Pass auth_token=... (or set RACTOGATEWAY_MCP_TOKEN), bind to "
                    "127.0.0.1, or set allow_unauthenticated=True if a proxy "
                    "authenticates requests."
                )
            asyncio.run(
                self._run_http(
                    host,
                    port,
                    transport,
                    auth_token=token,
                    auth_tokens=auth_tokens,
                    token_verifier=token_verifier,
                    allowed_origins=allowed_origins,
                )
            )
        else:
            raise ValueError(
                f"Unknown transport {transport!r}. Choose 'stdio', 'sse' or 'streamable-http'."
            )

    def get_asgi_app(
        self,
        transport: HTTPTransport = "sse",
        *,
        auth_token: str | None = None,
        auth_tokens: Mapping[str, str] | None = None,
        token_verifier: TokenVerifier | None = None,
        allowed_origins: list[str] | None = None,
        allowed_hosts: list[str] | None = None,
    ) -> Any:
        """Return an ASGI app for the ``"sse"`` or ``"streamable-http"`` transport.

        Use this to mount the MCP server into an **existing** web application
        rather than starting a standalone server with :meth:`run`.

        Requires ``pip install ractogateway[mcp-sse]``.

        Example
        -------
        ::

            import uvicorn
            from ractogateway.mcp import RactoMCPServer

            server = RactoMCPServer.from_registry(registry, name="tools")
            app = server.get_asgi_app(auth_token="change-me")
            uvicorn.run(app, host="127.0.0.1", port=8000)

        Pass ``auth_token`` (one shared token), ``auth_tokens`` (``{token: user}``)
        or ``token_verifier`` whenever the app is reachable by anyone but you;
        ``allowed_origins`` / ``allowed_hosts`` add DNS-rebinding protection.

        ``GET /health`` answers ``{"status":"ok"}`` without authentication, for
        load balancers and container probes.

        The ``"streamable-http"`` app starts its session manager in the ASGI
        *lifespan*.  Frameworks do not run the lifespan of a mounted sub-app,
        so when you mount it, enter ``app.app.router.lifespan_context(app.app)``
        in the parent application's lifespan.
        """
        _require_mcp_http_server()
        mcp_server = self._build_server(*_require_mcp_server(), transport=transport)
        if transport == "sse":
            app = sse_app(mcp_server)
        elif transport == "streamable-http":
            app = streamable_http_app(mcp_server, self._settings)
        else:
            raise ValueError(
                f"Unknown transport {transport!r}. Choose 'sse' or 'streamable-http'."
            )
        if not auth_tokens and token_verifier is None:
            auth_token = auth_token or os.environ.get("RACTOGATEWAY_MCP_TOKEN") or None
        return MCPHTTPGuard(
            app,
            auth_token=auth_token,
            auth_tokens=auth_tokens,
            token_verifier=token_verifier,
            health=True,
            allowed_origins=allowed_origins,
            allowed_hosts=allowed_hosts,
        )

    # ------------------------------------------------------------------
    # Internal async runners
    # ------------------------------------------------------------------

    async def _run_stdio(self) -> None:
        """Run with stdio transport (most common)."""
        server_cls, mcp_types = _require_mcp_server()
        stdio_server = _require_mcp_stdio()
        server = self._build_server(server_cls, mcp_types)

        async def _serve(*streams: Any) -> None:
            async with stdio_server(*streams) as (read_stream, write_stream):
                try:
                    await server.run(
                        read_stream,
                        write_stream,
                        server.create_initialization_options(),
                    )
                finally:
                    # Text a tool printed must leave the buffer while stdout is still
                    # diverted; SDK 2.x restores it without flushing.
                    sys.stdout.flush()

        if sdk_is_v2():
            await _serve()
            return
        import anyio

        with protected_stdio() as (wire_in, wire_out):
            await _serve(anyio.wrap_file(wire_in), anyio.wrap_file(wire_out))

    async def _run_http(
        self,
        host: str,
        port: int,
        transport: HTTPTransport,
        *,
        auth_token: str | None = None,
        auth_tokens: Mapping[str, str] | None = None,
        token_verifier: TokenVerifier | None = None,
        allowed_origins: list[str] | None = None,
    ) -> None:
        """Run with an HTTP transport."""
        uvicorn = _require_mcp_http_server()
        guarded = self.get_asgi_app(
            transport,
            auth_token=auth_token,
            auth_tokens=auth_tokens,
            token_verifier=token_verifier,
            allowed_origins=allowed_origins,
            # A loopback server must only answer to loopback Host headers;
            # anything else is a DNS-rebinding attempt from a web page.
            allowed_hosts=["127.0.0.1", "localhost", "::1"] if is_loopback_host(host) else None,
        )
        uconfig = uvicorn.Config(guarded, host=host, port=port, log_level="info")
        userver = uvicorn.Server(uconfig)
        await userver.serve()

    # ------------------------------------------------------------------
    # Core: build the low-level mcp.server.Server instance
    # ------------------------------------------------------------------

    def _build_server(self, server_cls: Any, mcp_types: Any, *, transport: str = "stdio") -> Any:
        """Construct and configure a ``mcp.server.Server`` instance.

        Registers the tool handlers, plus resource and prompt handlers when any
        are defined:

        * ``list_tools`` — returns :class:`~mcp.types.Tool` objects derived
          from our :class:`~ractogateway.tools.registry.ToolSchema` maps.
        * ``call_tool`` — validates and coerces the arguments, then dispatches
          to the registered callable.  Sync functions run in a worker thread so
          one slow tool never blocks other requests.

        Works with the ``mcp`` SDK 1.x (decorators) and 2.x (constructor
        handlers).

        Parameters
        ----------
        server_cls:
            The ``mcp.server.Server`` class (passed in from the lazy import).
        mcp_types:
            The ``mcp.types`` module (passed in from the lazy import).
        transport:
            Transport the server will run on; decides how sessions are identified.

        Returns
        -------
        Any
            Configured ``mcp.server.Server`` instance.
        """
        # Capture snapshots so closures are not affected by later mutations.
        registry = ToolRegistry()
        registry._tools.update(self._schemas)
        registry._callables.update(self._callables)
        registry._arg_models.update(self._registry._arg_models)
        annotations = {k: v for k, v in self._annotations.items() if v}
        runtime = ServerRuntime(self._settings, transport)
        extra = content_handlers(
            runtime,
            mcp_types,
            list(self._resources.values()),
            self._resource_registry,
            self._prompt_registry,
        )

        def _tools() -> list[Any]:
            return [
                mcp_types.Tool(
                    name=s.name,
                    description=s.description,
                    inputSchema=s.to_json_schema(),
                    annotations=annotations.get(s.name),
                )
                for s in registry.schemas
            ]

        async def _call(raw: Any, name: str, arguments: dict[str, Any] | None) -> Any:
            result = await runtime.call_tool(raw, registry, name, arguments or {})
            return mcp_types.CallToolResult(
                content=[mcp_types.TextContent(type="text", text=result.content)],
                structuredContent=result.structured_content,
                isError=result.is_error,
            )

        if sdk_is_v2():

            async def _on_list(_ctx: Any, _params: Any) -> Any:
                return mcp_types.ListToolsResult(tools=_tools())

            async def _on_call(ctx: Any, params: Any) -> Any:
                return await _call(ctx, params.name, params.arguments)

            return server_cls(
                self._name,
                version=self._version,
                description=self._description or None,
                instructions=self._description or None,
                on_list_tools=_on_list,
                on_call_tool=_on_call,
                **{f"on_{name}": handler for name, handler in extra.items()},
            )

        server: Any = server_cls(
            self._name, version=self._version, instructions=self._description or None
        )

        @server.list_tools()  # type: ignore[untyped-decorator]
        async def _list_tools() -> list[Any]:
            return _tools()

        # _dispatch validates against the Python signature, which accepts null for
        # Optional parameters; the SDK's check against the JSON schema does not.
        @server.call_tool(validate_input=False)  # type: ignore[untyped-decorator]
        async def _call_tool(name: str, arguments: dict[str, Any] | None) -> Any:
            return await _call(server.request_context, name, arguments)

        def _legacy(handler: Any) -> Any:
            async def _handle(request: Any) -> Any:
                result = await handler(server.request_context, request.params)
                return mcp_types.ServerResult(result)

            return _handle

        for method, handler in extra.items():
            request_type = getattr(
                mcp_types, "".join(p.title() for p in method.split("_")) + "Request"
            )
            server.request_handlers[request_type] = _legacy(handler)
        return server

    # ------------------------------------------------------------------
    # Informational
    # ------------------------------------------------------------------

    @property
    def tool_names(self) -> list[str]:
        """Sorted list of registered tool names."""
        return sorted(self._schemas)

    def __len__(self) -> int:
        """Number of registered tools."""
        return len(self._schemas)

    def __contains__(self, name: str) -> bool:
        """``True`` if *name* is a registered tool."""
        return name in self._schemas

    def __repr__(self) -> str:
        return f"RactoMCPServer(name={self._name!r}, tools={self.tool_names})"

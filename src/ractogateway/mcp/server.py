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
import base64
import contextlib
import hmac
import inspect
import ipaddress
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import unquote

from ractogateway._models.chat import Message
from ractogateway.mcp._compat import protected_stdio, protocol_error, sdk_is_v2
from ractogateway.mcp._models import MCPToolResult
from ractogateway.mcp._runtime import (
    USER_SCOPE_KEY,
    HandlerError,
    MCPServerSettings,
    ServerRuntime,
    as_tool_result,
    bind_context,
    invoke,
    result_text,
)
from ractogateway.tools.registry import ToolRegistry, ToolSchema

#: Verifies a bearer token; returns the user id, or ``None`` to reject it.
TokenVerifier = Callable[[str], "str | Awaitable[str | None] | None"]

_RESOURCE_NOT_FOUND = -32002
_INVALID_PARAMS = -32602
_INTERNAL_ERROR = -32603

HTTPTransport = Literal["sse", "streamable-http"]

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
# Resources and prompts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Resource:
    uri: str
    name: str
    description: str
    mime_type: str
    pattern: re.Pattern[str] | None  # None: a fixed URI, not a template

    def match(self, uri: str) -> dict[str, str] | None:
        """Template arguments for *uri*, or ``None`` when it does not match."""
        if self.pattern is None:
            return {} if uri == self.uri else None
        found = self.pattern.fullmatch(uri)
        if found is None:
            return None
        values = {k: unquote(v) for k, v in found.groupdict().items()}
        # An encoded "../" must not reach code that builds paths from the value.
        if any("/" in v or "\\" in v or v in (".", "..") for v in values.values()):
            return None
        return values


def _uri_pattern(uri: str) -> re.Pattern[str] | None:
    """Regex for a URI template such as ``users://{user_id}/profile``."""
    parts = re.split(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", uri)
    if len(parts) == 1:
        return None
    return re.compile(
        "".join(
            f"(?P<{part}>[^/?#]+)" if index % 2 else re.escape(part)
            for index, part in enumerate(parts)
        )
    )


def _prompt_messages(value: Any) -> list[tuple[str, str]]:
    """Normalise a prompt function's return value to ``(role, text)`` pairs."""
    items = value if isinstance(value, (list, tuple)) else [value]
    messages: list[tuple[str, str]] = []
    for item in items:
        if isinstance(item, Mapping):
            messages.append((str(item.get("role", "user")), result_text(item.get("content", ""))))
        elif isinstance(item, Message):
            messages.append((item.role.value, item.content))
        else:
            messages.append(("user", result_text(item)))
    return messages


# ---------------------------------------------------------------------------
# HTTP apps
# ---------------------------------------------------------------------------


def _sse_app(mcp_server: Any) -> Any:
    """Starlette app for the SSE transport (``/sse`` + ``/messages/``)."""
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.responses import Response
    from starlette.routing import Mount, Route

    sse = SseServerTransport("/messages/")

    async def _handle_sse(request: Any) -> Any:
        async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
            await mcp_server.run(
                streams[0], streams[1], mcp_server.create_initialization_options()
            )
        # Starlette calls the return value; None would raise on every disconnect.
        return Response()

    return Starlette(
        routes=[
            Route("/sse", endpoint=_handle_sse),
            Mount("/messages/", app=sse.handle_post_message),
        ]
    )


def _streamable_http_app(mcp_server: Any, settings: MCPServerSettings) -> Any:
    """Starlette app for the streamable-HTTP transport (``/mcp``)."""
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.routing import Route

    # A new manager per lifespan: the SDK's cannot be started twice.
    current: list[Any] = []

    class _Endpoint:  # a class instance, so Starlette treats it as a raw ASGI app
        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            if not current:
                raise RuntimeError(
                    "The MCP session manager is not running. Run this app's lifespan "
                    "(see RactoMCPServer.get_asgi_app)."
                )
            await current[0].handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def _lifespan(_app: Any) -> AsyncIterator[None]:
        manager = StreamableHTTPSessionManager(
            mcp_server,
            stateless=settings.stateless,
            session_idle_timeout=None if settings.stateless else settings.session_ttl,
            max_sessions=settings.max_sessions,
        )
        async with manager.run():
            current.append(manager)
            try:
                yield
            finally:
                current.clear()

    return Starlette(routes=[Route("/mcp", endpoint=_Endpoint())], lifespan=_lifespan)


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
        self._resources: dict[str, _Resource] = {}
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
            pattern = _uri_pattern(uri)
            wanted = set(inspect.signature(bound).parameters)
            given = set(pattern.groupindex) if pattern else set()
            if wanted != given:
                raise ValueError(
                    f"Resource {uri!r} provides {sorted(given)} but "
                    f"{fn.__name__}() takes {sorted(wanted)}."
                )
            self._resource_registry.register(bound, name=uri, description=description)
            schema = self._resource_registry.tools[uri]
            self._resources[uri] = _Resource(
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
            if not _is_loopback_host(host) and not authenticated and not allow_unauthenticated:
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
            app = _sse_app(mcp_server)
        elif transport == "streamable-http":
            app = _streamable_http_app(mcp_server, self._settings)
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
                await server.run(
                    read_stream,
                    write_stream,
                    server.create_initialization_options(),
                )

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
            allowed_hosts=["127.0.0.1", "localhost", "::1"] if _is_loopback_host(host) else None,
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
        extra = self._content_handlers(runtime, mcp_types)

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

    def _content_handlers(self, runtime: ServerRuntime, mcp_types: Any) -> dict[str, Any]:
        """``{method: async handler(raw_context, params)}`` for resources and prompts."""
        resources = list(self._resources.values())
        prompts = self._prompt_registry

        async def _run(raw: Any, registry: ToolRegistry, name: str, args: dict[str, Any]) -> Any:
            try:
                return await runtime.invoke(runtime.context(raw), registry, name, args)
            except HandlerError as exc:
                raise protocol_error(_INTERNAL_ERROR, str(exc)) from exc

        async def _list_resources(_raw: Any, _params: Any) -> Any:
            return mcp_types.ListResourcesResult(
                resources=[
                    mcp_types.Resource(
                        uri=r.uri, name=r.name, description=r.description, mimeType=r.mime_type
                    )
                    for r in resources
                    if r.pattern is None
                ]
            )

        async def _list_templates(_raw: Any, _params: Any) -> Any:
            return mcp_types.ListResourceTemplatesResult(
                resourceTemplates=[
                    mcp_types.ResourceTemplate(
                        uriTemplate=r.uri,
                        name=r.name,
                        description=r.description,
                        mimeType=r.mime_type,
                    )
                    for r in resources
                    if r.pattern is not None
                ]
            )

        async def _read_resource(raw: Any, params: Any) -> Any:
            uri = str(params.uri)
            for r in resources:
                args = r.match(uri)
                if args is None:
                    continue
                value = await _run(raw, self._resource_registry, r.uri, args)
                if isinstance(value, bytes):
                    content = mcp_types.BlobResourceContents(
                        uri=params.uri,
                        mimeType=r.mime_type,
                        blob=base64.b64encode(value).decode("ascii"),
                    )
                else:
                    content = mcp_types.TextResourceContents(
                        uri=params.uri, mimeType=r.mime_type, text=result_text(value)
                    )
                return mcp_types.ReadResourceResult(contents=[content])
            raise protocol_error(_RESOURCE_NOT_FOUND, f"Resource not found: {uri}")

        async def _list_prompts(_raw: Any, _params: Any) -> Any:
            return mcp_types.ListPromptsResult(
                prompts=[
                    mcp_types.Prompt(
                        name=s.name,
                        description=s.description,
                        arguments=[
                            mcp_types.PromptArgument(
                                name=p.name,
                                description=p.description or None,
                                required=p.required,
                            )
                            for p in s.parameters
                        ],
                    )
                    for s in prompts.schemas
                ]
            )

        async def _get_prompt(raw: Any, params: Any) -> Any:
            schema = prompts.get_schema(params.name)
            if schema is None:
                raise protocol_error(_INVALID_PARAMS, f"Unknown prompt: {params.name}")
            value = await _run(raw, prompts, params.name, dict(params.arguments or {}))
            return mcp_types.GetPromptResult(
                description=schema.description,
                messages=[
                    mcp_types.PromptMessage(
                        role="assistant" if role == "assistant" else "user",
                        content=mcp_types.TextContent(type="text", text=text),
                    )
                    for role, text in _prompt_messages(value)
                ],
            )

        handlers: dict[str, Any] = {}
        if resources:
            handlers["list_resources"] = _list_resources
            handlers["list_resource_templates"] = _list_templates
            handlers["read_resource"] = _read_resource
        if len(prompts):
            handlers["list_prompts"] = _list_prompts
            handlers["get_prompt"] = _get_prompt
        return handlers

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


# ---------------------------------------------------------------------------
# HTTP transport security
# ---------------------------------------------------------------------------


_HTTP_UNAUTHORIZED = 401
_HTTP_FORBIDDEN = 403


def _is_loopback_host(host: str) -> bool:
    h = host.strip().strip("[]").lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _host_without_port(value: str) -> str:
    value = value.strip().lower()
    if value.startswith("["):
        return value[1 : value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


class MCPHTTPGuard:
    """ASGI middleware: bearer-token auth + Host/Origin checks for MCP over HTTP.

    * ``auth_token`` — requests must carry ``Authorization: Bearer <token>``
      (compared in constant time).
    * ``auth_tokens`` — ``{token: user}``, or ``token_verifier`` — a function from
      token to user id. Both record the user for ``MCPContext.user``.
    * ``health`` — answer ``GET /health`` before any other check.
    * ``allowed_hosts`` — permitted ``Host`` header names (DNS-rebinding
      protection for local servers). ``None`` disables the check.
    * ``allowed_origins`` — permitted ``Origin`` values; requests with any
      other Origin header are rejected. ``None`` means "no browser origins".
    """

    def __init__(
        self,
        app: Any,
        *,
        auth_token: str | None = None,
        allowed_hosts: list[str] | None = None,
        allowed_origins: list[str] | None = None,
        auth_tokens: Mapping[str, str] | None = None,
        token_verifier: TokenVerifier | None = None,
        health: bool = False,
    ) -> None:
        self.app = app
        self._tokens: list[tuple[bytes, str | None]] = []
        if auth_token:
            self._tokens.append((auth_token.encode(), None))
        for token, user in (auth_tokens or {}).items():
            if not token or not user:
                raise ValueError("auth_tokens needs a non-empty token and user in every entry.")
            self._tokens.append((token.encode(), user))
        self._verifier = token_verifier
        self._health = health
        self._hosts = {h.strip("[]").lower() for h in allowed_hosts} if allowed_hosts else None
        self._origins = {o.rstrip("/").lower() for o in allowed_origins or []}

    async def _authenticate(self, header: str) -> tuple[bool, str | None]:
        """Return ``(accepted, user)`` for an ``Authorization`` header."""
        scheme, _, credential = header.partition(" ")
        credential = credential.strip()
        # The scheme name is case-insensitive (RFC 9110).
        if scheme.lower() != "bearer" or not credential:
            return False, None
        supplied = credential.encode("latin-1")
        accepted, user = False, None
        for token, owner in self._tokens:  # no early exit: constant-time over all tokens
            if hmac.compare_digest(supplied, token):
                accepted, user = True, owner
        if not accepted and self._verifier is not None:
            verified = self._verifier(credential)
            user = await verified if inspect.isawaitable(verified) else verified
            accepted = bool(user)
        return accepted, user

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "").removeprefix(scope.get("root_path", ""))
        if self._health and scope.get("method") in ("GET", "HEAD") and path == "/health":
            await _send_body(send, 200, b'{"status":"ok"}', b"application/json")
            return
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])
        }
        host = _host_without_port(headers.get("host", ""))
        if self._hosts is not None and host not in self._hosts:
            await _deny(send, _HTTP_FORBIDDEN, "Host not allowed")
            return
        origin = headers.get("origin")
        if origin is not None and origin.rstrip("/").lower() not in self._origins:
            await _deny(send, _HTTP_FORBIDDEN, "Origin not allowed")
            return
        if self._tokens or self._verifier is not None:
            accepted, user = await self._authenticate(headers.get("authorization", ""))
            if not accepted:
                await _deny(send, _HTTP_UNAUTHORIZED, "Unauthorized")
                return
            scope = {**scope, USER_SCOPE_KEY: user}
        await self.app(scope, receive, send)


async def _send_body(send: Any, status: int, body: bytes, content_type: bytes) -> None:
    headers = [(b"content-type", content_type), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def _deny(send: Any, status: int, message: str) -> None:
    body = message.encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"text/plain; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
                (
                    (b"www-authenticate", b"Bearer")
                    if status == _HTTP_UNAUTHORIZED
                    else (b"x-deny", b"1")
                ),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})

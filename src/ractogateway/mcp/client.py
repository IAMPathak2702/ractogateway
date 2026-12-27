"""RactoMCPClient — connect to an MCP server and consume its tools.

Requires the ``mcp`` package::

    pip install ractogateway[mcp]

Usage (async context manager — recommended for long-lived connections)::

    from ractogateway.mcp import RactoMCPClient, MCPClientConfig

    config = MCPClientConfig(
        transport="stdio",
        command="python",
        args=["-m", "my_package.server"],
    )

    async with RactoMCPClient(config) as client:
        tools = await client.list_tools()
        result = await client.call_tool("add", {"a": 1, "b": 2})
        registry = await client.to_registry()   # use with any kit

Usage (sync, one-shot — for scripts / REPLs)::

    client = RactoMCPClient(config)
    tools = client.list_tools_sync()
    result = client.call_tool_sync("add", {"a": 1, "b": 2})
    registry = client.to_registry_sync()   # use with any kit or MCPAgent

.. note::

   The ``*_sync()`` helpers use :func:`asyncio.run` and **cannot** be
   called from within a running event loop (e.g. inside an ``async def`` or
   a Jupyter notebook with ``%autoawait``).  Use the async context manager
   interface in those environments.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from collections.abc import Callable
from contextlib import AsyncExitStack
from datetime import timedelta
from typing import Any

from typing_extensions import Self

from ractogateway._models.chat import Message, MessageRole
from ractogateway.mcp._compat import run_sync, sdk_attr, sdk_is_v2
from ractogateway.mcp._models import MCPClientConfig, MCPToolError, MCPToolResult
from ractogateway.mcp._runtime import IDEMPOTENCY_META_KEY
from ractogateway.tools.registry import ParamSchema, ToolRegistry, ToolSchema, _inline_refs

# ---------------------------------------------------------------------------
# Lazy provider imports
# ---------------------------------------------------------------------------


def _require_mcp_client() -> tuple[Any, Any, Any]:
    """Lazily import ``ClientSession``, ``StdioServerParameters``, ``stdio_client``."""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        return ClientSession, StdioServerParameters, stdio_client
    except ImportError as exc:
        raise ImportError(
            "The 'mcp' package is required for RactoMCPClient.\n"
            "Install it with:  pip install ractogateway[mcp]"
        ) from exc


def _require_mcp_sse_client() -> Any:
    """Lazily import the SSE client context-manager factory."""
    try:
        from mcp.client.sse import sse_client

        return sse_client
    except ImportError as exc:
        raise ImportError(
            "The 'mcp' package is required for SSE client transport.\n"
            "Install it with:  pip install ractogateway[mcp]"
        ) from exc


def _require_mcp_http_client() -> tuple[Any, Any]:
    """Lazily import the streamable-HTTP transport and its HTTP client factory."""
    try:
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import create_mcp_http_client

        return streamable_http_client, create_mcp_http_client
    except ImportError as exc:
        raise ImportError(
            "The 'mcp' package (>=1.30) is required for streamable-http client transport.\n"
            "Install it with:  pip install ractogateway[mcp]"
        ) from exc


def _leaf_error(exc: BaseException) -> BaseException:
    """First real error inside the (nested) exception groups the SDK raises."""
    while getattr(exc, "exceptions", None):
        exc = exc.exceptions[0]  # type: ignore[attr-defined]
    return exc


# ---------------------------------------------------------------------------
# Schema conversion helper
# ---------------------------------------------------------------------------


def _json_type(prop: dict[str, Any]) -> str:
    """Primary JSON type of a property schema (first non-null member of a union)."""
    declared = prop.get("type")
    if isinstance(declared, str):
        return declared
    if isinstance(declared, list):
        return next((t for t in declared if t != "null"), "string")
    for key in ("anyOf", "oneOf", "allOf"):
        for option in prop.get(key) or []:
            if isinstance(option, dict) and option.get("type") != "null":
                return _json_type(option)
    if "properties" in prop:
        return "object"
    return "array" if "items" in prop else "string"


def _mcp_tool_to_schema(tool: Any) -> ToolSchema:
    """Convert a raw MCP ``Tool`` object to a :class:`ToolSchema`.

    Parses the ``tool.inputSchema`` JSON Schema dict into a list of
    :class:`~ractogateway.tools.registry.ParamSchema` objects.  The complete
    property schema (nested objects, array items, unions, bounds) is kept in
    ``ParamSchema.json_schema``, with ``$ref`` pointers inlined.

    Parameters
    ----------
    tool:
        An ``mcp.types.Tool`` instance returned by ``session.list_tools()``.

    Returns
    -------
    ToolSchema
        Provider-agnostic canonical tool representation.
    """
    params: list[ParamSchema] = []
    input_schema: dict[str, Any] = sdk_attr(tool, "inputSchema", "input_schema") or {}
    properties: dict[str, Any] = input_schema.get("properties") or {}
    required_set: set[str] = set(input_schema.get("required") or [])
    defs = {**(input_schema.get("definitions") or {}), **(input_schema.get("$defs") or {})}

    for param_name, param_info in properties.items():
        # JSON Schema also allows ``true`` ("anything") as a property schema.
        full = _inline_refs(param_info, defs) if isinstance(param_info, dict) else {}
        enum = full.get("enum")
        params.append(
            ParamSchema(
                name=param_name,
                type=_json_type(full),
                description=full.get("description") or "",
                required=param_name in required_set,
                # Non-string enums stay available through json_schema.
                enum=enum if enum and all(isinstance(e, str) for e in enum) else None,
                default=full.get("default"),
                json_schema=full or None,
            )
        )

    return ToolSchema(
        name=tool.name,
        description=getattr(tool, "description", "") or "",
        parameters=params,
    )


def _block_text(item: Any) -> str:
    """Text for one MCP content block; non-text blocks become a short placeholder."""
    text = getattr(item, "text", None)
    if isinstance(text, str):
        return text
    resource = getattr(item, "resource", None)
    embedded = getattr(resource, "text", None)
    if isinstance(embedded, str):
        return embedded
    kind = getattr(item, "type", "unknown")
    source = resource if resource is not None else item
    detail = getattr(source, "uri", None) or sdk_attr(source, "mimeType", "mime_type")
    return f"[{kind}: {detail}]" if detail else f"[{kind}]"


# ---------------------------------------------------------------------------
# Remote callable factory
# ---------------------------------------------------------------------------


def _make_remote_callable(
    tool_name: str,
    config: MCPClientConfig,
) -> Callable[..., str]:
    """Return a sync callable that makes a **one-shot** MCP tool call.

    Each invocation opens a fresh connection, calls the tool, and closes
    the connection.  For high-throughput use cases, hold a
    :class:`RactoMCPClient` context manager open and call
    :meth:`~RactoMCPClient.call_tool` directly.

    Parameters
    ----------
    tool_name:
        Name of the remote tool.
    config:
        Connection configuration for the MCP server hosting the tool.

    Returns
    -------
    Callable[..., str]
        A sync callable with ``**kwargs`` signature that returns the tool's
        text output, or raises :class:`MCPToolError` when the tool reports an
        error.  From async code run it in a worker thread, as
        ``MCPAgent.arun()`` and ``kit.achat()`` do.
    """

    async def _call_async(**kwargs: Any) -> str:
        async with RactoMCPClient(config) as client:
            result = await client.call_tool(tool_name, kwargs)
        if result.is_error:
            raise MCPToolError(result.content or f"MCP tool {tool_name!r} failed")
        return result.content

    def _call_sync(**kwargs: Any) -> str:
        return run_sync(
            lambda: _call_async(**kwargs),
            f"Cannot call remote MCP tool {tool_name!r} synchronously "
            "from within a running event loop.\n"
            "Use 'async with RactoMCPClient(config) as client:' and "
            "'await client.call_tool(name, args)' instead.",
        )

    _call_sync.__name__ = tool_name
    _call_sync.__doc__ = f"Remote MCP tool: {tool_name!r}"
    return _call_sync


# ---------------------------------------------------------------------------
# One-shot async helpers (used by sync wrappers)
# ---------------------------------------------------------------------------


async def _one_shot_list_tools(config: MCPClientConfig) -> list[ToolSchema]:
    """Open connection, list tools, close connection."""
    async with RactoMCPClient(config) as client:
        return await client.list_tools()


async def _one_shot_call_tool(
    config: MCPClientConfig,
    name: str,
    arguments: dict[str, Any] | None,
) -> MCPToolResult:
    """Open connection, call tool, close connection."""
    async with RactoMCPClient(config) as client:
        return await client.call_tool(name, arguments)


async def _one_shot_registry(config: MCPClientConfig) -> ToolRegistry:
    """Open connection, build a registry of remote callables, close connection."""
    async with RactoMCPClient(config) as client:
        return await client.to_registry()


# ---------------------------------------------------------------------------
# RactoMCPClient
# ---------------------------------------------------------------------------


def _pending_cancellations() -> int:
    """Cancellations requested on the current task and not taken back; 0 before Python 3.11.

    Backports add ``Task.cancelling()`` to 3.10, but anyio does not take back its own
    internal cancellations there, so a refused connection would look like a cancelled one.
    """
    task = asyncio.current_task()
    if task is None or sys.version_info[:2] < (3, 11):
        return 0
    return int(getattr(task, "cancelling", int)())


class RactoMCPClient:
    """Connect to an MCP server and consume its tools as
    :class:`~ractogateway.tools.registry.ToolSchema` objects.

    This is an **async context manager**.  Keep it alive to reuse the
    underlying connection for multiple tool calls (O(1) per call after
    connection setup).  For single calls from synchronous code, use the
    ``*_sync()`` convenience methods.

    Parameters
    ----------
    config:
        Connection configuration (transport, command / URL, env, …).

    Examples
    --------
    Async (recommended)::

        config = MCPClientConfig(transport="stdio", command="python",
                                 args=["-m", "my_server"])

        async with RactoMCPClient(config) as client:
            # Reuse this connection for all calls.
            tools   = await client.list_tools()
            result  = await client.call_tool("search", {"query": "AI"})
            registry = await client.to_registry()

    Sync, one connection per call::

        client = RactoMCPClient(config)
        tools = client.list_tools_sync()
    """

    def __init__(self, config: MCPClientConfig) -> None:
        self._config = config
        self._session: Any | None = None
        self._exit_stack: AsyncExitStack | None = None

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> Self:
        await self._connect()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self._disconnect()

    def _target(self) -> str:
        """Short description of the server for error messages (no args, no query string)."""
        if self._config.transport == "stdio":
            return f"command {self._config.command!r}"
        return (self._config.url or "").split("?", 1)[0]

    async def _open_transport(self, stack: AsyncExitStack) -> tuple[Any, Any]:
        """Enter the configured transport on *stack*; return its read / write streams."""
        cfg = self._config
        if cfg.transport == "stdio":
            _, stdio_params_cls, stdio_client = _require_mcp_client()
            params = stdio_params_cls(
                command=cfg.command,
                args=list(cfg.args),
                env=dict(cfg.env) if cfg.env else None,
            )
            streams = await stack.enter_async_context(stdio_client(params))
        elif cfg.transport == "sse":
            sse_client = _require_mcp_sse_client()
            streams = await stack.enter_async_context(
                sse_client(cfg.url, headers=dict(cfg.headers) or None)
            )
        else:
            http_client, make_client = _require_mcp_http_client()
            http = await stack.enter_async_context(make_client(headers=dict(cfg.headers) or None))
            streams = await stack.enter_async_context(http_client(cfg.url, http_client=http))
        # SDK 1.x streamable-http also yields a session-id callback.
        return streams[0], streams[1]

    async def _connect(self) -> None:
        """Open transport and initialise the MCP ``ClientSession``."""
        if self._exit_stack is not None:
            raise RuntimeError("RactoMCPClient is already connected.")
        cfg = self._config
        if cfg.transport == "stdio" and not cfg.command:
            raise ValueError("MCPClientConfig.command is required for stdio transport.")
        if cfg.transport != "stdio" and not cfg.url:
            raise ValueError(f"MCPClientConfig.url is required for {cfg.transport!r} transport.")
        client_session_cls, _, _ = _require_mcp_client()
        timeout: Any = cfg.timeout
        if timeout is not None and not sdk_is_v2():
            timeout = timedelta(seconds=timeout)

        cancelled_before = _pending_cancellations()
        try:
            # The stack unwinds itself if any step fails, so a failed connection
            # leaves no server process or cancel scope behind.
            async with AsyncExitStack() as stack:
                read, write = await self._open_transport(stack)
                session: Any = await stack.enter_async_context(
                    client_session_cls(read, write, read_timeout_seconds=timeout)
                )
                await session.initialize()
                self._exit_stack = stack.pop_all()
                self._session = session
        except ImportError:
            raise
        except Exception as exc:  # boundary: SDK exception groups become one clear error
            if _pending_cancellations() > cancelled_before:
                # Transport clean-up errors must not hide a cancellation / wait_for timeout.
                raise asyncio.CancelledError from exc
            leaf = _leaf_error(exc)
            raise ConnectionError(
                f"Could not connect to MCP server ({self._target()}): "
                f"{type(leaf).__name__}: {leaf}"
            ) from exc

    async def _disconnect(self) -> None:
        """Close the MCP ``ClientSession`` and transport."""
        stack, self._exit_stack, self._session = self._exit_stack, None, None
        if stack is not None:
            await stack.aclose()

    def _require_session(self) -> Any:
        """Return the active session or raise a helpful ``RuntimeError``."""
        if self._session is None:
            raise RuntimeError(
                "RactoMCPClient is not connected. "
                "Use 'async with RactoMCPClient(config) as client:' "
                "or call one of the *_sync() convenience methods."
            )
        return self._session

    # ------------------------------------------------------------------
    # Core async API
    # ------------------------------------------------------------------

    async def list_tools(self) -> list[ToolSchema]:
        """List all tools exposed by the MCP server.

        Returns
        -------
        list[ToolSchema]
            Provider-agnostic tool schemas — ready to be registered in any
            :class:`~ractogateway.tools.registry.ToolRegistry` or passed
            directly to a developer kit via ``ChatConfig(tools=…)``.

        Raises
        ------
        RuntimeError
            If called outside an ``async with`` block.
        """
        session = self._require_session()
        result = await session.list_tools()
        tools = list(result.tools)
        seen: set[str] = set()
        cursor = sdk_attr(result, "nextCursor", "next_cursor")
        while isinstance(cursor, str) and cursor and cursor not in seen:
            from mcp.types import PaginatedRequestParams

            seen.add(cursor)
            result = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
            tools.extend(result.tools)
            cursor = sdk_attr(result, "nextCursor", "next_cursor")
        return [_mcp_tool_to_schema(t) for t in tools]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> MCPToolResult:
        """Call a remote MCP tool.

        Parameters
        ----------
        name:
            Tool name (must exist on the server).
        arguments:
            Keyword arguments to pass to the tool.  Pass ``None`` or ``{}``
            for tools with no parameters.
        idempotency_key:
            Unique string for one logical operation.  Repeat it when you retry
            after a timeout or lost connection: a ``RactoMCPServer`` returns
            the first call's result instead of running the tool again.  Other
            servers ignore it.

        Returns
        -------
        MCPToolResult
            ``content`` contains all text blocks joined by ``"\\n"``.
            ``is_error`` is ``True`` when the server signals a tool error.

        Raises
        ------
        RuntimeError
            If called outside an ``async with`` block.
        """
        session = self._require_session()
        extra: dict[str, Any] = (
            {"meta": {IDEMPOTENCY_META_KEY: idempotency_key}} if idempotency_key else {}
        )
        raw = await session.call_tool(name, arguments or {}, **extra)

        structured = sdk_attr(raw, "structuredContent", "structured_content")
        if not isinstance(structured, dict):
            structured = None
        content = "\n".join(_block_text(item) for item in getattr(raw, "content", None) or [])
        if not content and structured is not None:
            content = json.dumps(structured, ensure_ascii=False)
        return MCPToolResult(
            content=content,
            is_error=bool(sdk_attr(raw, "isError", "is_error", False)),
            structured_content=structured,
        )

    async def read_resource(self, uri: str) -> str | bytes:
        """Read a resource: text (parts joined by newlines), or ``bytes`` for a binary one."""
        from pydantic import AnyUrl

        session = self._require_session()
        raw = await session.read_resource(uri if sdk_is_v2() else AnyUrl(uri))
        blobs = [c.blob for c in raw.contents if isinstance(getattr(c, "blob", None), str)]
        if blobs and len(blobs) == len(raw.contents):
            return b"".join(base64.b64decode(b) for b in blobs)
        return "\n".join(c.text for c in raw.contents if isinstance(getattr(c, "text", None), str))

    async def list_resources(self) -> dict[str, str]:
        """``{uri or uri template: description}`` of the server's resources."""
        session = self._require_session()
        fixed = await session.list_resources()
        templates = await session.list_resource_templates()
        found = {str(r.uri): r.description or "" for r in fixed.resources}
        for t in sdk_attr(templates, "resourceTemplates", "resource_templates"):
            found[sdk_attr(t, "uriTemplate", "uri_template")] = t.description or ""
        return found

    async def list_prompts(self) -> dict[str, str]:
        """``{name: description}`` of the server's prompts."""
        result = await self._require_session().list_prompts()
        return {p.name: p.description or "" for p in result.prompts}

    async def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> list[Message]:
        """Render a prompt as messages that can be used in ``ChatConfig.history``."""
        result = await self._require_session().get_prompt(name, arguments)
        return [
            Message(role=MessageRole(m.role), content=_block_text(m.content))
            for m in result.messages
        ]

    async def to_registry(self) -> ToolRegistry:
        """Return a ``ToolRegistry`` populated with all server tools.

        Each callable in the registry makes a **fresh** one-shot MCP
        connection when invoked.  This keeps the returned registry
        self-contained and usable outside an ``async with`` block, but the
        server sees a new client each time.  Use
        :class:`~ractogateway.mcp.session.MCPSession` when it should remember you.

        For high-throughput usage, hold the :class:`RactoMCPClient` context
        manager alive and call :meth:`call_tool` directly.

        Returns
        -------
        ToolRegistry
            Registry compatible with all three developer kits via
            ``ChatConfig(tools=registry)``.
        """
        schemas = await self.list_tools()
        registry = ToolRegistry()
        for schema in schemas:
            fn = _make_remote_callable(schema.name, self._config)
            # Access private dicts directly — same package, intentional.
            registry._tools[schema.name] = schema
            registry._callables[schema.name] = fn
        return registry

    # ------------------------------------------------------------------
    # Sync convenience wrappers (one-shot: connect → call → disconnect)
    # ------------------------------------------------------------------

    def list_tools_sync(self) -> list[ToolSchema]:
        """Synchronous wrapper: connect, list tools, disconnect.

        Returns
        -------
        list[ToolSchema]
            All tool schemas exposed by the server.

        Raises
        ------
        RuntimeError
            If called from within a running event loop.
        """
        return run_sync(
            lambda: _one_shot_list_tools(self._config),
            "list_tools_sync() cannot be called from a running event loop.\n"
            "Use 'async with RactoMCPClient(config) as client:' and "
            "'await client.list_tools()' instead.",
        )

    def to_registry_sync(self) -> ToolRegistry:
        """Synchronous wrapper: connect, build a ``ToolRegistry``, disconnect.

        The result can be passed to any kit (``ChatConfig(tools=...)``) or to
        :class:`~ractogateway.mcp.agent.MCPAgent`.

        Raises
        ------
        RuntimeError
            If called from within a running event loop.
        """
        return run_sync(
            lambda: _one_shot_registry(self._config),
            "to_registry_sync() cannot be called from a running event loop.\n"
            "Use 'async with RactoMCPClient(config) as client:' and "
            "'await client.to_registry()' instead.",
        )

    def call_tool_sync(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPToolResult:
        """Synchronous wrapper: connect, call tool, disconnect.

        Parameters
        ----------
        name:
            Tool name.
        arguments:
            Tool arguments.

        Returns
        -------
        MCPToolResult
            Tool output.

        Raises
        ------
        RuntimeError
            If called from within a running event loop.
        """
        return run_sync(
            lambda: _one_shot_call_tool(self._config, name, arguments),
            "call_tool_sync() cannot be called from a running event loop.\n"
            "Use 'async with RactoMCPClient(config) as client:' and "
            "'await client.call_tool(name, args)' instead.",
        )

    # ------------------------------------------------------------------
    # Informational
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        connected = self._session is not None
        return f"RactoMCPClient(transport={self._config.transport!r}, connected={connected})"

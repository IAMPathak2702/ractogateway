"""MCPMultiClient — aggregate tools from multiple MCP servers into one ToolRegistry.

Connects to N servers, merges their tool schemas, and routes
``call_tool`` requests back to whichever server originally advertised the
tool.  The resulting :class:`~ractogateway.tools.registry.ToolRegistry` is
compatible with **all three** developer kits
(``OpenAIDeveloperKit``, ``GoogleDeveloperKit``, ``AnthropicDeveloperKit``).

Requires the ``mcp`` package::

    pip install ractogateway[mcp]

Example
-------
::

    from ractogateway.mcp import MCPMultiClient, MCPClientConfig

    configs = [
        MCPClientConfig(transport="stdio", command="python",
                        args=["-m", "pkg.math_server"]),
        MCPClientConfig(transport="stdio", command="python",
                        args=["-m", "pkg.search_server"]),
    ]

    async with MCPMultiClient(configs) as multi:
        tools    = await multi.list_tools()
        registry = await multi.to_registry()   # use with any kit
        result   = await multi.call_tool("search", {"query": "AI"})

Sync (one-shot)::

    multi = MCPMultiClient(configs)
    tools = multi.list_tools_sync()
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import Any

from typing_extensions import Self

from ractogateway.mcp._compat import run_sync
from ractogateway.mcp._models import MCPClientConfig, MCPToolResult
from ractogateway.mcp.client import (
    RactoMCPClient,
    _make_remote_callable,
)
from ractogateway.tools.registry import ToolRegistry, ToolSchema

# ---------------------------------------------------------------------------
# One-shot async helpers
# ---------------------------------------------------------------------------


async def _one_shot_multi_list(configs: list[MCPClientConfig]) -> list[ToolSchema]:
    """Connect to all servers, merge tools, disconnect."""
    async with MCPMultiClient(configs) as multi:
        return await multi.list_tools()


async def _one_shot_multi_call(
    configs: list[MCPClientConfig],
    name: str,
    arguments: dict[str, Any] | None,
) -> MCPToolResult:
    """Connect to all servers, call tool on the right one, disconnect."""
    async with MCPMultiClient(configs) as multi:
        return await multi.call_tool(name, arguments)


async def _one_shot_multi_registry(configs: list[MCPClientConfig]) -> ToolRegistry:
    """Connect to all servers, build the merged registry, disconnect."""
    async with MCPMultiClient(configs) as multi:
        return await multi.to_registry()


# ---------------------------------------------------------------------------
# MCPMultiClient
# ---------------------------------------------------------------------------


class MCPMultiClient:
    """Connect to **multiple** MCP servers and present them as a single tool surface.

    Tools from all servers are merged into one flat namespace.  If two
    servers advertise the same tool name, the later server's definition
    wins (and a warning is embedded in the tool description noting the
    override).

    Routing is O(1): an internal ``dict[tool_name → server_index]`` maps
    each tool back to its origin server for ``call_tool`` dispatch.

    Parameters
    ----------
    configs:
        One :class:`~ractogateway.mcp._models.MCPClientConfig` per server.
        At least one config is required.
    """

    def __init__(self, configs: list[MCPClientConfig]) -> None:
        if not configs:
            raise ValueError("MCPMultiClient requires at least one MCPClientConfig.")
        self._configs: list[MCPClientConfig] = list(configs)
        # Populated on __aenter__:
        self._clients: list[RactoMCPClient] = []
        self._tool_server_idx: dict[str, int] = {}  # tool_name → client index
        self._schemas: dict[str, ToolSchema] = {}
        self._exit_stack: AsyncExitStack | None = None

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> Self:
        if self._exit_stack is not None:
            raise RuntimeError("MCPMultiClient is already connected.")
        clients: list[RactoMCPClient] = []
        origin: dict[str, int] = {}
        schemas: dict[str, ToolSchema] = {}

        # Connections open in sequence: each transport must be entered and exited
        # by this same task.  If one fails, the stack closes those already open.
        async with AsyncExitStack() as stack:
            for idx, config in enumerate(self._configs):
                client = await stack.enter_async_context(RactoMCPClient(config))
                clients.append(client)
                for schema in await client.list_tools():
                    merged = schema
                    if schema.name in origin:
                        # Later server overrides; annotate so users are aware.
                        note = f"{schema.description} [overrides server#{origin[schema.name]}]"
                        merged = schema.model_copy(update={"description": note.strip()})
                    origin[schema.name] = idx
                    schemas[schema.name] = merged
            self._exit_stack = stack.pop_all()

        self._clients, self._tool_server_idx, self._schemas = clients, origin, schemas
        return self

    async def __aexit__(self, *args: object) -> None:
        stack, self._exit_stack = self._exit_stack, None
        self._clients, self._tool_server_idx, self._schemas = [], {}, {}
        if stack is not None:
            await stack.aclose()

    def _require_connected(self) -> None:
        """Raise if the multi-client is not inside an ``async with`` block."""
        if self._exit_stack is None:
            raise RuntimeError(
                "MCPMultiClient is not connected. "
                "Use 'async with MCPMultiClient(configs) as multi:'."
            )

    # ------------------------------------------------------------------
    # Core async API
    # ------------------------------------------------------------------

    async def list_tools(self) -> list[ToolSchema]:
        """Return the merged list of tool schemas from all servers.

        Returns
        -------
        list[ToolSchema]
            Deduplicated (last-server-wins) tool schemas sorted by name.
        """
        self._require_connected()
        return sorted(self._schemas.values(), key=lambda s: s.name)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> MCPToolResult:
        """Call a tool on whichever server originally advertised it.

        Routing is O(1) via the internal ``tool_name → server_index`` map.

        Parameters
        ----------
        name:
            Tool name (must exist in the merged namespace).
        arguments:
            Tool arguments; ``None`` or ``{}`` for parameterless tools.
        idempotency_key:
            See :meth:`~ractogateway.mcp.client.RactoMCPClient.call_tool`.

        Returns
        -------
        MCPToolResult
            Tool output.

        Raises
        ------
        KeyError
            If *name* is not in the merged tool namespace.
        RuntimeError
            If called outside an ``async with`` block.
        """
        self._require_connected()
        if name not in self._tool_server_idx:
            raise KeyError(f"Unknown tool {name!r}. Available: {sorted(self._tool_server_idx)}")
        idx = self._tool_server_idx[name]
        client = self._clients[idx]
        extra = {"idempotency_key": idempotency_key} if idempotency_key else {}
        return await client.call_tool(name, arguments, **extra)

    async def to_registry(self) -> ToolRegistry:
        """Return a merged ``ToolRegistry`` with remote callables.

        Each callable in the registry makes a **fresh** one-shot connection
        to the correct origin server when invoked.  This keeps the registry
        self-contained and usable outside an ``async with`` block.

        Returns
        -------
        ToolRegistry
            Merged registry compatible with all three developer kits.
        """
        self._require_connected()
        registry = ToolRegistry()
        for name, schema in self._schemas.items():
            origin_config = self._configs[self._tool_server_idx[name]]
            fn = _make_remote_callable(name, origin_config)
            registry._tools[name] = schema
            registry._callables[name] = fn
        return registry

    # ------------------------------------------------------------------
    # Sync convenience wrappers
    # ------------------------------------------------------------------

    def list_tools_sync(self) -> list[ToolSchema]:
        """Synchronous wrapper: connect all, list merged tools, disconnect all.

        Raises
        ------
        RuntimeError
            If called from within a running event loop.
        """
        return run_sync(
            lambda: _one_shot_multi_list(self._configs),
            "list_tools_sync() cannot be called from a running event loop.\n"
            "Use 'async with MCPMultiClient(configs) as multi:' and "
            "'await multi.list_tools()' instead.",
        )

    def to_registry_sync(self) -> ToolRegistry:
        """Synchronous wrapper: connect all, build the merged registry, disconnect all.

        Raises
        ------
        RuntimeError
            If called from within a running event loop.
        """
        return run_sync(
            lambda: _one_shot_multi_registry(self._configs),
            "to_registry_sync() cannot be called from a running event loop.\n"
            "Use 'async with MCPMultiClient(configs) as multi:' and "
            "'await multi.to_registry()' instead.",
        )

    def call_tool_sync(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPToolResult:
        """Synchronous wrapper: connect all, call tool, disconnect all.

        Raises
        ------
        RuntimeError
            If called from within a running event loop.
        """
        return run_sync(
            lambda: _one_shot_multi_call(self._configs, name, arguments),
            "call_tool_sync() cannot be called from a running event loop.\n"
            "Use 'async with MCPMultiClient(configs) as multi:' and "
            "'await multi.call_tool(name, args)' instead.",
        )

    # ------------------------------------------------------------------
    # Informational
    # ------------------------------------------------------------------

    @property
    def tool_names(self) -> list[str]:
        """Sorted list of all tool names across all servers."""
        return sorted(self._schemas)

    @property
    def server_count(self) -> int:
        """Number of configured MCP servers."""
        return len(self._configs)

    def __len__(self) -> int:
        """Total number of unique tools across all servers."""
        return len(self._schemas)

    def __contains__(self, name: str) -> bool:
        """``True`` if *name* exists in the merged tool namespace."""
        return name in self._schemas

    def __repr__(self) -> str:
        return f"MCPMultiClient(servers={self.server_count}, tools={len(self)})"

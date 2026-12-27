"""MCPAgent — agentic tool-execution loop for OpenAI, Google, and Anthropic kits.

``MCPAgent`` bridges the gap between an LLM developer kit and a
:class:`~ractogateway.tools.registry.ToolRegistry` (populated from one or
more MCP servers) by running the full agentic loop automatically:

.. code-block:: text

    LLM call
       │
       ├─ finish_reason == "tool_call"  ──►  execute all tool calls
       │                                         │
       │                                         └──► append results as
       │                                              user follow-up
       │
       └─ finish_reason != "tool_call"  ──►  return final LLMResponse

The loop repeats up to *max_turns* times to prevent infinite recursion.

Works with all three provider developer kits — the kit is duck-typed via a
lightweight ``_ChatKitProtocol`` so no provider package is needed at
import time.

Usage
-----
::

    from ractogateway.openai_developer_kit import OpenAIDeveloperKit
    from ractogateway.mcp import MCPAgent, MCPClientConfig, RactoMCPClient
    from ractogateway._models.chat import ChatConfig

    # Build a ToolRegistry from an MCP server
    config = MCPClientConfig(transport="stdio", command="python",
                             args=["-m", "my_server"])
    registry = RactoMCPClient(config).to_registry_sync()   # one-shot fetch

    # Or build the registry async:
    # async with RactoMCPClient(config) as c:
    #     registry = await c.to_registry()

    kit   = OpenAIDeveloperKit(model="gpt-4o")
    agent = MCPAgent(kit, registry, max_turns=8)

    response = agent.run(
        ChatConfig(user_message="What is the weather in Tokyo and London?")
    )
    print(response.content)

Same code works for Google and Anthropic::

    from ractogateway.google_developer_kit import GoogleDeveloperKit
    kit = GoogleDeveloperKit(model="gemini-2.0-flash")
    agent = MCPAgent(kit, registry)

    from ractogateway.anthropic_developer_kit import AnthropicDeveloperKit
    kit = AnthropicDeveloperKit(model="claude-opus-4-6")
    agent = MCPAgent(kit, registry)
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

from ractogateway._models.chat import ChatConfig, Message, MessageRole
from ractogateway._tool_runtime import (
    DEFAULT_TOOL_TIMEOUT_S,
    build_tool_followup_user_message,
)
from ractogateway._tool_runtime import (
    execute_tool_calls_async as _execute_tool_calls_async,
)
from ractogateway._tool_runtime import (
    execute_tool_calls_sync as _execute_tool_calls_sync,
)
from ractogateway.adapters.base import FinishReason, LLMResponse, accumulate_response
from ractogateway.mcp._compat import run_sync
from ractogateway.mcp._models import MCPClientConfig
from ractogateway.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Duck-typed kit protocol — no provider SDK imported here
# ---------------------------------------------------------------------------


@runtime_checkable
class _ChatKitProtocol(Protocol):
    """Minimal interface expected of any developer kit."""

    def chat(self, config: ChatConfig) -> LLMResponse:
        """Synchronous chat completion."""
        ...

    async def achat(self, config: ChatConfig) -> LLMResponse:
        """Asynchronous chat completion."""
        ...


# ---------------------------------------------------------------------------
# MCPAgent
# ---------------------------------------------------------------------------


class MCPAgent:
    """Agentic tool-execution loop compatible with all three developer kits.

    Runs the LLM → tool-call → execute → continue loop automatically,
    returning the final :class:`~ractogateway.adapters.base.LLMResponse` once
    the LLM produces a non-tool response or *max_turns* is reached.

    Parameters
    ----------
    kit:
        Any developer kit with ``chat()`` / ``achat()`` methods:
        :class:`~ractogateway.openai_developer_kit.OpenAIDeveloperKit`,
        :class:`~ractogateway.google_developer_kit.GoogleDeveloperKit`,
        or :class:`~ractogateway.anthropic_developer_kit.AnthropicDeveloperKit`.
    registry:
        Tool registry containing callables for each tool the LLM can call.
        Typically populated via :meth:`~ractogateway.mcp.client.RactoMCPClient.to_registry` or
        :meth:`~ractogateway.mcp.multi_client.MCPMultiClient.to_registry`.
    max_turns:
        Maximum number of tool-call rounds before the loop stops and
        returns the last response.  Prevents infinite recursion.
    tool_timeout:
        Seconds each tool call may take in ``arun`` (``None`` = no limit).
        In ``run``, bound remote calls with ``MCPClientConfig(timeout=...)``.

    Example
    -------
    ::

        from ractogateway.openai_developer_kit import OpenAIDeveloperKit
        from ractogateway.mcp import MCPAgent, RactoMCPClient, MCPClientConfig
        from ractogateway._models.chat import ChatConfig

        cfg    = MCPClientConfig(transport="stdio", command="python",
                                 args=["-m", "my_server"])
        reg    = RactoMCPClient(cfg).to_registry_sync()
        kit    = OpenAIDeveloperKit(model="gpt-4o")
        agent  = MCPAgent(kit, reg, max_turns=6)
        result = agent.run(ChatConfig(user_message="Search for recent AI papers"))
        print(result.content)
    """

    def __init__(
        self,
        kit: Any,
        registry: ToolRegistry,
        *,
        max_turns: int = 10,
        tool_timeout: float | None = DEFAULT_TOOL_TIMEOUT_S,
    ) -> None:
        if not isinstance(kit, _ChatKitProtocol):
            raise TypeError(
                f"kit must implement chat() and achat() methods, got {type(kit).__name__!r}.\n"
                "Pass an OpenAIDeveloperKit, GoogleDeveloperKit, or "
                "AnthropicDeveloperKit instance."
            )
        if not isinstance(registry, ToolRegistry):
            raise TypeError(
                f"registry must be a ToolRegistry, got {type(registry).__name__!r}.\n"
                "Use RactoMCPClient(config).to_registry_sync() (not list_tools_sync()) "
                "or 'await client.to_registry()'."
            )
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}.")
        self._kit = kit
        self._registry = registry
        self._max_turns = max_turns
        self._tool_timeout = tool_timeout

    # ------------------------------------------------------------------
    # Classmethod constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_mcp(
        cls,
        kit: Any,
        configs: list[MCPClientConfig],
        *,
        max_turns: int = 10,
        tool_timeout: float | None = DEFAULT_TOOL_TIMEOUT_S,
    ) -> MCPAgent:
        """Build an agent by fetching tools from one or more MCP servers.

        Opens a **one-shot** connection per config, fetches tools, closes
        the connection, and constructs the agent with the merged registry.

        .. note::

           This is a **sync** classmethod; it uses :func:`asyncio.run` and
           therefore **cannot** be called from within a running event loop.
           In async code, build the registry yourself::

               async with MCPMultiClient(configs) as multi:
                   registry = await multi.to_registry()
               agent = MCPAgent(kit, registry)

        Parameters
        ----------
        kit:
            Any RactoGateway developer kit.
        configs:
            MCP server connection configs.
        max_turns:
            Maximum tool-call rounds.
        tool_timeout:
            Seconds each tool call may take in :meth:`~ractogateway.mcp.agent.MCPAgent.arun`.

        Returns
        -------
        MCPAgent
            Ready to call ``run`` or ``arun``.
        """
        from ractogateway.mcp.multi_client import _one_shot_multi_registry

        registry = run_sync(
            lambda: _one_shot_multi_registry(configs),
            "MCPAgent.from_mcp() cannot be called from a running event loop.\n"
            "Build the registry inside 'async with MCPMultiClient(configs) as multi:' with "
            "'await multi.to_registry()' and pass it to MCPAgent() directly.",
        )
        return cls(kit, registry, max_turns=max_turns, tool_timeout=tool_timeout)

    # ------------------------------------------------------------------
    # Shared loop steps
    # ------------------------------------------------------------------

    def _first_config(self, config: ChatConfig) -> ChatConfig:
        # This loop executes the tools, so the kit's own loop must stay off.
        return config.model_copy(update={"tools": self._registry, "auto_execute_tools": False})

    @staticmethod
    def _wants_tools(response: LLMResponse) -> bool:
        return response.finish_reason == FinishReason.TOOL_CALL and bool(response.tool_calls)

    @staticmethod
    def _next_config(
        working: ChatConfig, question: str, response: LLMResponse, results: list[str]
    ) -> ChatConfig:
        """Config for the next turn; the user's question and earlier results stay in history."""
        calls = ", ".join(
            f"{tc.name}({', '.join(f'{k}={v!r}' for k, v in tc.arguments.items())})"
            for tc in response.tool_calls
        )
        # Providers reject empty assistant messages, so always name the calls.
        requested = f"[Requested tools: {calls}]"
        said = f"{response.content}\n{requested}" if response.content else requested
        return working.model_copy(
            update={
                "history": [
                    *working.history,
                    Message(role=MessageRole.USER, content=working.user_message),
                    Message(role=MessageRole.ASSISTANT, content=said),
                ],
                "user_message": build_tool_followup_user_message(
                    original_user_message=question,
                    tool_calls=response.tool_calls,
                    results=results,
                ),
            }
        )

    def _finish(self, response: LLMResponse) -> LLMResponse:
        if self._wants_tools(response):
            logger.warning(
                "MCPAgent stopped after max_turns=%d with tool calls still pending",
                self._max_turns,
            )
        return response

    # ------------------------------------------------------------------
    # Sync agentic loop
    # ------------------------------------------------------------------

    def run(self, config: ChatConfig) -> LLMResponse:
        """Run the agentic loop synchronously.

        Injects the tool registry from this agent into *config* (overriding
        ``config.tools`` if already set).

        Parameters
        ----------
        config:
            Initial chat config.  ``prompt`` must be set here or on the kit.

        Returns
        -------
        LLMResponse
            Final response after tool calls are resolved.
        """
        working = self._first_config(config)
        response: LLMResponse = self._kit.chat(working)
        for _ in range(self._max_turns):
            if not self._wants_tools(response):
                break
            results = _execute_tool_calls_sync(response.tool_calls, self._registry)
            working = self._next_config(working, config.user_message, response, results)
            following: LLMResponse = self._kit.chat(working)
            response = accumulate_response(response, following.model_copy())
        return self._finish(response)

    # ------------------------------------------------------------------
    # Async agentic loop
    # ------------------------------------------------------------------

    async def arun(self, config: ChatConfig) -> LLMResponse:
        """Run the agentic loop asynchronously.

        Tool calls from one turn run concurrently.  Sync callables, including
        the remote ones from ``to_registry()``, run in worker threads so the
        event loop is never blocked.

        Parameters
        ----------
        config:
            Initial chat config.

        Returns
        -------
        LLMResponse
            Final response after tool calls are resolved.
        """
        working = self._first_config(config)
        response: LLMResponse = await self._kit.achat(working)
        for _ in range(self._max_turns):
            if not self._wants_tools(response):
                break
            results = await _execute_tool_calls_async(
                response.tool_calls, self._registry, timeout=self._tool_timeout
            )
            working = self._next_config(working, config.user_message, response, results)
            following: LLMResponse = await self._kit.achat(working)
            response = accumulate_response(response, following.model_copy())
        return self._finish(response)

    # ------------------------------------------------------------------
    # Informational
    # ------------------------------------------------------------------

    @property
    def registry(self) -> ToolRegistry:
        """The :class:`~ractogateway.tools.registry.ToolRegistry` used by this agent."""
        return self._registry

    @property
    def max_turns(self) -> int:
        """Maximum number of tool-call rounds per ``run`` call."""
        return self._max_turns

    def __repr__(self) -> str:
        kit_name = type(self._kit).__name__
        return (
            f"MCPAgent(kit={kit_name!r}, tools={len(self._registry)}, max_turns={self._max_turns})"
        )

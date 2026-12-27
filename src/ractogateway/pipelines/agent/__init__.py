"""AgentPipeline — autonomous ReAct agent with pluggable tools.

Exports
-------
AgentPipeline
    Sync ``run()`` + async ``arun()`` ReAct loop.
AsyncAgentPipeline
    Async-only wrapper suitable for FastAPI / async servers.
AgentResult, AgentStep, AgentUsage, StopReason
    Result and step models.
AgentRateLimitExceededError
    Raised when the rate limiter blocks a run.

Tool factories (for advanced use)
----------------------------------
make_finish_tool, make_rag_tool, make_rag_tool_async, make_sql_tool,
make_http_tool, make_memory_tools
    Pre-built tool factories used internally; exposed for custom wiring.
ToolExecutor
    Low-level sync / async tool runner.

Install
-------
No extra dependencies required for the core agent.
HTTP tool requires ``httpx``::

    pip install ractogateway[pipelines-agent-http]
"""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ._checkpoint import CheckpointStore, FileCheckpointStore, InMemoryCheckpointStore
    from ._executor import (
        FINISH_TOOL,
        ToolExecutor,
        make_finish_tool,
        make_http_tool,
        make_memory_tools,
        make_rag_tool,
        make_rag_tool_async,
        make_sql_tool,
    )
    from ._handoff import make_agent_tool
    from ._models import (
        AgentRateLimitExceededError,
        AgentResult,
        AgentStep,
        AgentUsage,
        StopReason,
    )
    from .pipeline import AgentPipeline, AsyncAgentPipeline
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.pipelines.agent._checkpoint": (
                "CheckpointStore",
                "FileCheckpointStore",
                "InMemoryCheckpointStore",
            ),
            "ractogateway.pipelines.agent._executor": (
                "FINISH_TOOL",
                "ToolExecutor",
                "make_finish_tool",
                "make_http_tool",
                "make_memory_tools",
                "make_rag_tool",
                "make_rag_tool_async",
                "make_sql_tool",
            ),
            "ractogateway.pipelines.agent._handoff": ("make_agent_tool",),
            "ractogateway.pipelines.agent._models": (
                "AgentRateLimitExceededError",
                "AgentResult",
                "AgentStep",
                "AgentUsage",
                "StopReason",
            ),
            "ractogateway.pipelines.agent.pipeline": ("AgentPipeline", "AsyncAgentPipeline"),
        },
    )


__all__ = [
    # Main classes
    "AgentPipeline",
    "AsyncAgentPipeline",
    # Models
    "AgentResult",
    "AgentStep",
    "AgentUsage",
    "StopReason",
    # Exceptions
    "AgentRateLimitExceededError",
    "CheckpointStore",
    "FileCheckpointStore",
    "InMemoryCheckpointStore",
    # Tool factories (advanced)
    "FINISH_TOOL",
    "ToolExecutor",
    "make_agent_tool",
    "make_finish_tool",
    "make_http_tool",
    "make_memory_tools",
    "make_rag_tool",
    "make_rag_tool_async",
    "make_sql_tool",
]

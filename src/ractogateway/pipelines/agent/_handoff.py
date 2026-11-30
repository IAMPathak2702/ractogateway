"""Multi-agent handoffs — let one agent delegate work to specialist agents.

Each specialist becomes a tool of a supervisor agent::

    from ractogateway.pipelines.agent import AgentPipeline, make_agent_tool

    researcher = AgentPipeline(cheap_kit, rag_pipeline=rag)
    analyst = AgentPipeline(strong_kit, sql_pipeline=sql)

    supervisor = AgentPipeline(
        strong_kit,
        tools=[
            make_agent_tool(researcher, "ask_researcher",
                            "Find facts in the company documents."),
            make_agent_tool(analyst, "ask_analyst",
                            "Answer questions that need numbers from the database."),
        ],
    )
    result = supervisor.run("Compare Q3 revenue with what the board deck promised.")

The supervisor decides when to hand off and what to ask; each specialist
runs its own ReAct loop with its own tools and model, and its final answer
comes back as the tool observation.  Sub-agents can supervise others, so
handoffs nest to any depth.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_TOOL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def make_agent_tool(
    agent: Any,
    name: str,
    description: str,
    *,
    max_steps: int | None = None,
    include_trace: bool = False,
) -> Callable[[str], str]:
    """Wrap an :class:`~ractogateway.pipelines.agent.AgentPipeline` as a tool.

    Parameters
    ----------
    agent:
        The specialist agent (anything with ``run(goal, **kw) -> AgentResult``).
    name:
        Tool name the supervisor calls, e.g. ``"ask_researcher"``.
    description:
        One line telling the supervisor what this specialist is for.
    max_steps:
        Optional step cap for each delegated task.
    include_trace:
        Append the specialist's tool calls to the observation, so the
        supervisor can see how the answer was reached.

    Returns
    -------
    Callable[[str], str]
        ``tool(task) -> answer``, ready for ``AgentPipeline(tools=[...])``.
    """
    if not _TOOL_NAME.match(name):
        raise ValueError(f"Invalid tool name {name!r}: use letters, digits and '_'.")
    if not description.strip():
        raise ValueError("description must say what the specialist agent is for.")

    def delegate(task: str) -> str:
        kwargs: dict[str, Any] = {}
        if max_steps is not None:
            kwargs["max_steps"] = max_steps
        result = agent.run(task, **kwargs)
        if result.succeeded():
            answer = str(result.final_answer)
        else:
            reason = getattr(result.stop_reason, "value", result.stop_reason)
            detail = f": {result.error}" if result.error else ""
            answer = f"The {name} agent did not finish ({reason}{detail})."
        if include_trace:
            calls = [f"{tool}({args})" for tool, args in result.get_tool_calls()]
            if calls:
                answer += "\n\nSteps taken: " + "; ".join(calls)
        return answer

    delegate.__name__ = name
    delegate.__qualname__ = name
    delegate.__doc__ = description.strip().splitlines()[0]
    delegate.__tool_name__ = name  # type: ignore[attr-defined]
    return delegate


__all__ = ["make_agent_tool"]

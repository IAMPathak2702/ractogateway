"""Durable agent runs (checkpoint / resume) and multi-agent handoffs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ractogateway.adapters.base import LLMResponse
from ractogateway.pipelines.agent import (
    AgentPipeline,
    AsyncAgentPipeline,
    FileCheckpointStore,
    InMemoryCheckpointStore,
    StopReason,
    make_agent_tool,
)
from ractogateway.pipelines.agent._checkpoint import validate_run_id


def _call(tool: str, **tool_input: Any) -> str:
    return json.dumps({"thought": f"use {tool}", "tool_name": tool, "tool_input": tool_input})


class ScriptedKit:
    """Returns scripted replies; an Exception in the script is raised instead."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls = 0

    def _next(self) -> LLMResponse:
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(content=item, usage={"prompt_tokens": 10, "completion_tokens": 5})

    def chat(self, config: Any) -> LLMResponse:
        return self._next()

    async def achat(self, config: Any) -> LLMResponse:
        return self._next()


class Counter:
    def __init__(self) -> None:
        self.adds = 0

    def add(self, a: int, b: int) -> str:
        """Add two integers."""
        self.adds += 1
        return str(a + b)


class TestCheckpointStores:
    def test_in_memory_roundtrip(self) -> None:
        store = InMemoryCheckpointStore()
        store.save("r1", {"goal": "g", "n": 1})
        assert store.load("r1") == {"goal": "g", "n": 1}
        assert store.run_ids() == ["r1"]
        store.delete("r1")
        assert store.load("r1") is None

    def test_file_roundtrip(self, tmp_path: Path) -> None:
        store = FileCheckpointStore(tmp_path / "runs")
        store.save("job-1", {"goal": "g"})
        assert (tmp_path / "runs" / "job-1.json").exists()
        assert store.load("job-1") == {"goal": "g"}
        store.delete("job-1")
        store.delete("job-1")  # idempotent
        assert store.run_ids() == []

    @pytest.mark.parametrize("bad", ["", "../escape", "a/b", "..", "x" * 200, "white space"])
    def test_unsafe_run_ids_rejected(self, bad: str) -> None:
        with pytest.raises(ValueError):
            validate_run_id(bad)


class TestDurableRuns:
    def test_crash_then_resume_without_rerunning_tools(self) -> None:
        store = InMemoryCheckpointStore()
        counter = Counter()

        crashing = ScriptedKit([_call("add", a=1, b=2), RuntimeError("process died")])
        agent = AgentPipeline(crashing, tools=[counter.add], checkpoint_store=store)
        with pytest.raises(RuntimeError):
            agent.run("add 1 and 2", run_id="job-1")
        assert counter.adds == 1
        saved = store.load("job-1")
        assert saved is not None
        assert saved["step_num"] == 1
        assert saved["steps"][0]["tool_name"] == "add"

        fresh = ScriptedKit([_call("finish", answer="3")])
        resumed = AgentPipeline(fresh, tools=[counter.add], checkpoint_store=store)
        result = resumed.resume("job-1")
        assert result.final_answer == "3"
        assert result.stop_reason is StopReason.FINISHED
        assert counter.adds == 1  # the finished tool call was not repeated
        assert [s.tool_name for s in result.steps] == ["add", "finish"]
        assert result.usage.steps_taken == 2
        assert store.load("job-1") is None  # cleaned up after success

    def test_safe_mode_error_keeps_checkpoint(self) -> None:
        store = InMemoryCheckpointStore()
        kit = ScriptedKit([_call("add", a=1, b=1), RuntimeError("boom")])
        agent = AgentPipeline(kit, tools=[Counter().add], checkpoint_store=store, safe_mode=True)
        result = agent.run("goal", run_id="r")
        assert result.stop_reason is StopReason.ERROR
        assert store.load("r") is not None

    def test_goal_mismatch_rejected(self) -> None:
        store = InMemoryCheckpointStore()
        store.save(
            "r",
            {
                "goal": "other",
                "usage": {},
                "steps": [],
                "consecutive_errors": 0,
                "seen_calls": {},
                "step_cap": 5,
                "step_num": 0,
            },
        )
        agent = AgentPipeline(ScriptedKit([]), checkpoint_store=store)
        with pytest.raises(ValueError, match="different goal"):
            agent.run("goal", run_id="r")

    def test_resume_errors(self) -> None:
        with pytest.raises(ValueError, match="checkpoint_store"):
            AgentPipeline(ScriptedKit([])).resume("r")
        with pytest.raises(KeyError):
            AgentPipeline(ScriptedKit([]), checkpoint_store=InMemoryCheckpointStore()).resume("r")

    def test_no_run_id_means_no_checkpoint(self) -> None:
        store = InMemoryCheckpointStore()
        agent = AgentPipeline(ScriptedKit([_call("finish", answer="x")]), checkpoint_store=store)
        assert agent.run("g").final_answer == "x"
        assert store.run_ids() == []

    async def test_async_resume(self, tmp_path: Path) -> None:
        store = FileCheckpointStore(tmp_path)
        counter = Counter()
        agent = AsyncAgentPipeline(
            ScriptedKit([_call("add", a=2, b=2), RuntimeError("die")]),
            tools=[counter.add],
            checkpoint_store=store,
        )
        with pytest.raises(RuntimeError):
            await agent.run("add 2 and 2", run_id="a1")
        agent2 = AsyncAgentPipeline(
            ScriptedKit([_call("finish", answer="4")]), tools=[counter.add], checkpoint_store=store
        )
        result = await agent2.resume("a1")
        assert result.final_answer == "4"
        assert counter.adds == 1


class TestHandoff:
    def test_supervisor_delegates_to_specialist(self) -> None:
        specialist = AgentPipeline(ScriptedKit([_call("finish", answer="Paris")]))
        tool = make_agent_tool(specialist, "ask_geographer", "Answers geography questions.")
        supervisor = AgentPipeline(
            ScriptedKit(
                [
                    _call("ask_geographer", task="Capital of France?"),
                    _call("finish", answer="It is Paris."),
                ]
            ),
            tools=[tool],
        )
        assert "ask_geographer" in supervisor.registered_tools
        assert "Answers geography questions." in supervisor.system_prompt
        result = supervisor.run("What is the capital of France?")
        assert result.final_answer == "It is Paris."
        assert result.steps[0].observation == "Paris"

    def test_failed_specialist_reports_reason(self) -> None:
        specialist = AgentPipeline(
            ScriptedKit([_call("add", a=1, b=1)] * 3), tools=[Counter().add]
        )
        tool = make_agent_tool(
            specialist, "ask_math", "Does math.", max_steps=1, include_trace=True
        )
        observation = tool("1+1")
        assert "did not finish" in observation
        assert "max_steps" in observation
        assert "add(" in observation

    @pytest.mark.parametrize(("name", "desc"), [("bad name", "x"), ("ok_name", "  ")])
    def test_validation(self, name: str, desc: str) -> None:
        with pytest.raises(ValueError):
            make_agent_tool(object(), name, desc)

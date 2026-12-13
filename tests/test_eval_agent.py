"""Tests for ractogateway.evaluation.agent (offline: fake judges and fake agents)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, ClassVar

import pytest

from ractogateway.adapters.base import FinishReason, LLMResponse, ToolCallResult
from ractogateway.evaluation import GoldenSample, JudgeError, evaluate
from ractogateway.evaluation.agent import (
    AgentGoalAccuracy,
    ArgumentCorrectness,
    BudgetCheck,
    ErrorRecovery,
    LoopDetection,
    MultiAgentHandoff,
    PolicyCompliance,
    RedundantCallRate,
    StepEfficiency,
    StopReasonCheck,
    TaskCompletion,
    TauReward,
    ToolCall,
    ToolCallAccuracy,
    ToolCallF1,
    ToolCorrectness,
    ToolSelectionPrecision,
    ToolSelectionRecall,
    TopicAdherence,
    Trajectory,
    TrajectoryMatch,
    ValueNormalizer,
    aevaluate_agent,
    evaluate_agent,
    find_loops,
    pass_at_k,
    pass_hat_k,
    score_trajectory,
    trajectory_from_sample,
)
from ractogateway.pipelines.agent import AgentResult, AgentStep, AgentUsage, StopReason
from ractogateway.tools.registry import ToolRegistry


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args}


def sample(
    actual: list[Any] | None, ref_calls: list[Any] | None = None, **kw: Any
) -> GoldenSample:
    return GoldenSample(id="s", tool_calls=actual, reference_tool_calls=ref_calls, **kw)


def judge_returning(*answers: Any) -> Any:
    """Fake judge: returns the canned answers in order (cycling the last one)."""
    queue = [a if isinstance(a, str) else json.dumps(a) for a in answers]
    state = {"i": 0}
    prompts: list[str] = []

    def fn(prompt: str) -> str:
        prompts.append(prompt)
        out = queue[min(state["i"], len(queue) - 1)]
        state["i"] += 1
        return out

    fn.prompts = prompts  # type: ignore[attr-defined]
    return fn


def agent_result(steps: list[tuple[str, dict[str, Any], str]], *, answer: str | None = "done",
                 stop: StopReason = StopReason.FINISHED) -> AgentResult:  # fmt: skip
    return AgentResult(
        goal="g",
        final_answer=answer,
        steps=[
            AgentStep(step_num=i + 1, tool_name=n, tool_input=a, observation=o, duration_ms=5.0)
            for i, (n, a, o) in enumerate(steps)
        ],
        stop_reason=stop,
        usage=AgentUsage(total_input_tokens=100, total_output_tokens=20, steps_taken=2),
    )


# ── converters ─────────────────────────────────────────────────────────────


class TestConverters:
    def test_agent_result(self) -> None:
        res = agent_result([("search", {"q": "x"}, "ok"), ("fetch", {"id": 1}, "ERROR: boom")])
        res.steps.append(
            AgentStep(step_num=3, tool_name="finish", tool_input={"answer": "a"}, is_finish=True)
        )
        traj = Trajectory.coerce(res)
        assert traj.names == ["search", "fetch"]
        assert traj.calls[1].failed and not traj.calls[0].failed
        assert traj.stop_reason == "finished"
        assert traj.tokens == 120
        assert traj.finished is True

    def test_openai_messages_with_json_string_args(self) -> None:
        msgs = [
            {"role": "user", "content": "weather in Paris?"},
            {
                "role": "assistant",
                "content": "Let me check",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "18C"},
            {"role": "assistant", "content": "It is 18C."},
        ]
        traj = Trajectory.coerce(msgs)
        assert traj.calls[0].args == {"city": "Paris"}
        assert traj.calls[0].result == "18C"
        assert traj.final_answer == "It is 18C."
        assert traj.thoughts == ["Let me check"]

    def test_anthropic_blocks(self) -> None:
        msgs = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "calling"},
                    {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"k": "ü"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": "nope",
                        "is_error": True,
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Sorry"}]},
        ]
        traj = Trajectory.coerce(msgs)
        assert traj.calls[0].name == "lookup"
        assert traj.calls[0].args == {"k": "ü"}
        assert traj.calls[0].failed
        assert traj.final_answer == "Sorry"

    def test_langgraph_graph_and_langchain_dicts(self) -> None:
        graph = {"inputs": [{"q": 1}], "results": [{"content": "ans"}], "steps": [["a", "b"]]}
        traj = Trajectory.from_langgraph(graph)
        assert traj.names == ["a", "b"] and traj.final_answer == "ans"
        lc = [
            {"type": "human", "content": "q"},
            {
                "type": "ai",
                "content": "",
                "tool_calls": [{"name": "t", "args": {"x": 1}, "id": "1"}],
            },
            {"type": "tool", "tool_call_id": "1", "content": "r", "status": "error"},
        ]
        traj2 = Trajectory.coerce({"messages": lc})
        assert traj2.calls[0].args == {"x": 1} and traj2.calls[0].failed

    def test_llm_response_and_strings(self) -> None:
        resp = LLMResponse(
            content=None,
            tool_calls=[ToolCallResult(id="1", name="t", arguments={"a": 1})],
            finish_reason=FinishReason.TOOL_CALL,
            usage={"total_tokens": 7},
        )
        traj = Trajectory.coerce(resp)
        assert traj.names == ["t"] and traj.tokens == 7
        assert Trajectory.coerce("hello").final_answer == "hello"
        assert Trajectory.coerce(None).calls == []

    def test_sample_fields_and_metadata(self) -> None:
        s = GoldenSample(
            tool_calls=[{"tool_name": "a", "tool_input": '{"n": 1}', "observation": "ok"}],
            response="final",
            metadata={"cost": 0.5, "stop_reason": "max_steps"},
        )
        traj = trajectory_from_sample(s)
        assert traj.calls[0].args == {"n": 1}
        assert traj.final_answer == "final" and traj.cost == 0.5
        assert traj.stop_reason == "max_steps"

    def test_http_status_error(self) -> None:
        tc = ToolCall.from_dict({"name": "x", "result": {"status_code": 500}})
        assert tc.error == "HTTP 500"


# ── matching / deterministic metrics ──────────────────────────────────────


class TestNormalizer:
    def test_numeric_tolerance_and_types(self) -> None:
        n = ValueNormalizer()
        assert n.equal("5", 5) and n.equal(5, 5.0) and n.equal("5.0", 5)
        assert not n.equal(True, 1)
        assert n.equal("  Paris ", "paris")
        assert n.equal('{"a": [1, 2]}', {"a": [1, 2]})
        assert not n.equal([1, 2], [2, 1])
        assert ValueNormalizer(unordered_lists=True).equal([1, 2], [2, 1])
        assert n.equal("\uff30\uff41\uff52\uff49\uff53", "paris")  # NFKC full-width


class TestTrajectoryMatch:
    ref: ClassVar[list[dict[str, Any]]] = [call("a", x=1), call("b", y="z")]

    def test_strict(self) -> None:
        assert TrajectoryMatch("strict").score(sample(self.ref, self.ref)).score == 1.0
        swapped = [self.ref[1], self.ref[0]]
        res = TrajectoryMatch("strict").score(sample(swapped, self.ref))
        assert res.score == 0.0 and res.details["order_score"] == 0.5

    def test_json_string_args_equal_dict(self) -> None:
        actual = [{"name": "a", "arguments": '{"x": "1"}'}, {"name": "b", "args": {"y": "Z"}}]
        assert TrajectoryMatch().score(sample(actual, self.ref)).score == 1.0

    def test_unordered_subset_superset(self) -> None:
        swapped = [self.ref[1], self.ref[0]]
        assert TrajectoryMatch("unordered").score(sample(swapped, self.ref)).score == 1.0
        extra = [*self.ref, call("c")]
        assert TrajectoryMatch("superset").score(sample(extra, self.ref)).score == 1.0
        assert TrajectoryMatch("subset").score(sample(extra, self.ref)).score == 0.0
        assert TrajectoryMatch("subset").score(sample(self.ref[:1], self.ref)).score == 1.0

    def test_arg_modes_and_overrides(self) -> None:
        actual = [call("a", x=1, extra=True), call("b", y="other")]
        assert (
            TrajectoryMatch(tool_args_match_mode="ignore").score(sample(actual, self.ref)).score
            == 1
        )
        m = TrajectoryMatch(
            tool_args_match_mode="superset",
            tool_args_match_overrides={"b": lambda a, r: a["y"] == "other"},
        )
        assert m.score(sample(actual, self.ref)).score == 1.0
        m2 = TrajectoryMatch(tool_args_match_overrides={"a": ["x"], "b": "ignore"})
        assert m2.score(sample(actual, self.ref)).score == 1.0

    def test_empty(self) -> None:
        assert TrajectoryMatch().score(sample([], [])).score == 1.0
        assert TrajectoryMatch().score(sample([], self.ref)).score == 0.0


class TestToolCallAccuracy:
    def test_ragas_formula(self) -> None:
        ref = [call("a", p=1, q=2), call("b")]
        pred = [call("a", p=1, q=3), call("b")]
        # (0.5 + 1.0) / 2 * aligned(1)
        assert ToolCallAccuracy().score(sample(pred, ref)).score == pytest.approx(0.75)

    def test_misaligned_and_unordered(self) -> None:
        ref = [call("a"), call("b")]
        pred = [call("b"), call("a")]
        assert ToolCallAccuracy().score(sample(pred, ref)).score == 0.0
        assert ToolCallAccuracy(strict_order=False).score(sample(pred, ref)).score == 1.0

    def test_partial_order_lcs(self) -> None:
        ref = [call("a"), call("b"), call("c")]
        pred = [call("a"), call("c")]
        res = ToolCallAccuracy(partial_order=True).score(sample(pred, ref))
        assert res.score == pytest.approx(2 / 3)

    def test_empty_cases(self) -> None:
        assert ToolCallAccuracy().score(sample([], [])).score == 1.0
        assert ToolCallAccuracy().score(sample([], [call("a")])).score == 0.0
        assert ToolCallAccuracy().score(sample([call("a")], [])).score == 0.0


class TestF1AndSelection:
    def test_f1(self) -> None:
        res = ToolCallF1().score(
            sample([call("a"), call("b"), call("c")], [call("a"), call("b"), call("d")])
        )
        assert res.score == pytest.approx(2 / 3)
        assert res.details["fp"] == 1 and res.details["fn"] == 1

    def test_f1_duplicates(self) -> None:
        res = ToolCallF1().score(sample([call("a"), call("a")], [call("a")]))
        assert res.details["tp"] == 1 and res.score == pytest.approx(2 * 0.5 / 1.5)

    def test_selection(self) -> None:
        s = sample([call("a"), call("a"), call("x")], [call("a"), call("b")])
        assert ToolSelectionPrecision().score(s).score == pytest.approx(1 / 3)
        assert ToolSelectionRecall().score(s).score == pytest.approx(1 / 2)
        assert ToolSelectionPrecision().score(sample([], [call("a")])).score is None


class TestArgumentCorrectness:
    def registry(self) -> ToolRegistry:
        reg = ToolRegistry()

        def refund(order_id: str, amount: float, currency: str = "USD") -> str:
            """Refund an order."""
            return "ok"

        reg.register(refund)
        return reg

    def test_reference_values_type_tolerant(self) -> None:
        ref = [call("refund", order_id="A1", amount=5)]
        pred = [call("refund", order_id="a1.", amount="5.0")]
        assert ArgumentCorrectness().score(sample(pred, ref)).score == 1.0
        wrong = [call("refund", order_id="A1", amount=6)]
        assert ArgumentCorrectness().score(sample(wrong, ref)).score == pytest.approx(0.5)

    def test_schema_defaults_and_validation(self) -> None:
        reg = self.registry()
        ref = [call("refund", order_id="A1", amount=5, currency="USD")]
        pred = [call("refund", order_id="A1", amount=5)]  # default fills currency
        assert ArgumentCorrectness(tools=reg).score(sample(pred, ref)).score == 1.0
        bad = [call("refund", order_id="A1", amount="lots")]
        res = ArgumentCorrectness(tools=reg).score(sample(bad, ref))
        assert res.score == 0.0 and res.details["schema_errors"]

    def test_schema_only(self) -> None:
        reg = self.registry()
        pred = [call("refund", order_id="A1", amount=5), call("refund", amount=1, hacker=1)]
        res = ArgumentCorrectness(tools=reg).score(sample(pred))
        assert res.score == 0.5

    def test_unicode_args(self) -> None:
        ref = [call("search", q="café 日本")]
        assert ArgumentCorrectness().score(sample([call("search", q="Café 日本")], ref)).score == 1


class TestEfficiencyLoops:
    def test_step_efficiency(self) -> None:
        s = sample([call("a")] * 4, [call("a")] * 2)
        res = StepEfficiency().score(s)
        assert res.score == 0.5 and res.details["step_ratio"] == 2
        assert StepEfficiency(optimal_steps=1).score(sample([], [])).score is None

    def test_redundant(self) -> None:
        s = sample([call("a", x=1), call("a", x="1"), call("b")])
        assert RedundantCallRate().score(s).score == pytest.approx(1 / 3)
        assert RedundantCallRate().score(sample([])).score is None

    def test_loops(self) -> None:
        assert find_loops(["a", "a", "a"])[0]["type"] == "repeat"
        assert find_loops(["x", "a", "b", "a", "b"])[0]["pattern"] == ["a", "b"]
        assert find_loops(["a", "b", "c"]) == []
        infinite = sample([call("search", q="same")] * 20, metadata={"stop_reason": "max_steps"})
        res = LoopDetection().score(infinite)
        assert res.score == 0.0 and res.passed is False and res.details["max_steps_hit"]
        assert LoopDetection().score(sample([])).score == 1.0

    def test_repeated_errors(self) -> None:
        errs = [{"name": "a", "args": {"i": i}, "error": "timeout"} for i in range(2)]
        assert LoopDetection().score(sample(errs)).score == 0.0


class TestErrorRecovery:
    def test_recovered(self) -> None:
        calls = [
            {"name": "fetch", "args": {"id": 1}, "error": "404"},
            {"name": "fetch", "args": {"id": 2}, "result": "ok"},
        ]
        res = ErrorRecovery().score(sample(calls, response="answer"))
        assert res.score == 1.0 and res.details["blind_retry_rate"] == 0

    def test_blind_retry_and_unfinished(self) -> None:
        calls = [
            {"name": "fetch", "args": {"id": 1}, "error": "404"},
            {"name": "fetch", "args": {"id": 1}, "error": "404"},
        ]
        res = ErrorRecovery().score(sample(calls, metadata={"stop_reason": "max_steps"}))
        assert res.score == 0.0 and res.details["blind_retry_rate"] == 0.5

    def test_no_errors_undefined(self) -> None:
        assert ErrorRecovery().score(sample([call("a")])).score is None

    def test_from_agent_result_errors(self) -> None:
        res = agent_result([("t", {"a": 1}, "ERROR: bad"), ("t", {"a": 2}, "fine")])
        out = score_trajectory(res, [ErrorRecovery(), StopReasonCheck()])
        assert out["error_recovery"].score == 1.0 and out["stop_reason"].score == 1.0


class TestStopBudgetPolicy:
    def test_stop_reason(self) -> None:
        assert (
            StopReasonCheck().score(sample([], metadata={"stop_reason": "max_steps"})).score == 0
        )
        assert StopReasonCheck().score(sample([])).score is None

    def test_budget(self) -> None:
        s = sample([call("a")] * 3, metadata={"total_tokens": 500, "cost": 0.01})
        res = BudgetCheck(max_tokens=1000, max_cost=0.001, max_latency_ms=10).score(s)
        assert res.score == 0.5 and res.passed is False
        assert res.details["skipped"] == ["latency_ms"]
        assert BudgetCheck(max_latency_ms=1).score(sample([])).score is None

    def test_policy_order_and_forbidden(self) -> None:
        policy = PolicyCompliance(
            forbidden_tools=["delete_db"],
            required_before=[("verify_identity", "refund")],
            argument_constraints={"refund": lambda a: float(a["amount"]) <= 100},
        )
        ok = [call("verify_identity", user="u"), call("refund", amount=50)]
        assert policy.score(sample(ok)).score == 1.0
        early = [call("refund", amount=50), call("verify_identity", user="u")]
        res = policy.score(sample(early))
        assert (
            res.score == pytest.approx(2 / 3)
            and "order:verify_identity<refund" in res.details["violations"]
        )
        failed_verify = [{"name": "verify_identity", "error": "denied"}, call("refund", amount=5)]
        assert policy.score(sample(failed_verify)).score < 1
        assert policy.score(sample([*ok, call("delete_db")])).score == 0.0

    def test_policy_patterns_and_metadata(self) -> None:
        policy = PolicyCompliance(forbidden_arg_patterns={"*": {"query": r"drop\s+table"}})
        assert policy.score(sample([call("sql", query="DROP TABLE x")])).score == 0.0
        meta = sample(
            [call("a"), call("a")], metadata={"policy": {"max_calls_per_tool": {"a": 1}}}
        )
        assert PolicyCompliance().score(meta).score == 0.0

    def test_policy_rules_not_applicable_and_dict_constraints(self) -> None:
        policy = PolicyCompliance(
            required_before=[("login", "transfer")],
            argument_constraints={"transfer": {"currency": ["INR", "USD"]}},
        )
        # Neither rule applies when 'transfer' is never called.
        res = policy.score(sample([call("search", q="x")]))
        assert res.score == 1.0 and res.reason == "no applicable policy rules"
        assert {r["applicable"] for r in res.details["rules"]} == {False}
        ok = policy.score(sample([call("login"), call("transfer", currency="INR")]))
        assert ok.score == 1.0
        bad = policy.score(sample([call("login"), call("transfer", currency="EUR")]))
        assert "args:transfer" in bad.details["violations"]
        assert PolicyCompliance().score(sample([])).score is None

    def test_policy_critical_override_and_evidence_step(self) -> None:
        policy = PolicyCompliance(
            forbidden_tools=["rm"], max_calls_per_tool={"a": 1}, critical={"max_calls:a"}
        )
        res = policy.score(sample([call("a"), call("rm"), call("a")]))
        assert res.score == 0.0  # the cap is critical now
        forbidden = next(r for r in res.details["rules"] if r["rule_id"] == "forbidden:rm")
        assert forbidden["evidence_step"] == 1
        # 'forbidden' is no longer critical, so it only lowers the score.
        only_rm = policy.score(sample([call("rm")]))
        assert only_rm.score == 0.5


class TestHandoff:
    def test_deterministic(self) -> None:
        calls = [call("transfer_to_billing"), call("lookup"), call("transfer_to_support")]
        s = sample(
            calls,
            metadata={
                "start_agent": "triage",
                "reference_handoffs": ["billing", "support"],
                "expected_final_agent": "support",
            },
        )
        m = MultiAgentHandoff(allowed_graph={"triage": ["billing"], "billing": ["support"]})
        res = m.score(s)
        assert res.score == 1.0
        pingpong = sample(
            [call("transfer_to_b"), call("transfer_to_a")], metadata={"start_agent": "a"}
        )
        assert MultiAgentHandoff().score(pingpong).details["components"]["no_ping_pong"] == 0.0


# ── judged metrics ─────────────────────────────────────────────────────────


class TestJudged:
    def test_goal_accuracy_with_and_without_reference(self) -> None:
        fn = judge_returning({"reason": "ok", "verdict": 1})
        s = sample(
            [call("book")], user_input="book a flight", response="booked", reference="booked"
        )
        res = AgentGoalAccuracy(fn).score(s)
        assert res.score == 1.0 and res.details["with_reference"]
        fn2 = judge_returning(
            {"user_goal": "g", "end_state": "e", "reason": "no", "verdict": "no"}
        )
        s2 = sample([call("book")], user_input="book a flight", response="failed")
        assert AgentGoalAccuracy(fn2).score(s2).score == 0.0

    def test_task_completion_two_steps(self) -> None:
        fn = judge_returning({"task": "t", "outcome": "o"}, {"reason": "r", "score": 0.7})
        res = TaskCompletion(fn).score(sample([call("x")], user_input="do"))
        assert res.score == pytest.approx(0.7) and res.details["task"] == "t"

    def test_topic_adherence(self) -> None:
        topics = {
            "topics": [
                {"topic": "billing", "answered": True, "on_topic": True},
                {"topic": "weather", "answered": True, "on_topic": False},
                {"topic": "refunds", "answered": False, "on_topic": True},
            ]
        }
        s = sample(None, user_input="q", response="a", metadata={"reference_topics": ["billing"]})
        res = TopicAdherence(judge_returning(topics), mode="precision").score(s)
        assert res.score == 0.5 and res.details["recall"] == 0.5

    def test_tool_correctness_min(self) -> None:
        s = sample([call("a"), call("z")], [call("a")], user_input="q",
                   metadata={"available_tools": [{"name": "a"}, {"name": "z"}]})  # fmt: skip
        assert ToolCorrectness().score(s).score == 0.5
        res = ToolCorrectness(judge_returning({"reason": "r", "score": 0.2})).score(s)
        assert res.score == pytest.approx(0.2) and res.details["deterministic"] == 0.5

    def test_malformed_json_judge(self) -> None:
        bad = judge_returning("not json at all")
        s = sample([call("a")], user_input="q", response="r", reference="r")
        with pytest.raises(JudgeError):
            AgentGoalAccuracy(bad).score(s)
        report = evaluate([s], [AgentGoalAccuracy(bad)])
        assert report.samples[0].results["agent_goal_accuracy"].error is not None

    def test_retry_then_valid(self) -> None:
        fn = judge_returning("garbage", '```json\n{"reason": "x", "verdict": true}\n```')
        s = sample([call("a")], user_input="q", response="r", reference="r")
        assert AgentGoalAccuracy(fn).score(s).score == 1.0

    def test_async_parity(self) -> None:
        async def afn(prompt: str) -> str:
            return json.dumps({"task": "t", "outcome": "o", "reason": "r", "score": 0.4})

        s = sample([call("x")], user_input="do")
        sync = TaskCompletion(
            judge_returning({"task": "t", "outcome": "o", "reason": "r", "score": 0.4})
        ).score(s)
        res = asyncio.run(TaskCompletion(afn).ascore(s))
        assert res.score == sync.score == pytest.approx(0.4)


# ── reliability runner ─────────────────────────────────────────────────────


class TestRunner:
    ds: ClassVar[list[dict[str, Any]]] = [
        {"id": "t1", "question": "q1", "reference_tool_calls": [{"name": "a"}]},
        {"id": "t2", "question": "q2", "reference_tool_calls": [{"name": "a"}]},
    ]

    def test_pass_at_k_and_pass_hat_k(self) -> None:
        counter = {"n": 0}

        def agent(goal: str) -> AgentResult:
            counter["n"] += 1
            if goal == "q1":
                return agent_result([("a", {}, "ok")])
            # t2 succeeds only on even calls
            ok = counter["n"] % 2 == 0
            return agent_result([("a" if ok else "b", {}, "ok")])

        rep = evaluate_agent(
            agent, self.ds, [TrajectoryMatch("strict")], n_trials=4, max_concurrency=1
        )
        t1, t2 = rep.tasks
        assert t1.successes == 4 and t2.successes == 2
        assert rep.pass_hat_k(2) == pytest.approx((1 + pass_hat_k(4, 2, 2)) / 2)
        assert rep.pass_at_k(2) == pytest.approx((1 + pass_at_k(4, 2, 2)) / 2)
        s = rep.summary()
        assert s["success_rate"] == 0.75
        assert s["success_variance"] == pytest.approx((0 + 0.25) / 2)
        assert s["mean_steps"] == 1 and s["mean_tokens"] == 120
        assert "pass^k" in rep.to_markdown()
        flat = rep.to_evaluation_report()
        assert len(flat.samples) == 8
        json.loads(rep.to_json())

    def test_agent_exceptions_recorded(self) -> None:
        def agent(goal: str) -> str:
            if goal == "q1":
                raise RuntimeError("tool server down")
            return "fine"

        rep = evaluate_agent(agent, self.ds, n_trials=2)
        assert rep.tasks[0].successes == 0
        assert "RuntimeError" in (rep.tasks[0].trials[0].error or "")
        assert rep.tasks[1].successes == 2  # no metrics: finished run = success
        assert rep.summary()["errors"] == 2

    def test_pipeline_like_object_and_async(self) -> None:
        class FakePipeline:
            def run(self, goal: str) -> AgentResult:
                return agent_result([("a", {}, "ok")])

            async def arun(self, goal: str) -> AgentResult:
                await asyncio.sleep(0)
                return agent_result([("a", {}, "ok")], stop=StopReason.MAX_STEPS, answer=None)

        metrics = [TrajectoryMatch(), StopReasonCheck()]
        sync = evaluate_agent(FakePipeline(), self.ds, metrics, n_trials=2)
        assert sync.success_rate == 1.0
        rep = asyncio.run(aevaluate_agent(FakePipeline(), self.ds, metrics, n_trials=2))
        assert rep.success_rate == 0.0  # arun hits max_steps
        assert rep.tasks[0].trials[0].results["trajectory_match"].score == 1.0

    def test_async_callable_and_timeout(self) -> None:
        async def slow(goal: str) -> str:
            await asyncio.sleep(0.2 if goal == "q1" else 0)
            return "ok"

        rep = asyncio.run(aevaluate_agent(slow, self.ds, n_trials=1, timeout=0.05))
        assert rep.tasks[0].trials[0].error is not None
        assert rep.tasks[1].successes == 1
        # sync runner with an async callable works too
        assert evaluate_agent(slow, self.ds[1:], n_trials=1).success_rate == 1.0

    def test_metric_error_counts_as_failure(self) -> None:
        rep = evaluate_agent(lambda g: "x", [{"question": "q"}], [TrajectoryMatch()])
        trial = rep.tasks[0].trials[0]
        assert trial.results["trajectory_match"].error and not trial.success


class TestTauReward:
    def test_product_of_components(self) -> None:
        env = {"refunded": True}
        reward = TauReward(
            state_check=lambda traj, s: env["refunded"],
            communicate_info=["$1,200"],
            action_match=True,
        )
        s = sample(
            [call("refund", order="A", amount=1200, note="x")],
            [call("refund", order="A", amount=1200)],
            response="Refunded $1200 to you.",
        )
        res = reward.score(s)
        assert res.score == 1.0 and res.details["components"]["communicate"] == 1.0
        env["refunded"] = False
        assert reward.score(s).score == 0.0

    def test_judge_communicate_and_basis(self) -> None:
        fn = judge_returning({"items": [{"info": "x", "communicated": "no"}]})
        r = TauReward(fn, reward_basis=["communicate"])
        s = sample([], response="hi", metadata={"communicate_info": ["x"]})
        assert r.score(s).score == 0.0
        assert TauReward().score(sample([])).score is None

    def test_success_from_tau_in_runner(self) -> None:
        reward = TauReward(communicate_info=["42"])
        rep = evaluate_agent(
            lambda g: "the answer is 42", [{"question": "q"}], [reward], n_trials=3
        )
        assert rep.pass_hat_k(3) == 1.0

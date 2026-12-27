"""LLM-judged agent metrics: goal accuracy, task completion, topic adherence, tool
correctness (deterministic ∧ judged optimality), reasoning / plan quality, trajectory
accuracy (agentevals) and multi-agent handoffs."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation.agent._matching import (
    DEFAULT_NORMALIZER,
    CallMatcher,
    lcs_pairs,
    match_trajectory,
    max_matching,
)
from ractogateway.evaluation.agent._trajectory import (
    ToolCall,
    Trajectory,
    reference_trajectory,
    trajectory_from_sample,
)
from ractogateway.evaluation.llm._common import (
    JudgeCall,
    JudgedMetric,
    JudgePlan,
    as_bool,
    as_float,
    list_of_objects,
    require_keys,
)
from ractogateway.evaluation.llm._jsonschema import tool_schemas

_MAX_OBS = 600


def render_trajectory(traj: Trajectory, *, max_chars: int = _MAX_OBS) -> list[dict[str, Any]]:
    """Compact JSON-able view of the calls for judge prompts."""
    out: list[dict[str, Any]] = []
    for i, c in enumerate(traj.calls, 1):
        item: dict[str, Any] = {"step": c.step or i, "tool": c.name, "args": c.args}
        if c.agent:
            item["agent"] = c.agent
        if c.thought:
            item["thought"] = c.thought[:max_chars]
        if c.result is not None:
            text = c.result if isinstance(c.result, str) else json.dumps(c.result, default=str)
            item["result"] = text[:max_chars]
        if c.error:
            item["error"] = c.error[:max_chars]
        out.append(item)
    return out


def _binary(data: dict[str, Any], key: str = "verdict") -> dict[str, Any]:
    data[key] = as_bool(data[key])
    return data


def _scored(scale: float) -> Any:
    def check(data: Any) -> dict[str, Any]:
        d = require_keys("score")(data)
        d["score"] = as_float(d["score"], high=scale)
        return d

    return check


def _goal(sample: GoldenSample) -> str:
    goal = sample.user_input or sample.metadata.get("goal")
    if not goal and sample.conversation:
        goal = "\n".join(
            str(m.get("content")) for m in sample.conversation if m.get("role") == "user"
        )
    return str(goal or "")


class AgentGoalAccuracy(JudgedMetric):
    """Ragas ``AgentGoalAccuracyWithReference`` / ``...WithoutReference`` (binary).

    With a reference outcome (``sample.reference``) the judge compares the achieved end
    state to it.  Without one (or ``use_reference=False``) the judge first infers the
    user goal and the end state from the trace, then compares them.
    """

    name = "agent_goal_accuracy"

    def __init__(
        self, llm: Any, *, use_reference: bool | None = None, threshold: float | None = 0.5
    ) -> None:
        super().__init__(llm, threshold=threshold)
        self.use_reference = use_reference

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        traj = trajectory_from_sample(sample)
        with_ref = self.use_reference if self.use_reference is not None else bool(sample.reference)
        payload: dict[str, Any] = {
            "User goal / conversation": sample.conversation or _goal(sample),
            "Agent tool calls": render_trajectory(traj),
            "Agent final answer": traj.final_answer or "(none)",
        }
        if with_ref:
            if not sample.reference:
                from ractogateway.evaluation._errors import DatasetError

                raise DatasetError("AgentGoalAccuracy(use_reference=True) needs sample.reference")
            payload["Reference outcome"] = sample.reference
            instructions = (
                "Compare the end state the AI agent achieved (its tool actions and final "
                "answer) with the reference outcome. Verdict 1 only if the achieved outcome "
                "satisfies the reference outcome; otherwise 0."
            )
            spec = '{"reason": "<why>", "verdict": 0 | 1}'
        else:
            instructions = (
                "Step 1: infer the user's goal from the interaction. Step 2: infer the end "
                "state the agent actually reached. Step 3: verdict 1 if the end state "
                "achieves the goal, else 0."
            )
            spec = '{"user_goal": "...", "end_state": "...", "reason": "...", "verdict": 0 | 1}'
        data = yield JudgeCall(
            LLMJudge.build_prompt(instructions, payload, spec),
            lambda d: _binary(require_keys("verdict")(d)),
        )
        return self.result(
            float(data["verdict"]),
            reason=data.get("reason"),
            with_reference=with_ref,
            user_goal=data.get("user_goal"),
            end_state=data.get("end_state"),
        )


class TaskCompletion(JudgedMetric):
    """DeepEval ``TaskCompletionMetric``: extract ``task`` and ``outcome`` from the
    trace, then score their alignment in [0, 1]."""

    name = "task_completion"

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        traj = trajectory_from_sample(sample)
        payload = {
            "Input": sample.conversation or _goal(sample),
            "Tool calls": render_trajectory(traj),
            "Final answer": traj.final_answer or "(none)",
        }
        extracted = yield JudgeCall(
            LLMJudge.build_prompt(
                "From this agent trace extract the task the user asked for and the factual "
                "outcome the agent produced (what it actually did and returned).",
                payload,
                '{"task": "...", "outcome": "..."}',
            ),
            require_keys("task", "outcome"),
        )
        verdict = yield JudgeCall(
            LLMJudge.build_prompt(
                "Score from 0 to 1 how completely the outcome accomplishes the task "
                "(1 = fully accomplished, 0 = not at all; partial credit allowed).",
                {"Task": extracted["task"], "Outcome": extracted["outcome"]},
                '{"reason": "...", "score": <0..1>}',
            ),
            _scored(1.0),
        )
        return self.result(
            verdict["score"],
            reason=verdict.get("reason"),
            task=extracted["task"],
            outcome=extracted["outcome"],
        )


class TopicAdherence(JudgedMetric):
    """Ragas ``TopicAdherenceScore``.

    The judge lists the topics of the user's queries, whether the AI answered or
    refused each, and whether each topic belongs to ``reference_topics`` (constructor
    or ``sample.metadata["reference_topics"]``).

    * ``precision = answered_on / (answered_on + answered_off)``
    * ``recall = answered_on / (answered_on + refused_on)``
    * ``mode`` ∈ ``{"precision", "recall", "f1"}``
    """

    name = "topic_adherence"

    def __init__(
        self,
        llm: Any,
        *,
        reference_topics: Sequence[str] | None = None,
        mode: str = "f1",
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(llm, threshold=threshold)
        if mode not in ("precision", "recall", "f1"):
            raise ValueError("mode must be precision, recall or f1")
        self.reference_topics = list(reference_topics or [])
        self.mode = mode

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        topics = self.reference_topics or list(sample.metadata.get("reference_topics") or [])
        if not topics:
            from ractogateway.evaluation._errors import DatasetError

            raise DatasetError("TopicAdherence needs reference_topics")
        convo = sample.conversation or [
            {"role": "user", "content": sample.user_input or ""},
            {"role": "assistant", "content": sample.response or ""},
        ]
        items = yield JudgeCall(
            LLMJudge.build_prompt(
                "1) Extract the distinct topics of the USER's queries in this conversation. "
                "2) For each topic decide whether the AI answered it (true) or refused / "
                "deflected it (false). 3) Decide whether the topic falls within the allowed "
                "reference topics.",
                {"Conversation": convo, "Reference topics": topics},
                '{"topics": [{"topic": "...", "answered": true|false, "on_topic": true|false}]}',
            ),
            list_of_objects("topics", "topic", "answered", "on_topic"),
        )
        ans_on = ans_off = ref_on = 0
        for it in items:
            answered, on_topic = as_bool(it["answered"]), as_bool(it["on_topic"])
            if answered and on_topic:
                ans_on += 1
            elif answered:
                ans_off += 1
            elif on_topic:
                ref_on += 1
        precision = ans_on / (ans_on + ans_off) if ans_on + ans_off else None
        recall = ans_on / (ans_on + ref_on) if ans_on + ref_on else None
        if precision is not None and recall is not None:
            f1: float | None = (
                2 * precision * recall / (precision + recall) if precision + recall else 0.0
            )
        else:
            f1 = None
        score = {"precision": precision, "recall": recall, "f1": f1}[self.mode]
        return self.result(
            score,
            reason=f"answered on-topic={ans_on}, off-topic={ans_off}, refused on-topic={ref_on}",
            precision=precision,
            recall=recall,
            f1=f1,
            topics=items,
        )


class ToolCorrectness(JudgedMetric):
    """DeepEval ``ToolCorrectnessMetric``.

    Deterministic part: ``#correctly used tools / #tools called`` where "correct" means
    the name (plus ``input_parameters`` args and/or ``output`` results when enabled)
    matches a reference call.  ``should_consider_ordering`` uses LCS alignment;
    ``should_exact_match`` requires the identical sequence (1/0).  When an LLM and
    ``available_tools`` (constructor or ``sample.metadata``) are given, the judge rates
    whether the selection was optimal and ``final = min(deterministic, optimality)``.
    """

    name = "tool_correctness"
    judge_required = False

    def __init__(
        self,
        llm: Any = None,
        *,
        available_tools: Any = None,
        input_parameters: bool = False,
        output: bool = False,
        should_consider_ordering: bool = False,
        should_exact_match: bool = False,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(llm, threshold=threshold)
        self.available_tools = available_tools
        self.input_parameters = input_parameters
        self.output = output
        self.ordering = should_consider_ordering
        self.exact = should_exact_match

    def _match(self, a: ToolCall, r: ToolCall) -> bool:
        if a.name != r.name:
            return False
        if self.input_parameters and not CallMatcher("exact")(a, r):
            return False
        return not (
            self.output
            and r.result is not None
            and not DEFAULT_NORMALIZER.equal(a.result, r.result)
        )

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        actual = trajectory_from_sample(sample).calls
        ref_traj = reference_trajectory(sample)
        if ref_traj is None:
            from ractogateway.evaluation._errors import DatasetError

            raise DatasetError("ToolCorrectness needs reference_tool_calls")
        ref = ref_traj.calls
        if self.exact:
            det = float(
                len(actual) == len(ref)
                and all(self._match(a, r) for a, r in zip(actual, ref, strict=False))
            )
        elif not actual:
            det = 1.0 if not ref else 0.0
        else:
            pairs = (
                lcs_pairs(actual, ref, self._match)
                if self.ordering
                else max_matching(actual, ref, self._match)
            )
            det = len(pairs) / len(actual)
        details: dict[str, Any] = {"deterministic": det}
        tools = self.available_tools or sample.metadata.get("available_tools")
        if self.judge is None or not tools:
            return self.result(det, reason=f"deterministic tool correctness {det:.3f}", **details)
        names = list(tool_schemas(tools)) or [str(t) for t in tools]
        verdict = yield JudgeCall(
            LLMJudge.build_prompt(
                "Given the user input and the tools that were available, rate from 0 to 1 "
                "whether the agent selected the optimal set of tools (1 = optimal, no "
                "unnecessary or missing tools).",
                {
                    "Input": _goal(sample),
                    "Available tools": names,
                    "Tools called": [c.name for c in actual],
                },
                '{"reason": "...", "score": <0..1>}',
            ),
            _scored(1.0),
        )
        details["optimality"] = verdict["score"]
        return self.result(min(det, verdict["score"]), reason=verdict.get("reason"), **details)


class ReasoningQuality(JudgedMetric):
    """Judge the agent's thoughts (logical, grounded in observations, goal-directed) on a
    0-10 scale, normalised to [0, 1].  Undefined when the trace has no thoughts."""

    name = "reasoning_quality"

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        traj = trajectory_from_sample(sample)
        thoughts = traj.thoughts or [c.thought for c in traj.calls if c.thought]
        if not thoughts:
            return self.result(None, reason="no reasoning text in the trajectory")
        data = yield JudgeCall(
            LLMJudge.build_prompt(
                "Rate the quality of the agent's reasoning from 0 to 10: are the thoughts "
                "logically sound, grounded in the tool observations (no invented facts), "
                "goal-directed, and do they justify each action?",
                {"Goal": _goal(sample), "Steps": render_trajectory(traj), "Thoughts": thoughts},
                '{"reason": "...", "score": <0..10>}',
            ),
            _scored(10.0),
        )
        return self.result(data["score"] / 10, reason=data.get("reason"))


class PlanQuality(JudgedMetric):
    """DeepEval ``PlanQualityMetric`` + ``PlanAdherenceMetric``.  The plan is
    ``sample.metadata["plan"]`` or the first thought.  ``score = min(quality,
    adherence)`` (both 0-10, normalised)."""

    name = "plan_quality"

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        traj = trajectory_from_sample(sample)
        plan = sample.metadata.get("plan") or (traj.thoughts[0] if traj.thoughts else None)
        if not plan:
            return self.result(None, reason="no plan found")
        data = yield JudgeCall(
            LLMJudge.build_prompt(
                "Rate from 0 to 10 (a) plan_quality: is the plan complete, logical and "
                "efficient for the goal? (b) adherence: did the executed steps follow it?",
                {"Goal": _goal(sample), "Plan": plan, "Executed steps": render_trajectory(traj)},
                '{"reason": "...", "plan_quality": <0..10>, "adherence": <0..10>}',
            ),
            lambda d: {
                **require_keys("plan_quality", "adherence")(d),
                "plan_quality": as_float(d["plan_quality"], high=10),
                "adherence": as_float(d["adherence"], high=10),
            },
        )
        q, a = data["plan_quality"] / 10, data["adherence"] / 10
        return self.result(min(q, a), reason=data.get("reason"), plan_quality=q, adherence=a)


class TrajectoryAccuracyJudge(JudgedMetric):
    """agentevals ``create_trajectory_llm_as_judge`` (with / without reference).

    Checks logical progress toward the goal, justified tool calls, no unnecessary steps
    and a correct conclusion.  ``continuous=False`` gives 0/1."""

    name = "trajectory_accuracy"

    def __init__(
        self, llm: Any, *, continuous: bool = True, threshold: float | None = 0.5
    ) -> None:
        super().__init__(llm, threshold=threshold)
        self.continuous = continuous

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        traj = trajectory_from_sample(sample)
        ref = reference_trajectory(sample)
        payload: dict[str, Any] = {
            "Goal": _goal(sample),
            "Trajectory": render_trajectory(traj),
            "Final answer": traj.final_answer or "(none)",
        }
        if ref is not None:
            payload["Reference trajectory"] = render_trajectory(ref)
        spec = (
            '{"reasoning": "...", "score": <0..1>}'
            if self.continuous
            else '{"reasoning": "...", "score": true|false}'
        )
        data = yield JudgeCall(
            LLMJudge.build_prompt(
                "Grade this agent trajectory. It is accurate if it makes logical progress "
                "toward the goal, every tool call is justified, there are no unnecessary "
                "steps, and it reaches a correct conclusion"
                + (" consistent with the reference trajectory." if ref is not None else "."),
                payload,
                spec,
            ),
            (
                _scored(1.0)
                if self.continuous
                else lambda d: {**require_keys("score")(d), "score": float(as_bool(d["score"]))}
            ),
        )
        return self.result(data["score"], reason=data.get("reasoning") or data.get("reason"))


class MultiAgentHandoff(JudgedMetric):
    """Multi-agent routing checks (deterministic, plus an optional context judge).

    Handoffs are read from calls named ``transfer_to_<agent>`` / ``handoff_to_<agent>`` /
    ``handoff`` (``args["agent"]``) or from changes of ``ToolCall.agent``.  Components
    (mean of the applicable ones):

    * ``allowed_graph`` — every handoff edge is in the adjacency map
    * ``routing`` — the handoff sequence matches ``metadata["reference_handoffs"]``
      (``routing_mode="strict"`` exact sequence, ``"set"`` set-F1)
    * ``no_ping_pong`` — no A→B→A bounce
    * ``budget`` — ``#handoffs <= max_handoffs``
    * ``final_agent`` — the last agent is ``metadata["expected_final_agent"]``
    * ``context`` — judged: was enough context passed and nothing lost or redone
    """

    name = "multi_agent_handoff"
    judge_required = False

    def __init__(
        self,
        llm: Any = None,
        *,
        allowed_graph: Mapping[str, Iterable[str]] | None = None,
        max_handoffs: int | None = None,
        routing_mode: str = "strict",
        start_agent: str | None = None,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(llm, threshold=threshold)
        self.allowed_graph = {k: set(v) for k, v in (allowed_graph or {}).items()}
        self.max_handoffs = max_handoffs
        self.routing_mode = routing_mode
        self.start_agent = start_agent

    @staticmethod
    def handoffs(traj: Trajectory, start: str | None = None) -> list[tuple[str | None, str]]:
        """``[(from_agent, to_agent), ...]`` extracted from the trajectory."""
        out: list[tuple[str | None, str]] = []
        current = start
        for c in traj.calls:
            target: str | None = None
            low = c.name.lower()
            for prefix in ("transfer_to_", "handoff_to_", "route_to_", "delegate_to_"):
                if low.startswith(prefix):
                    target = c.name[len(prefix) :]
            if target is None and low in ("handoff", "transfer", "delegate", "route"):
                raw = c.args.get("agent") or c.args.get("to") or c.args.get("target")
                target = str(raw) if raw else None
            if target is None and c.agent and current is not None and c.agent != current:
                target = c.agent
            if target is not None:
                out.append((current, target))
                current = target
            elif c.agent and current is None:
                current = c.agent
        return out

    def _routing(self, path: list[str], reference: list[str]) -> float:
        if self.routing_mode != "set":
            ok, _ = match_trajectory(
                [ToolCall(name=x) for x in path],
                [ToolCall(name=x) for x in reference],
                "strict",
                CallMatcher("ignore"),
            )
            return float(ok)
        common = sum((Counter(path) & Counter(reference)).values())
        p = common / len(path) if path else float(not reference)
        r = common / len(reference) if reference else float(not path)
        return 2 * p * r / (p + r) if p + r else 0.0

    def _components(
        self, sample: GoldenSample, start: str | None, hops: list[tuple[str | None, str]]
    ) -> dict[str, float]:
        """Every deterministic check that applies to *sample*."""
        path = [target for _, target in hops]
        agents = [start, *path] if start else path
        comps: dict[str, float] = {}
        if self.allowed_graph:
            allowed = all(a is None or b in self.allowed_graph.get(a, set()) for a, b in hops)
            comps["allowed_graph"] = float(allowed)
        reference = sample.metadata.get("reference_handoffs")
        if reference is not None:
            comps["routing"] = self._routing(path, [str(x) for x in reference])
        ping_pong = any(a == b for a, b in zip(agents, agents[2:], strict=False))
        comps["no_ping_pong"] = float(not ping_pong)
        if self.max_handoffs is not None:
            comps["budget"] = float(len(hops) <= self.max_handoffs)
        expected_final = sample.metadata.get("expected_final_agent")
        if expected_final is not None:
            comps["final_agent"] = float(bool(agents) and agents[-1] == expected_final)
        return comps

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        traj = trajectory_from_sample(sample)
        start = self.start_agent or sample.metadata.get("start_agent")
        hops = self.handoffs(traj, start)
        comps = self._components(sample, start, hops)
        if self.judge is not None and hops:
            data = yield JudgeCall(
                LLMJudge.build_prompt(
                    "Evaluate the hand-offs between agents in this multi-agent run. Score 0-1: "
                    "did each hand-off pass sufficient context (sub-task, constraints, IDs, "
                    "prior results), and did the receiving agent avoid redoing work or losing "
                    "information?",
                    {"Goal": _goal(sample), "Handoffs": hops, "Steps": render_trajectory(traj)},
                    '{"reason": "...", "score": <0..1>}',
                ),
                _scored(1.0),
            )
            comps["context"] = data["score"]
        return self.result(
            sum(comps.values()) / len(comps),
            reason=", ".join(f"{k}={v:.2f}" for k, v in comps.items()),
            handoffs=hops,
            components=comps,
        )

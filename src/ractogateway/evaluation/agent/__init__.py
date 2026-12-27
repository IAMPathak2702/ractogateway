"""Agent evaluation: tool calls, trajectories, goal completion, policy and reliability.

Normalised traces::

    from ractogateway.evaluation.agent import Trajectory
    traj = Trajectory.coerce(agent_result)          # AgentResult, OpenAI / Anthropic /
                                                    # LangGraph messages, call dicts, str

Deterministic metrics (no LLM): :class:`TrajectoryMatch` (agentevals strict /
unordered / subset / superset), :class:`ToolCallAccuracy` and :class:`ToolCallF1`
(Ragas), :class:`ToolSelectionPrecision` / :class:`ToolSelectionRecall`,
:class:`ArgumentCorrectness` (BFCL-style + JSON schema), :class:`StepEfficiency`,
:class:`RedundantCallRate`, :class:`LoopDetection`, :class:`ErrorRecovery`,
:class:`StopReasonCheck`, :class:`BudgetCheck`, :class:`PolicyCompliance`.

LLM-judged: :class:`AgentGoalAccuracy`, :class:`TaskCompletion`,
:class:`TopicAdherence`, :class:`ToolCorrectness`, :class:`ReasoningQuality`,
:class:`PlanQuality`, :class:`TrajectoryAccuracyJudge`, :class:`MultiAgentHandoff`.

Reliability: :func:`evaluate_agent` / :func:`aevaluate_agent` run the agent
``n_trials`` times per sample and report pass@k and pass^k (τ-bench);
:class:`TauReward` is the τ²-bench product-of-components reward.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.evaluation._stats import pass_at_k, pass_hat_k
    from ractogateway.evaluation.agent._judged import (
        AgentGoalAccuracy,
        MultiAgentHandoff,
        PlanQuality,
        ReasoningQuality,
        TaskCompletion,
        ToolCorrectness,
        TopicAdherence,
        TrajectoryAccuracyJudge,
        render_trajectory,
    )
    from ractogateway.evaluation.agent._matching import (
        CallMatcher,
        ValueNormalizer,
        args_match,
        lcs_pairs,
        match_trajectory,
        max_matching,
    )
    from ractogateway.evaluation.agent._metrics import (
        ArgumentCorrectness,
        BudgetCheck,
        ErrorRecovery,
        LoopDetection,
        PolicyCompliance,
        RedundantCallRate,
        StepEfficiency,
        StopReasonCheck,
        ToolCallAccuracy,
        ToolCallF1,
        ToolSelectionPrecision,
        ToolSelectionRecall,
        TrajectoryMatch,
        find_loops,
    )
    from ractogateway.evaluation.agent._runner import (
        AgentEvaluationReport,
        AgentRunner,
        TaskResult,
        TauReward,
        TrialResult,
        aevaluate_agent,
        evaluate_agent,
        score_trajectory,
    )
    from ractogateway.evaluation.agent._trajectory import (
        ToolCall,
        Trajectory,
        looks_like_error,
        parse_args,
        reference_trajectory,
        trajectory_from_sample,
    )
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.evaluation._stats": ("pass_at_k", "pass_hat_k"),
            "ractogateway.evaluation.agent._judged": (
                "AgentGoalAccuracy",
                "MultiAgentHandoff",
                "PlanQuality",
                "ReasoningQuality",
                "TaskCompletion",
                "ToolCorrectness",
                "TopicAdherence",
                "TrajectoryAccuracyJudge",
                "render_trajectory",
            ),
            "ractogateway.evaluation.agent._matching": (
                "CallMatcher",
                "ValueNormalizer",
                "args_match",
                "lcs_pairs",
                "match_trajectory",
                "max_matching",
            ),
            "ractogateway.evaluation.agent._metrics": (
                "ArgumentCorrectness",
                "BudgetCheck",
                "ErrorRecovery",
                "LoopDetection",
                "PolicyCompliance",
                "RedundantCallRate",
                "StepEfficiency",
                "StopReasonCheck",
                "ToolCallAccuracy",
                "ToolCallF1",
                "ToolSelectionPrecision",
                "ToolSelectionRecall",
                "TrajectoryMatch",
                "find_loops",
            ),
            "ractogateway.evaluation.agent._runner": (
                "AgentEvaluationReport",
                "AgentRunner",
                "TaskResult",
                "TauReward",
                "TrialResult",
                "aevaluate_agent",
                "evaluate_agent",
                "score_trajectory",
            ),
            "ractogateway.evaluation.agent._trajectory": (
                "ToolCall",
                "Trajectory",
                "looks_like_error",
                "parse_args",
                "reference_trajectory",
                "trajectory_from_sample",
            ),
        },
    )


__all__ = [
    # trace model
    "ToolCall",
    "Trajectory",
    "parse_args",
    "looks_like_error",
    "trajectory_from_sample",
    "reference_trajectory",
    "render_trajectory",
    # matching
    "CallMatcher",
    "ValueNormalizer",
    "args_match",
    "lcs_pairs",
    "match_trajectory",
    "max_matching",
    "find_loops",
    # deterministic metrics
    "TrajectoryMatch",
    "ToolCallAccuracy",
    "ToolCallF1",
    "ToolSelectionPrecision",
    "ToolSelectionRecall",
    "ArgumentCorrectness",
    "StepEfficiency",
    "RedundantCallRate",
    "LoopDetection",
    "ErrorRecovery",
    "StopReasonCheck",
    "BudgetCheck",
    "PolicyCompliance",
    # judged metrics
    "AgentGoalAccuracy",
    "TaskCompletion",
    "TopicAdherence",
    "ToolCorrectness",
    "ReasoningQuality",
    "PlanQuality",
    "TrajectoryAccuracyJudge",
    "MultiAgentHandoff",
    # reliability
    "TauReward",
    "AgentRunner",
    "AgentEvaluationReport",
    "TaskResult",
    "TrialResult",
    "evaluate_agent",
    "aevaluate_agent",
    "score_trajectory",
    "pass_at_k",
    "pass_hat_k",
]

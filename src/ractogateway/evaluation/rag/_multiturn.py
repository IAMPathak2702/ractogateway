"""Conversational (multi-turn) RAG metrics over ``sample.conversation``.

Turns are dicts ``{"role": "user"|"assistant"|..., "content": str}``; an
assistant turn may carry its own ``retrieved_contexts`` (aliases
``retrieval_context`` / ``contexts``).  Turn metrics are averaged over the
assistant turns they apply to (DeepEval ``Turn*`` semantics).
"""

from __future__ import annotations

from typing import Any

from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation.rag._flow import Ask, Flow, FlowMetric, need
from ractogateway.evaluation.rag._generation import Faithfulness
from ractogateway.evaluation.rag._prompts import v_single

_USER = {"user", "human", "customer"}
_ASSISTANT = {"assistant", "ai", "bot", "model"}
_CTX_KEYS = ("retrieved_contexts", "retrieval_context", "contexts", "context")


def _role(turn: dict[str, Any]) -> str:
    return str(turn.get("role") or turn.get("type") or "").lower()


def _content(turn: dict[str, Any]) -> str:
    value = turn.get("content", turn.get("text", ""))
    return "" if value is None else str(value)


def _turn_contexts(turn: dict[str, Any]) -> list[str] | None:
    for key in _CTX_KEYS:
        value = turn.get(key)
        if isinstance(value, list):
            return [str(v) for v in value]
        if isinstance(value, str) and value.strip():
            return [value]
    return None


class ConversationalFaithfulness(FlowMetric):
    """Mean :class:`Faithfulness` over assistant turns that have contexts.

    A turn uses its own contexts, else (``fallback_to_sample_contexts``) the
    sample's ``retrieved_contexts``.  The preceding user turn is the question.
    No evaluable turn -> ``None``.
    """

    name = "conversational_faithfulness"
    required_fields = ("conversation",)

    def __init__(
        self,
        llm: Any = None,
        *,
        fallback_to_sample_contexts: bool = True,
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        self.fallback = fallback_to_sample_contexts
        self._inner = Faithfulness(
            self.judge, threshold=threshold, max_context_chars=max_context_chars
        )

    def _flow(self, sample: GoldenSample) -> Flow:
        turns: list[dict[str, Any]] = need(sample, "conversation")
        last_user: str | None = None
        per_turn: list[dict[str, Any]] = []
        for i, turn in enumerate(turns):
            role = _role(turn)
            if role in _USER:
                last_user = _content(turn)
                continue
            if role not in _ASSISTANT:
                continue
            contexts = _turn_contexts(turn)
            if contexts is None and self.fallback:
                contexts = sample.retrieved_contexts
            if contexts is None:
                continue
            sub = GoldenSample(
                id=f"{sample.id}:turn{i}",
                user_input=last_user,
                response=_content(turn),
                retrieved_contexts=contexts,
            )
            res = yield from self._inner._flow(sub)
            per_turn.append({"turn": i, "score": res.score, "reason": res.reason})
        scores = [t["score"] for t in per_turn if t["score"] is not None]
        if not scores:
            return self.result(None, reason="No assistant turn with claims and contexts.")
        return self.result(
            sum(scores) / len(scores),
            reason=f"Mean faithfulness over {len(scores)} turn(s).",
            turns=per_turn,
        )


class ConversationalRelevancy(FlowMetric):
    """Turn relevancy: each assistant turn judged relevant (1) / not (0) given the
    previous ``window_size`` messages; mean over assistant turns.  No assistant
    turns -> ``None``.
    """

    name = "conversational_relevancy"
    required_fields = ("conversation",)

    def __init__(
        self,
        llm: Any = None,
        *,
        window_size: int = 10,
        threshold: float | None = 0.5,
        max_retries: int = 2,
    ) -> None:
        super().__init__(llm, threshold=threshold, max_retries=max_retries)
        self.window_size = max(1, window_size)

    def _flow(self, sample: GoldenSample) -> Flow:
        turns: list[dict[str, Any]] = need(sample, "conversation")
        idxs = [i for i, t in enumerate(turns) if _role(t) in _ASSISTANT]
        if not idxs:
            return self.result(None, reason="No assistant turns.")
        asks = []
        for i in idxs:
            window = turns[max(0, i - self.window_size) : i]
            history = "\n".join(f"{_role(t)}: {_content(t)}" for t in window) or "(none)"
            asks.append(
                Ask(
                    LLMJudge.build_prompt(
                        "Given the conversation so far, is the assistant's latest message "
                        "relevant to and appropriate for the most recent user message? "
                        "Reason first, then verdict 1 (relevant) or 0 (irrelevant).",
                        {"Conversation so far": history, "Assistant message": _content(turns[i])},
                        '{"reason": "...", "verdict": 0 or 1}',
                    ),
                    v_single(("verdict", "relevant")),
                )
            )
        verdicts: list[int] = yield asks
        return self.result(
            sum(verdicts) / len(verdicts),
            reason=f"{sum(verdicts)}/{len(verdicts)} assistant turns relevant.",
            verdicts=dict(zip(idxs, verdicts, strict=True)),
        )


__all__ = ["ConversationalFaithfulness", "ConversationalRelevancy"]

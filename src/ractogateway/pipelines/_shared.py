"""Pieces the pipelines share: optional steps, rate limits, memory and telemetry."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from ractogateway._best_effort import best_effort


def check_rate_limit(
    limiter: Any, user_id: str | None, tokens: int, error: type[Exception], log: logging.Logger
) -> None:
    """Raise *error* when *limiter* denies *user_id*, or fails (a broken limiter denies)."""
    if limiter is None or not user_id:
        return
    try:
        allowed: bool = limiter.check_and_consume(user_id, tokens)
    except Exception as exc:  # boundary: converted to the pipeline's own error
        raise error(f"Rate limiter error for user '{user_id}': {exc}") from exc
    if not allowed:
        remaining = 0
        with best_effort("Reading the remaining quota", log):
            remaining = limiter.get_remaining(user_id)
        raise error(
            f"Rate limit exceeded for user '{user_id}'. Remaining quota: {remaining} tokens."
        )


class ConversationPipeline:
    """Memory and telemetry for a pipeline that answers one user query per run."""

    _NAME: ClassVar[str]
    _LOG: ClassVar[logging.Logger]
    _MEMORY_HEADING: ClassVar[str] = "Prior conversation context:"
    _MEMORY_TURN_CHARS: ClassVar[int] = 300

    _memory: Any
    _tracer: Any
    _metrics: Any

    def _get_memory_context(self, session_id: str | None) -> str:
        """The last three question/answer pairs as prompt text, or an empty string."""
        if self._memory is None or not session_id:
            return ""
        history: list[dict[str, Any]] = []
        with best_effort(f"{self._NAME} memory read for session {session_id!r}", self._LOG):
            history = self._memory.get_history(session_id)
        if not history:
            return ""
        parts = [self._MEMORY_HEADING]
        for turn in history[-6:]:
            role = str(turn.get("role", "unknown")).upper()
            parts.append(f"  {role}: {str(turn.get('content', ''))[: self._MEMORY_TURN_CHARS]}")
        return "\n".join(parts) + "\n\n"

    def _save_memory(self, session_id: str | None, user_query: str, answer: str | None) -> None:
        """Append this turn to the conversation memory."""
        if self._memory is None or not session_id:
            return
        with best_effort(f"{self._NAME} memory write for session {session_id!r}", self._LOG):
            self._memory.append(session_id, "user", user_query)
            if answer:
                self._memory.append(session_id, "assistant", answer)

    def _record_span(self, operation: str, latency_ms: float, usage: dict[str, int]) -> None:
        """Report one model call to the tracer and the metrics middleware."""
        tokens = {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        }
        model = f"{self._NAME}.{operation}"
        if self._tracer is not None:
            self._tracer.record_chat_span(
                provider="pipeline", model=model, latency_ms=latency_ms, **tokens
            )
        self._record_request(model, "chat", latency_ms / 1000, **tokens)

    def _record_request(
        self,
        model: str,
        operation: str,
        latency_s: float,
        *,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        if self._metrics is not None:
            self._metrics.record_request(
                provider="pipeline",
                model=model,
                operation=operation,
                status="ok",
                latency_s=latency_s,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

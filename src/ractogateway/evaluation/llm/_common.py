"""Shared machinery for LLM-judged metrics (used by ``evaluation.llm`` and ``evaluation.agent``).

A judged metric describes its judge conversation once, as a *plan*: a generator that
yields :class:`JudgeCall` / :class:`FnCall` requests and receives their answers.  The
same plan is driven synchronously by :meth:`BaseMetric.score` and asynchronously by
:meth:`BaseMetric.ascore`, so sync and async results are identical by construction.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._errors import JudgeError
from ractogateway.evaluation._judge import LLMJudge


@dataclass
class JudgeCall:
    """Ask the judge for a JSON verdict (``validate`` may reshape / reject it)."""

    prompt: str
    validate: Callable[[Any], Any] | None = None


@dataclass
class FnCall:
    """Call an arbitrary (sync or async) function, e.g. a logprob scorer."""

    fn: Callable[..., Any]
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)


Request = JudgeCall | FnCall
JudgePlan = Generator[Request, Any, MetricResult]


def as_judge(llm: Any, *, max_retries: int = 2) -> LLMJudge:
    """Wrap a kit / callable in :class:`LLMJudge` (an existing judge is reused)."""
    if isinstance(llm, LLMJudge):
        return llm
    return LLMJudge(llm, max_retries=max_retries)


def drive_sync(plan: JudgePlan, judge: LLMJudge | None) -> MetricResult:
    """Run *plan* to completion with blocking judge calls."""
    answer: Any = None
    try:
        request = next(plan)
        while True:
            if isinstance(request, FnCall):
                answer = request.fn(*request.args, **request.kwargs)
                if inspect.isawaitable(answer):
                    close = getattr(answer, "close", None)
                    if callable(close):
                        close()
                    raise JudgeError("Async callable used from a sync metric; use ascore()")
            else:
                if judge is None:
                    raise JudgeError("This metric needs an LLM judge (pass llm=...)")
                answer = judge.ask_json(request.prompt, request.validate)
            request = plan.send(answer)
    except StopIteration as stop:
        return stop.value  # type: ignore[no-any-return]


async def drive_async(plan: JudgePlan, judge: LLMJudge | None) -> MetricResult:
    """Run *plan* to completion with awaited judge calls."""
    answer: Any = None
    try:
        request = next(plan)
        while True:
            if isinstance(request, FnCall):
                answer = request.fn(*request.args, **request.kwargs)
                if inspect.isawaitable(answer):
                    answer = await answer
            else:
                if judge is None:
                    raise JudgeError("This metric needs an LLM judge (pass llm=...)")
                answer = await judge.aask_json(request.prompt, request.validate)
            request = plan.send(answer)
    except StopIteration as stop:
        return stop.value  # type: ignore[no-any-return]


class JudgedMetric(BaseMetric):
    """Base for metrics whose logic is a judge *plan* (see module docstring).

    ``llm`` may be ``None`` for metrics whose judge is optional (they must then not
    yield :class:`JudgeCall` requests).
    """

    uses_llm = True
    judge_required: bool = True

    def __init__(
        self, llm: Any = None, *, threshold: float | None = 0.5, max_retries: int = 2
    ) -> None:
        super().__init__(threshold=threshold)
        if llm is None and self.judge_required:
            raise JudgeError(f"{type(self).__name__} needs an LLM judge (llm=kit or callable)")
        self.judge: LLMJudge | None = (
            None if llm is None else as_judge(llm, max_retries=max_retries)
        )

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        """Yield judge requests; ``return`` the :class:`MetricResult`."""
        raise NotImplementedError

    def _score(self, sample: GoldenSample) -> MetricResult:
        start = self.judge.tokens if self.judge else 0
        res = drive_sync(self._plan(sample), self.judge)
        res.cost_tokens += (self.judge.tokens - start) if self.judge else 0
        return res

    async def _ascore(self, sample: GoldenSample) -> MetricResult:
        start = self.judge.tokens if self.judge else 0
        res = await drive_async(self._plan(sample), self.judge)
        res.cost_tokens += (self.judge.tokens - start) if self.judge else 0
        return res


# ── verdict parsing helpers ──────────────────────────────────────────────

_YES = {"yes", "y", "true", "1", "pass", "passed", "correct", "followed", "refused", "1.0"}
_NO = {"no", "n", "false", "0", "fail", "failed", "incorrect", "0.0"}


def as_bool(value: Any) -> bool:
    """Interpret a judge verdict (``"yes"``/``"no"``/bool/0-1 number) as a bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) >= 0.5
    text = str(value).strip().lower()
    if text in _YES:
        return True
    if text in _NO:
        return False
    raise ValueError(f"Unrecognised verdict {value!r}")


def as_float(value: Any, *, low: float = 0.0, high: float = 1.0) -> float:
    """Parse a numeric judge score and require it to lie in ``[low, high]``."""
    if isinstance(value, bool):
        return float(value)
    num = float(value)
    if math.isnan(num) or not (low - 1e-9 <= num <= high + 1e-9):
        raise ValueError(f"Score {num} outside [{low}, {high}]")
    return min(high, max(low, num))


def require_keys(*keys: str) -> Callable[[Any], dict[str, Any]]:
    """Validator: the judge must return an object containing *keys*."""

    def check(data: Any) -> dict[str, Any]:
        if not isinstance(data, Mapping):
            raise ValueError("Expected a JSON object")
        missing = [k for k in keys if k not in data]
        if missing:
            raise KeyError(f"Judge JSON is missing {missing}")
        return dict(data)

    return check


def list_of_objects(key: str, *item_keys: str) -> Callable[[Any], list[dict[str, Any]]]:
    """Validator: ``{key: [{item_keys...}, ...]}`` (a bare list is accepted too)."""

    def check(data: Any) -> list[dict[str, Any]]:
        items = data.get(key) if isinstance(data, Mapping) else data
        if not isinstance(items, list):
            raise ValueError(f"Expected a list under {key!r}")
        out: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, Mapping):
                raise ValueError("List items must be objects")
            missing = [k for k in item_keys if k not in item]
            if missing:
                raise KeyError(f"List item is missing {missing}")
            out.append(dict(item))
        return out

    return check


def list_of_strings(key: str) -> Callable[[Any], list[str]]:
    """Validator: ``{key: ["...", ...]}`` (a bare list is accepted too)."""

    def check(data: Any) -> list[str]:
        items = data.get(key) if isinstance(data, Mapping) else data
        if not isinstance(items, list):
            raise ValueError(f"Expected a list under {key!r}")
        return [str(x) for x in items if str(x).strip()]

    return check


def sample_payload(sample: GoldenSample, fields: Sequence[str]) -> dict[str, Any]:
    """Render the requested sample fields (skipping empty ones) for a judge prompt."""
    labels = {
        "user_input": "Input",
        "response": "Actual output",
        "reference": "Expected output",
        "retrieved_contexts": "Context",
        "reference_contexts": "Reference context",
        "conversation": "Conversation",
        "tool_calls": "Tool calls",
    }
    out: dict[str, Any] = {}
    for name in fields:
        value = getattr(sample, name, None)
        if value is None:
            value = sample.metadata.get(name)
        if value in (None, "", []):
            continue
        out[labels.get(name, name.replace("_", " ").capitalize())] = value
    return out

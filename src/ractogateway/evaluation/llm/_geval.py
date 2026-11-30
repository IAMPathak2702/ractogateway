"""G-Eval (Liu et al. 2023 / DeepEval ``GEval``) and multi-criterion rubric scoring."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._errors import DatasetError, JudgeError
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation.llm._common import (
    FnCall,
    JudgeCall,
    JudgedMetric,
    JudgePlan,
    as_float,
    list_of_objects,
    list_of_strings,
    require_keys,
    sample_payload,
)

ScoreProbabilities = Callable[[str], Any]
"""``fn(prompt) -> {score_token: probability_or_logprob}`` (sync or async)."""


def weighted_score(
    probabilities: Mapping[Any, float], *, low: int, high: int
) -> tuple[float, dict[int, float]]:
    """G-Eval probability-weighted score ``Σ p(s)·s / Σ p(s)`` over valid integer tokens.

    Values that are all ``<= 0`` are treated as log-probabilities.  Tokens outside
    ``[low, high]`` or not integers are dropped and the rest renormalised.
    """
    items: dict[int, float] = {}
    as_logprobs = bool(probabilities) and all(float(v) <= 0 for v in probabilities.values())
    for token, value in probabilities.items():
        try:
            s = int(str(token).strip())
        except ValueError:
            continue
        if not (low <= s <= high):
            continue
        p = math.exp(float(value)) if as_logprobs else float(value)
        items[s] = items.get(s, 0.0) + p
    total = sum(items.values())
    if total <= 0:
        raise JudgeError("No probability mass on valid score tokens")
    dist = {s: p / total for s, p in sorted(items.items())}
    return sum(s * p for s, p in dist.items()), dist


class GEval(JudgedMetric):
    """G-Eval: criteria → generated evaluation steps (cached) → 0-10 score → [0, 1].

    Parameters
    ----------
    criteria:
        Natural-language description of what to judge (or give ``evaluation_steps``).
    evaluation_steps:
        Explicit steps; skips step generation.
    evaluation_params:
        Sample fields shown to the judge (default: input, actual and expected output,
        context).  Empty fields are omitted.
    rubric:
        Optional ``{(lo, hi) or "lo-hi" or int: expected outcome}`` score bands.
    score_probabilities:
        Optional ``fn(prompt) -> {token: prob | logprob}`` exposing the judge's
        top-logprobs at the score position.  When given, the score is the
        probability-weighted mean over valid integers (G-Eval eq. 1); otherwise the
        judge's integer score is used (averaged over ``n_samples`` calls).
    strict_mode:
        Binary scoring: 1 only for the maximum score; threshold becomes 1.
    """

    name = "g_eval"

    def __init__(
        self,
        llm: Any,
        *,
        criteria: str | None = None,
        evaluation_steps: Sequence[str] | None = None,
        evaluation_params: Sequence[str] = (
            "user_input",
            "response",
            "reference",
            "retrieved_contexts",
        ),
        rubric: Mapping[Any, str] | None = None,
        score_range: tuple[int, int] = (0, 10),
        score_probabilities: ScoreProbabilities | None = None,
        n_samples: int = 1,
        strict_mode: bool = False,
        name: str | None = None,
        threshold: float | None = 0.5,
    ) -> None:
        if not criteria and not evaluation_steps:
            raise ValueError("GEval needs criteria or evaluation_steps")
        super().__init__(llm, threshold=1.0 if strict_mode else threshold)
        if name:
            object.__setattr__(self, "name", name)  # per-instance metric id
        self.criteria = criteria
        self.evaluation_steps = list(evaluation_steps) if evaluation_steps else None
        self.evaluation_params = list(evaluation_params)
        self.rubric = dict(rubric) if rubric else None
        self.low, self.high = score_range
        if strict_mode:
            self.low, self.high = 0, 1
        self.score_probabilities = score_probabilities
        self.n_samples = max(1, n_samples)
        self.strict_mode = strict_mode
        self._steps_cache: dict[str, list[str]] = {}
        self._lock = threading.Lock()

    def _rubric_text(self) -> str | None:
        if not self.rubric:
            return None
        lines = []
        for band, outcome in self.rubric.items():
            label = f"{band[0]}-{band[1]}" if isinstance(band, (tuple, list)) else str(band)
            lines.append(f"{label}: {outcome}")
        return "\n".join(lines)

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        steps = self.evaluation_steps
        if steps is None:
            key = self.criteria or ""
            with self._lock:
                steps = self._steps_cache.get(key)
            if steps is None:
                steps = yield JudgeCall(
                    LLMJudge.build_prompt(
                        "Generate 3-4 concise, concrete evaluation steps a grader should "
                        "follow to assess an AI output against the criteria below.",
                        {"Criteria": key, "Fields available": self.evaluation_params},
                        '{"steps": ["...", "..."]}',
                    ),
                    list_of_strings("steps"),
                )
                if not steps:
                    raise JudgeError("Judge generated no evaluation steps")
                with self._lock:
                    self._steps_cache[key] = list(steps)
        payload = sample_payload(sample, self.evaluation_params)
        if not payload:
            raise DatasetError(f"Sample {sample.id!r} has none of {self.evaluation_params}")
        instructions = "Evaluate the AI output using these steps:\n" + "\n".join(
            f"{i}. {s}" for i, s in enumerate(steps, 1)
        )
        if self.criteria:
            instructions = f"Criteria: {self.criteria}\n\n{instructions}"
        rubric = self._rubric_text()
        if rubric:
            instructions += f"\n\nScoring rubric:\n{rubric}"
        instructions += (
            f"\n\nGive an integer score from {self.low} (worst) to {self.high} (best)."
            if not self.strict_mode
            else "\n\nGive 1 if the output fully satisfies the criteria, else 0."
        )
        prompt = LLMJudge.build_prompt(
            instructions,
            payload,
            f'{{"reason": "...", "score": <integer {self.low}-{self.high}>}}',
        )
        low, high = self.low, self.high
        details: dict[str, Any] = {"evaluation_steps": steps}
        reason: str | None
        if self.score_probabilities is not None:
            probs = yield FnCall(self.score_probabilities, (prompt,))
            raw, dist = weighted_score(probs, low=low, high=high)
            details["distribution"] = dist
            reason = "probability-weighted G-Eval score"
        else:
            raws: list[float] = []
            reason = None
            for _ in range(self.n_samples):
                data = yield JudgeCall(
                    prompt,
                    lambda d: {
                        **require_keys("score")(d),
                        "score": as_float(d["score"], low=low, high=high),
                    },
                )
                raws.append(round(data["score"]))
                reason = reason or data.get("reason")
            raw = sum(raws) / len(raws)
            details["samples"] = raws
        details["raw_score"] = raw
        norm = (raw - low) / (high - low) if high > low else 0.0
        if self.strict_mode:
            norm = 1.0 if norm >= 1.0 - 1e-9 else 0.0
        return self.result(norm, reason=reason, **details)


class Criterion(BaseModel):
    """One rubric criterion.  Without ``levels`` it is a binary checklist item."""

    name: str
    description: str = ""
    weight: float = 1.0
    levels: dict[int, str] | None = None


def parse_rubric(rubric: Any) -> tuple[list[Criterion] | None, dict[int, str] | None]:
    """Accept a ``{score: description}`` Likert rubric (Ragas ``score1_description``
    keys too), a list of criteria (dicts or :class:`Criterion`) or a criteria string."""
    if rubric is None:
        return None, None
    if isinstance(rubric, str):
        return [Criterion(name="criteria", description=rubric)], None
    if isinstance(rubric, Mapping):
        if "criteria" in rubric and isinstance(rubric["criteria"], list):
            return parse_rubric(rubric["criteria"])
        levels: dict[int, str] = {}
        for key, desc in rubric.items():
            digits = "".join(ch for ch in str(key) if ch.isdigit())
            if not digits:
                break
            levels[int(digits)] = str(desc)
        else:
            if levels:
                return None, dict(sorted(levels.items()))
        return [Criterion(name=str(k), description=str(v)) for k, v in rubric.items()], None
    crits = [c if isinstance(c, Criterion) else Criterion.model_validate(c) for c in rubric]
    if not crits:
        raise DatasetError("Empty rubric")
    return crits, None


class RubricScore(JudgedMetric):
    """Rubric judge (Ragas ``RubricsScore`` + checklist decomposition).

    * Likert rubric ``{1: "...", ..., 5: "..."}``: one integer score, normalised
      ``(s - min) / (max - min)``.
    * Criteria list: each criterion gets a reason and a score — binary (0/1) or one of
      its ``levels`` — normalised and combined as a weighted mean.

    The rubric comes from the constructor or per-sample ``sample.rubric``.
    """

    name = "rubric_score"

    def __init__(
        self,
        llm: Any,
        rubric: Any = None,
        *,
        evaluation_params: Sequence[str] = ("user_input", "response", "reference"),
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(llm, threshold=threshold)
        self.rubric = rubric
        self.evaluation_params = list(evaluation_params)

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        criteria, levels = parse_rubric(self.rubric if self.rubric is not None else sample.rubric)
        if criteria is None and levels is None:
            raise DatasetError("RubricScore needs a rubric (constructor or sample.rubric)")
        payload = sample_payload(sample, self.evaluation_params)
        if levels is not None:
            low, high = min(levels), max(levels)
            data = yield JudgeCall(
                LLMJudge.build_prompt(
                    "Score the AI output with this rubric (pick the best matching level).",
                    {**payload, "Rubric": {str(k): v for k, v in levels.items()}},
                    f'{{"reason": "...", "score": <integer {low}-{high}>}}',
                ),
                lambda d: {
                    **require_keys("score")(d),
                    "score": as_float(d["score"], low=low, high=high),
                },
            )
            s = round(data["score"])
            return self.result(
                (s - low) / (high - low) if high > low else 1.0,
                reason=data.get("reason"),
                raw_score=s,
            )
        assert criteria is not None
        spec_rows = []
        for c in criteria:
            if c.levels:
                spec_rows.append({"name": c.name, "description": c.description,
                                  "levels": {str(k): v for k, v in c.levels.items()}})  # fmt: skip
            else:
                spec_rows.append(
                    {"name": c.name, "description": c.description, "levels": "0 or 1"}
                )
        items = yield JudgeCall(
            LLMJudge.build_prompt(
                "Assess the AI output against EACH criterion independently. For each, give a "
                "short reason, then a score: 0/1 for binary criteria, or one of the listed "
                "levels.",
                {**payload, "Criteria": spec_rows},
                '{"criteria": [{"name": "...", "reason": "...", "score": <number>}]}',
            ),
            list_of_objects("criteria", "name", "score"),
        )
        by_name = {str(it["name"]): it for it in items}
        total_w = got = 0.0
        per: dict[str, dict[str, Any]] = {}
        for c in criteria:
            it = by_name.get(c.name)
            if it is None:
                raise JudgeError(f"Judge skipped criterion {c.name!r}")
            if c.levels:
                lo, hi = min(c.levels), max(c.levels)
                raw = as_float(it["score"], low=lo, high=hi)
                norm = (raw - lo) / (hi - lo) if hi > lo else 1.0
            else:
                raw = as_float(it["score"])
                norm = 1.0 if raw >= 0.5 else 0.0
            per[c.name] = {
                "score": norm,
                "raw": raw,
                "reason": it.get("reason"),
                "weight": c.weight,
            }
            total_w += c.weight
            got += c.weight * norm
        score = got / total_w if total_w else None
        return self.result(
            score,
            reason="; ".join(f"{n}: {v['reason']}" for n, v in per.items() if v["reason"]),
            criteria=per,
        )


__all__ = ["Criterion", "GEval", "RubricScore", "parse_rubric", "weighted_score"]

"""Pairwise LLM judging with position swap (MT-Bench), Bradley-Terry and Elo."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from ractogateway.evaluation._base import MetricResult
from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._errors import DatasetError
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation.llm._common import JudgeCall, JudgedMetric, JudgePlan, require_keys

_VERDICTS = {
    "a": "first", "1": "first", "first": "first", "response a": "first",
    "b": "second", "2": "second", "second": "second", "response b": "second",
    "tie": "tie", "c": "tie", "equal": "tie", "draw": "tie", "none": "tie",
}  # fmt: skip


def _slot(data: Any) -> dict[str, Any]:
    d = require_keys("winner")(data)
    key = str(d["winner"]).strip().lower().strip("[]\"' .")
    if key not in _VERDICTS:
        raise ValueError(f"Unrecognised pairwise verdict {d['winner']!r}")
    d["winner"] = _VERDICTS[key]
    return d


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / math.sqrt(sxx * syy)


class PairwiseResult(BaseModel):
    """Outcome of one A-vs-B comparison judged in both orders."""

    winner: str  # "A" | "B" | "tie"
    first_order: str  # winner when A was shown first
    swapped_order: str  # winner (mapped back to A/B) when B was shown first
    consistent: bool
    first_slot_picks: int  # how many of the two runs picked whichever came first
    reasons: list[str] = Field(default_factory=list)
    len_a: int = 0
    len_b: int = 0

    @property
    def score(self) -> float:
        return {"A": 1.0, "B": 0.0}.get(self.winner, 0.5)


class PairwiseSummary(BaseModel):
    """Aggregate over many pairwise comparisons."""

    n: int
    wins_a: int
    wins_b: int
    ties: int
    win_rate_a: float | None  # (wins + 0.5·ties) / N
    position_consistency: float | None  # #consistent / N
    first_slot_rate: float | None  # share of single judgments that chose the first slot
    length_win_correlation: float | None  # corr(len(A) - len(B), score_A)
    results: list[PairwiseResult] = Field(default_factory=list)


class PairwiseJudge(JudgedMetric):
    """Judge A vs B twice — (A, B) then (B, A) — and keep only order-consistent wins.

    As a metric it reads A from ``sample.response`` and B from
    ``sample.metadata["response_b"]`` (or a ``response_b`` extra field); score is 1 for
    an A win, 0.5 for a tie / inconsistent verdict, 0 for a B win.
    """

    name = "pairwise_preference"

    def __init__(
        self,
        llm: Any,
        *,
        criteria: str = "Which response better answers the user's question: more helpful, "
        "accurate, relevant and complete? Do not let length or position affect your choice.",
        allow_ties: bool = True,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(llm, threshold=threshold)
        self.criteria = criteria
        self.allow_ties = allow_ties

    def _prompt(self, question: str, first: str, second: str, reference: str | None) -> str:
        payload: dict[str, Any] = {"Question": question}
        if reference:
            payload["Reference answer"] = reference
        payload["Response A"] = first
        payload["Response B"] = second
        choices = '"A" | "B" | "tie"' if self.allow_ties else '"A" | "B"'
        return LLMJudge.build_prompt(
            self.criteria, payload, f'{{"reason": "...", "winner": {choices}}}'
        )

    def _pair_plan(self, question: str, a: str, b: str, reference: str | None) -> Any:
        first = yield JudgeCall(self._prompt(question, a, b, reference), _slot)
        second = yield JudgeCall(self._prompt(question, b, a, reference), _slot)
        map1 = {"first": "A", "second": "B", "tie": "tie"}[first["winner"]]
        map2 = {"first": "B", "second": "A", "tie": "tie"}[second["winner"]]
        consistent = map1 == map2
        picks = int(first["winner"] == "first") + int(second["winner"] == "first")
        return PairwiseResult(
            winner=map1 if consistent else "tie",
            first_order=map1,
            swapped_order=map2,
            consistent=consistent,
            first_slot_picks=picks,
            reasons=[str(r) for r in (first.get("reason"), second.get("reason")) if r],
            len_a=len(a),
            len_b=len(b),
        )

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        b = sample.metadata.get("response_b") or getattr(sample, "response_b", None)
        if not sample.response or not b:
            raise DatasetError("PairwiseJudge needs response and metadata['response_b']")
        res: PairwiseResult = yield from self._pair_plan(
            sample.user_input or "", sample.response, str(b), sample.reference
        )
        return self.result(
            res.score,
            reason=f"winner={res.winner}; consistent={res.consistent}",
            **res.model_dump(),
        )

    # ── direct API ───────────────────────────────────────────────────────
    def compare(
        self, question: str, a: str, b: str, *, reference: str | None = None
    ) -> PairwiseResult:
        from ractogateway.evaluation.llm._common import drive_sync

        return _unwrap(drive_sync(_wrap(self._pair_plan(question, a, b, reference)), self.judge))

    async def acompare(
        self, question: str, a: str, b: str, *, reference: str | None = None
    ) -> PairwiseResult:
        from ractogateway.evaluation.llm._common import drive_async

        plan = _wrap(self._pair_plan(question, a, b, reference))
        return _unwrap(await drive_async(plan, self.judge))

    def compare_many(self, items: Iterable[Any]) -> PairwiseSummary:
        """*items*: ``(question, a, b)`` tuples or dicts with ``question``/``a``/``b``."""
        return summarize_pairwise([self.compare(*_triple(it)) for it in items])

    async def acompare_many(self, items: Iterable[Any]) -> PairwiseSummary:
        import asyncio

        results = await asyncio.gather(*(self.acompare(*_triple(it)) for it in items))
        return summarize_pairwise(list(results))


def _triple(item: Any) -> tuple[str, str, str]:
    if isinstance(item, Mapping):
        return (
            str(item.get("question") or item.get("user_input") or ""),
            str(item.get("a") or item.get("response_a") or item.get("response")),
            str(item.get("b") or item.get("response_b")),
        )
    q, a, b = item
    return str(q), str(a), str(b)


def _wrap(plan: Any) -> Any:
    """Adapt a plan returning PairwiseResult to the MetricResult-shaped driver."""
    res = yield from plan
    return MetricResult(name="pairwise", score=res.score, details={"_result": res})


def _unwrap(res: MetricResult) -> PairwiseResult:
    out = res.details["_result"]
    assert isinstance(out, PairwiseResult)
    return out


def summarize_pairwise(results: Sequence[PairwiseResult]) -> PairwiseSummary:
    """Win rate, ties, position consistency, first-slot bias and length correlation."""
    n = len(results)
    wins_a = sum(1 for r in results if r.winner == "A")
    wins_b = sum(1 for r in results if r.winner == "B")
    ties = n - wins_a - wins_b
    return PairwiseSummary(
        n=n,
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
        win_rate_a=(wins_a + 0.5 * ties) / n if n else None,
        position_consistency=sum(r.consistent for r in results) / n if n else None,
        first_slot_rate=sum(r.first_slot_picks for r in results) / (2 * n) if n else None,
        length_win_correlation=_pearson(
            [float(r.len_a - r.len_b) for r in results], [r.score for r in results]
        ),
        results=list(results),
    )


Comparison = tuple[Hashable, Hashable, float]
"""``(model_a, model_b, outcome)`` with outcome 1 = a wins, 0 = b wins, 0.5 = tie."""


def _as_comparisons(matches: Iterable[Any]) -> list[Comparison]:
    out: list[Comparison] = []
    for m in matches:
        if len(m) == 2:
            out.append((m[0], m[1], 1.0))  # (winner, loser)
        else:
            outcome = m[2]
            if isinstance(outcome, str):
                outcome = {"a": 1.0, "b": 0.0, "tie": 0.5}[outcome.lower()]
            out.append((m[0], m[1], float(outcome)))
    return out


def bradley_terry(
    matches: Iterable[Any], *, iterations: int = 1000, tol: float = 1e-10, prior: float = 0.1
) -> dict[Hashable, float]:
    """Bradley-Terry strengths via Hunter's MM algorithm, normalised to sum to 1.

    *matches*: ``(winner, loser)`` pairs or ``(a, b, outcome)`` triples (outcome 1 / 0 /
    0.5 or ``"a"`` / ``"b"`` / ``"tie"``).  Ties count half a win each; ``prior``
    pseudo-ties per opponent pair keep undefeated / winless models finite.
    """
    comps = _as_comparisons(matches)
    wins: dict[Hashable, float] = defaultdict(float)
    games: dict[tuple[Hashable, Hashable], float] = defaultdict(float)
    players: list[Hashable] = []
    for a, b, o in comps:
        for p in (a, b):
            if p not in players:
                players.append(p)
        wins[a] += o
        wins[b] += 1 - o
        games[(a, b)] += 1
        games[(b, a)] += 1
    if not players:
        return {}
    if prior > 0:
        for a, b in list(games):
            if a != b:
                games[(a, b)] += prior
                wins[a] += prior / 2
    strength = dict.fromkeys(players, 1.0)
    for _ in range(iterations):
        new: dict[Hashable, float] = {}
        for i in players:
            denom = sum(
                games[(i, j)] / (strength[i] + strength[j])
                for j in players
                if j != i and games.get((i, j))
            )
            new[i] = wins[i] / denom if denom else strength[i]
        total = sum(new.values()) or 1.0
        new = {k: v / total for k, v in new.items()}
        delta = max(abs(new[k] - strength[k]) for k in players)
        strength = new
        if delta < tol:
            break
    return strength


def elo_ratings(
    matches: Iterable[Any], *, k: float = 32.0, initial: float = 1000.0, scale: float = 400.0
) -> dict[Hashable, float]:
    """Sequential Elo ratings over ``(winner, loser)`` / ``(a, b, outcome)`` matches."""
    ratings: dict[Hashable, float] = {}
    for a, b, outcome in _as_comparisons(matches):
        ra, rb = ratings.setdefault(a, initial), ratings.setdefault(b, initial)
        expected_a = 1 / (1 + 10 ** ((rb - ra) / scale))
        ratings[a] = ra + k * (outcome - expected_a)
        ratings[b] = rb + k * ((1 - outcome) - (1 - expected_a))
    return ratings

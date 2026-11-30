"""Deterministic ranked-retrieval metrics (trec_eval / BEIR conventions)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation.rag._flow import set_instance_name
from ractogateway.evaluation.retrieval._matching import Ranking, build_ranking


# ── pure formulas ─────────────────────────────────────────────────────────
def _top(values: Sequence[Any], k: int | None) -> list[Any]:
    return list(values if k is None else values[:k])


def hit_rate(relevant: Sequence[bool], k: int | None = None) -> float:
    """``1[exists i <= k: r_i relevant]``."""
    return float(any(_top(relevant, k)))


def recall_at_k(
    relevant: Sequence[bool], n_relevant: int, k: int | None = None, *, capped: bool = False
) -> float | None:
    """``|top_k ∩ Rel| / |Rel|`` (``capped``: BEIR ``/ min(k, |Rel|)``)."""
    if n_relevant <= 0:
        return None
    hits = sum(bool(x) for x in _top(relevant, k))
    denom = min(k, n_relevant) if (capped and k is not None) else n_relevant
    return hits / denom


def precision_at_k(
    relevant: Sequence[bool], k: int | None = None, *, denominator: str = "k"
) -> float:
    """``|top_k ∩ Rel| / k`` (trec).  ``denominator="retrieved"`` divides by ``len(top_k)``."""
    top = _top(relevant, k)
    denom = len(top) if (denominator == "retrieved" or k is None) else k
    return sum(top) / denom if denom else 0.0


def reciprocal_rank(relevant: Sequence[bool], k: int | None = None) -> float:
    """``1 / rank of the first relevant`` within the top k (0 if none)."""
    for i, rel in enumerate(_top(relevant, k), start=1):
        if rel:
            return 1.0 / i
    return 0.0


def average_precision_at_k(
    relevant: Sequence[bool],
    n_relevant: int,
    k: int | None = None,
    *,
    denominator: str = "min",
) -> float | None:
    """``sum_{i<=k} P@i * rel_i / D``.

    ``D``: ``"min"`` = ``min(|Rel|, k)`` (default), ``"relevant"`` = ``|Rel|``
    (trec_eval), ``"retrieved"`` = relevant retrieved in the top k (Ragas).
    """
    if n_relevant <= 0:
        return None
    top = _top(relevant, k)
    hits = 0
    total = 0.0
    for i, rel in enumerate(top, start=1):
        if rel:
            hits += 1
            total += hits / i
    if denominator == "relevant":
        denom = n_relevant
    elif denominator == "retrieved":
        denom = hits
    else:
        denom = min(n_relevant, k) if k is not None else n_relevant
    return total / denom if denom else 0.0


def _gain(grade: float, gain: str) -> float:
    return (2.0**grade - 1.0) if gain in ("exp", "exponential") else grade


def dcg(grades: Sequence[float], k: int | None = None, *, gain: str = "linear") -> float:
    """``sum_{i<=k} g(rel_i) / log2(i + 1)``."""
    return sum(_gain(g, gain) / math.log2(i + 1) for i, g in enumerate(_top(grades, k), start=1))


def ndcg_at_k(
    grades: Sequence[float],
    ideal: Sequence[float],
    k: int | None = None,
    *,
    gain: str = "linear",
) -> float | None:
    """``DCG@k / IDCG@k``; IDCG sorts *all* judged positive grades (``ideal``)."""
    best = dcg(sorted(ideal, reverse=True), k, gain=gain)
    if best <= 0:
        return None
    return dcg(grades, k, gain=gain) / best


def r_precision(relevant: Sequence[bool], n_relevant: int) -> float | None:
    """Precision at ``R = |Rel|``."""
    if n_relevant <= 0:
        return None
    return sum(relevant[:n_relevant]) / n_relevant


# ── metric classes ────────────────────────────────────────────────────────
class RetrievalMetric(BaseMetric):
    """Base for ``@k`` retrieval metrics over ids (or text matches as fallback).

    Queries without relevant gold return ``score=None`` (``details["skipped"]``)
    so they are excluded from aggregates.  Retrieved lists are deduplicated
    (first occurrence kept); ``k`` larger than the list is fine.
    """

    base_name = "retrieval"
    uses_llm = False
    required_fields = ()

    def __init__(
        self,
        k: int | None = None,
        *,
        match_mode: str = "auto",
        match_threshold: float = 0.5,
        prefer: str = "ids",
        threshold: float | None = None,
    ) -> None:
        super().__init__(threshold=threshold)
        if k is not None and k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.match_mode = match_mode
        self.match_threshold = match_threshold
        self.prefer = prefer
        set_instance_name(self, self.base_name if k is None else f"{self.base_name}@{k}")

    def _compute(self, ranking: Ranking) -> float | None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _score(self, sample: GoldenSample) -> MetricResult:
        ranking = build_ranking(
            sample,
            match_mode=self.match_mode,
            match_threshold=self.match_threshold,
            prefer=self.prefer,
        )
        details: dict[str, Any] = {
            "k": self.k,
            "source": ranking.source,
            "n_relevant": ranking.n_relevant,
            "n_retrieved": len(ranking.gains),
            "duplicates_removed": ranking.duplicates_removed,
        }
        if ranking.source == "text":
            details["redundant_matches"] = ranking.redundant
        if ranking.n_relevant == 0:
            return self.result(
                None, reason="No relevant gold for this query.", skipped=True, **details
            )
        rank = next((i for i, r in enumerate(ranking.relevant, start=1) if r), None)
        details["first_relevant_rank"] = rank
        return self.result(self._compute(ranking), **details)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(k={self.k})"


class HitRate(RetrievalMetric):
    """Hit rate / success@k: any relevant item in the top k."""

    base_name = "hit_rate"

    def _compute(self, ranking: Ranking) -> float | None:
        return hit_rate(ranking.relevant, self.k)


class RecallAtK(RetrievalMetric):
    """Recall@k: ``|top_k ∩ Rel| / |Rel|`` (``capped=True``: BEIR capped recall)."""

    base_name = "recall"

    def __init__(self, k: int | None = None, *, capped: bool = False, **kwargs: Any) -> None:
        super().__init__(k, **kwargs)
        self.capped = capped

    def _compute(self, ranking: Ranking) -> float | None:
        return recall_at_k(ranking.relevant, ranking.n_relevant, self.k, capped=self.capped)


class PrecisionAtK(RetrievalMetric):
    """Precision@k: ``|top_k ∩ Rel| / k``.

    ``denominator="retrieved"`` divides by the number actually returned.  In
    text-matching mode ``credit_redundant=True`` (default) counts every chunk
    that matches a gold context, even one already matched by a higher chunk.
    """

    base_name = "precision"

    def __init__(
        self,
        k: int | None = None,
        *,
        denominator: str = "k",
        credit_redundant: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(k, **kwargs)
        if denominator not in ("k", "retrieved"):
            raise ValueError("denominator must be 'k' or 'retrieved'")
        self.denominator = denominator
        self.credit_redundant = credit_redundant

    def _compute(self, ranking: Ranking) -> float | None:
        flags = ranking.matched if self.credit_redundant else ranking.relevant
        return precision_at_k(flags, self.k, denominator=self.denominator)


class F1AtK(RetrievalMetric):
    """Harmonic mean of precision@k and recall@k."""

    base_name = "f1"

    def _compute(self, ranking: Ranking) -> float | None:
        p = precision_at_k(ranking.relevant, self.k)
        r = recall_at_k(ranking.relevant, ranking.n_relevant, self.k) or 0.0
        return 0.0 if p + r == 0 else 2 * p * r / (p + r)


class MRR(RetrievalMetric):
    """Reciprocal rank of the first relevant item in the top k (MRR when averaged)."""

    base_name = "mrr"

    def _compute(self, ranking: Ranking) -> float | None:
        return reciprocal_rank(ranking.relevant, self.k)


class MAP(RetrievalMetric):
    """Average precision@k (MAP when averaged); ``denominator`` = min | relevant | retrieved."""

    base_name = "map"

    def __init__(self, k: int | None = None, *, denominator: str = "min", **kwargs: Any) -> None:
        super().__init__(k, **kwargs)
        if denominator not in ("min", "relevant", "retrieved"):
            raise ValueError("denominator must be 'min', 'relevant' or 'retrieved'")
        self.denominator = denominator

    def _compute(self, ranking: Ranking) -> float | None:
        return average_precision_at_k(
            ranking.relevant, ranking.n_relevant, self.k, denominator=self.denominator
        )


class NDCG(RetrievalMetric):
    """nDCG@k with graded relevance; ``gain="linear"`` (trec_eval / BEIR) or
    ``"exponential"`` (``2^rel - 1``).  IDCG uses every judged relevant item."""

    base_name = "ndcg"

    def __init__(self, k: int | None = None, *, gain: str = "linear", **kwargs: Any) -> None:
        super().__init__(k, **kwargs)
        if gain not in ("linear", "exp", "exponential"):
            raise ValueError("gain must be 'linear' or 'exponential'")
        self.gain = gain

    def _compute(self, ranking: Ranking) -> float | None:
        return ndcg_at_k(ranking.gains, ranking.ideal, self.k, gain=self.gain)


class RPrecision(RetrievalMetric):
    """R-precision: precision at rank ``R = |Rel|`` (``k`` is ignored)."""

    base_name = "r_precision"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.pop("k", None)
        super().__init__(None, **kwargs)

    def _compute(self, ranking: Ranking) -> float | None:
        return r_precision(ranking.relevant, ranking.n_relevant)


#: name -> class, used by :class:`RetrieverEvaluator`
RETRIEVAL_METRICS: dict[str, type[RetrievalMetric]] = {
    "hit_rate": HitRate,
    "recall": RecallAtK,
    "precision": PrecisionAtK,
    "f1": F1AtK,
    "mrr": MRR,
    "map": MAP,
    "ndcg": NDCG,
}


__all__ = [
    "MAP",
    "MRR",
    "NDCG",
    "RETRIEVAL_METRICS",
    "F1AtK",
    "HitRate",
    "PrecisionAtK",
    "RPrecision",
    "RecallAtK",
    "RetrievalMetric",
    "average_precision_at_k",
    "dcg",
    "hit_rate",
    "ndcg_at_k",
    "precision_at_k",
    "r_precision",
    "recall_at_k",
    "reciprocal_rank",
]

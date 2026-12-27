"""Turn a sample into a judged ranking (ids first, text matching as fallback)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._errors import DatasetError
from ractogateway.evaluation._text import normalize_answer, text_matches


@dataclass
class Ranking:
    """Judged ranking of one query's (deduplicated) retrieved list.

    ``gains[i]`` is the relevance grade credited to position ``i`` — a gold item
    is credited once, at the first position that retrieves / matches it.
    ``matched[i]`` is True when position ``i`` matches *any* gold item (also an
    already-credited one).  ``ideal`` holds every positive grade, descending.
    """

    gains: list[float]
    matched: list[bool]
    ideal: list[float]
    source: str
    duplicates_removed: int = 0
    redundant: int = 0
    retrieved: list[str] = field(default_factory=list)

    @property
    def n_relevant(self) -> int:
        return len(self.ideal)

    @property
    def relevant(self) -> list[bool]:
        return [g > 0 for g in self.gains]


def _dedupe(items: list[str], *, by_text: bool = False) -> tuple[list[str], int]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        k = normalize_answer(item) if by_text else item
        if k in seen:
            continue
        seen.add(k)
        out.append(item)
    return out, len(items) - len(out)


def _id_grades(sample: GoldenSample) -> dict[str, float] | None:
    if sample.relevance is None and sample.reference_context_ids is None:
        return None
    grades: dict[str, float] = {}
    for rid in sample.reference_context_ids or []:
        grades[str(rid)] = 1.0
    for rid, grade in (sample.relevance or {}).items():
        grades[str(rid)] = float(grade)
    return {k: v for k, v in grades.items() if v > 0}


def _text_gold(sample: GoldenSample) -> tuple[list[str], list[float]]:
    """Gold passages with content, and their relevance grades."""
    contexts = sample.reference_contexts or []
    ref_ids = sample.reference_context_ids or []
    grades = [1.0] * len(contexts)
    if sample.relevance and len(ref_ids) == len(contexts):
        grades = [float(sample.relevance.get(str(i), 1.0)) for i in ref_ids]
    kept = [(g, w) for g, w in zip(contexts, grades, strict=True) if normalize_answer(g)]
    return [g for g, _ in kept], [w for _, w in kept]


def _rank_by_ids(retrieved_ids: list[str], grades: dict[str, float]) -> Ranking:
    retrieved, dups = _dedupe([str(i) for i in retrieved_ids])
    gains = [grades.get(r, 0.0) for r in retrieved]
    return Ranking(
        gains=gains,
        matched=[g > 0 for g in gains],
        ideal=sorted(grades.values(), reverse=True),
        source="ids",
        duplicates_removed=dups,
        retrieved=retrieved,
    )


def _rank_by_text(sample: GoldenSample, mode: str, threshold: float) -> Ranking:
    gold = {j: (g, w) for j, (g, w) in enumerate(zip(*_text_gold(sample), strict=True)) if w > 0}
    retrieved, dups = _dedupe(list(sample.retrieved_contexts or []), by_text=True)
    claimed: set[int] = set()
    ranking = Ranking(
        gains=[],
        matched=[],
        ideal=sorted((w for _, w in gold.values()), reverse=True),
        source="text",
        duplicates_removed=dups,
        retrieved=retrieved,
    )
    for chunk in retrieved:
        hits = [
            j
            for j, (g, _) in gold.items()
            if text_matches(chunk, g, mode=mode, threshold=threshold)
        ]
        fresh = [j for j in hits if j not in claimed]
        ranking.matched.append(bool(hits))
        if fresh:
            best = max(fresh, key=lambda j: gold[j][1])
            claimed.add(best)
            ranking.gains.append(gold[best][1])
        else:
            ranking.gains.append(0.0)
            ranking.redundant += bool(hits)
    return ranking


def build_ranking(
    sample: GoldenSample,
    *,
    match_mode: str = "auto",
    match_threshold: float = 0.5,
    prefer: str = "ids",
) -> Ranking:
    """Judge ``sample``'s retrieved list against its gold.

    ``prefer="ids"`` uses ``retrieved_context_ids`` vs ``reference_context_ids`` /
    ``relevance`` when both sides exist, else matches ``retrieved_contexts`` to
    ``reference_contexts`` with :func:`text_matches` (``match_mode``,
    ``match_threshold``).  ``prefer="text"`` reverses the order.
    """
    grades = _id_grades(sample)
    ids = sample.retrieved_context_ids
    can_text = sample.retrieved_contexts is not None and sample.reference_contexts is not None
    if ids is not None and grades is not None and (prefer == "ids" or not can_text):
        return _rank_by_ids(ids, grades)
    if not can_text:
        raise DatasetError(
            f"Sample {sample.id!r} needs retrieved_context_ids + reference_context_ids/relevance "
            "or retrieved_contexts + reference_contexts"
        )
    return _rank_by_text(sample, match_mode, match_threshold)


__all__ = ["Ranking", "build_ranking"]

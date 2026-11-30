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
    can_ids = sample.retrieved_context_ids is not None and grades is not None
    can_text = sample.retrieved_contexts is not None and sample.reference_contexts is not None
    use_ids = can_ids and (prefer == "ids" or not can_text)
    if use_ids and grades is not None:
        retrieved, dups = _dedupe([str(i) for i in sample.retrieved_context_ids or []])
        id_gains = [grades.get(r, 0.0) for r in retrieved]
        return Ranking(
            gains=id_gains,
            matched=[g > 0 for g in id_gains],
            ideal=sorted(grades.values(), reverse=True),
            source="ids",
            duplicates_removed=dups,
            retrieved=retrieved,
        )
    if not can_text:
        raise DatasetError(
            f"Sample {sample.id!r} needs retrieved_context_ids + reference_context_ids/relevance "
            "or retrieved_contexts + reference_contexts"
        )
    gold = [g for g in sample.reference_contexts or [] if normalize_answer(g)]
    ref_ids = sample.reference_context_ids or []
    gold_grades = [1.0] * len(gold)
    if sample.relevance and len(ref_ids) == len(sample.reference_contexts or []):
        gold_grades = [
            float(sample.relevance.get(str(i), 1.0))
            for i, g in zip(ref_ids, sample.reference_contexts or [], strict=True)
            if normalize_answer(g)
        ]
    retrieved, dups = _dedupe(list(sample.retrieved_contexts or []), by_text=True)
    claimed: set[int] = set()
    gains: list[float] = []
    matched: list[bool] = []
    redundant = 0
    for chunk in retrieved:
        hits = [
            j
            for j, g in enumerate(gold)
            if gold_grades[j] > 0
            and text_matches(chunk, g, mode=match_mode, threshold=match_threshold)
        ]
        fresh = [j for j in hits if j not in claimed]
        if fresh:
            best = max(fresh, key=lambda j: gold_grades[j])
            claimed.add(best)
            gains.append(gold_grades[best])
        else:
            gains.append(0.0)
            redundant += bool(hits)
        matched.append(bool(hits))
    return Ranking(
        gains=gains,
        matched=matched,
        ideal=sorted((g for g in gold_grades if g > 0), reverse=True),
        source="text",
        duplicates_removed=dups,
        redundant=redundant,
        retrieved=retrieved,
    )


__all__ = ["Ranking", "build_ranking"]

"""LLM-judged retrieval relevance for queries without relevance labels."""

from __future__ import annotations

from typing import Any

from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation._text import normalize_answer
from ractogateway.evaluation.rag._flow import Ask, Flow, FlowMetric, need, set_instance_name
from ractogateway.evaluation.rag._prompts import clamp, to_number, v_single
from ractogateway.evaluation.retrieval._metrics import ndcg_at_k, reciprocal_rank

_BINARY = (
    "Is the passage relevant to the search query, i.e. does it contain information that "
    "helps answer it? Reason first, then verdict 1 (relevant) or 0 (not relevant)."
)
_GRADED = (
    "Grade how relevant the passage is to the search query: 0 = nothing to do with the "
    "query, 1 = related but does not answer it, 2 = partly answers it, 3 = dedicated to the "
    "query and contains the exact answer. Reason first."
)


class LLMContextRelevance(FlowMetric):
    """Judge every top-k retrieved chunk against ``user_input`` (no labels needed).

    Binary (default) or ``graded=True`` (UMBRELA-style 0-3).  The score is the
    mean judged relevance of the top k (precision@k by judge; graded: mean
    grade / 3; a grade >= 2 counts as relevant for MRR).  ``details`` keep the
    judged ``grades`` (reusable as qrels), plus judged nDCG and reciprocal rank.
    Duplicate chunks are judged once.  Nothing retrieved -> 0.
    """

    name = "llm_context_relevance"
    required_fields = ("user_input",)

    def __init__(
        self,
        llm: Any = None,
        k: int | None = None,
        *,
        graded: bool = False,
        threshold: float | None = None,
        max_context_chars: int | None = 4000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        self.k = k
        self.graded = graded
        if k is not None:
            set_instance_name(self, f"{self.name}@{k}")

    def _flow(self, sample: GoldenSample) -> Flow:
        query: str = need(sample, "user_input")
        seen: set[str] = set()
        chunks: list[str] = []
        for c in need(sample, "retrieved_contexts"):
            key = normalize_answer(c)
            if key not in seen:
                seen.add(key)
                chunks.append(c)
        chunks = self.contexts(chunks if self.k is None else chunks[: self.k])
        if not chunks:
            return self.result(0.0, reason="Nothing retrieved.", grades=[])
        top = 3.0 if self.graded else 1.0
        spec = (
            '{"reason": "...", "score": 0-3}'
            if self.graded
            else '{"reason": "...", "verdict": 0 or 1}'
        )
        grades: list[float] = yield [
            Ask(
                LLMJudge.build_prompt(
                    _GRADED if self.graded else _BINARY, {"Query": query, "Passage": c}, spec
                ),
                v_single(
                    ("score", "verdict", "relevance"),
                    lambda x: clamp(to_number(x), 0.0, top),
                ),
            )
            for c in chunks
        ]
        if not self.graded:
            grades = [float(g >= 0.5) for g in grades]
        score = sum(g / top for g in grades) / len(grades)
        relevant = [g >= 2 if self.graded else g >= 1 for g in grades]
        return self.result(
            score,
            reason=f"{sum(relevant)}/{len(grades)} chunks judged relevant.",
            grades=grades,
            judged_ndcg=ndcg_at_k(grades, grades, None),
            judged_mrr=reciprocal_rank(relevant),
        )


__all__ = ["LLMContextRelevance"]

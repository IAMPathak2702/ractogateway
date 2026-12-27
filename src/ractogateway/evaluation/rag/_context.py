"""LLM-judged context metrics: precision, recall, entity recall, relevance, noise."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import Any

from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._errors import JudgeError
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation._text import fuzzy_ratio, split_sentences
from ractogateway.evaluation.rag._flow import Ask, Flow, FlowMetric, need, set_instance_name
from ractogateway.evaluation.rag._generation import entailment, extract_claims_many
from ractogateway.evaluation.rag._prompts import (
    _as_list,
    clamp,
    join_contexts,
    nli_ask,
    to_binary,
    to_number,
    v_single,
    v_strings,
    v_verdicts,
)

_EPS = 1e-10


def average_precision(verdicts: Sequence[float]) -> float:
    """Ragas context precision: ``sum_k P@k * v_k / (sum_k v_k + 1e-10)``.

    >>> round(average_precision([1, 0, 1]), 4)   # (1 + 2/3) / 2
    0.8333
    """
    hits = 0.0
    total = 0.0
    for k, v in enumerate(verdicts, start=1):
        hits += v
        total += (hits / k) * v
    return total / (sum(verdicts) + _EPS)


# ═════════════════════════════════════════════════════════════════════════
class ContextPrecision(FlowMetric):
    """Ragas LLM context precision (rank-aware average precision over chunks).

    Each retrieved chunk is judged *useful* (1) or not (0) for arriving at the
    ``reference`` (or, reference-free, the ``response``).  ``use="auto"`` picks the
    reference when present.  No retrieved contexts -> ``None``.
    """

    name = "context_precision"
    required_fields = ("user_input",)

    def __init__(
        self,
        llm: Any = None,
        *,
        use: str = "auto",
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        if use not in ("auto", "reference", "response"):
            raise ValueError("use must be 'auto', 'reference' or 'response'")
        self.use = use

    def _target(self, sample: GoldenSample) -> tuple[str, str]:
        if self.use == "reference" or (self.use == "auto" and sample.reference):
            return "reference", need(sample, "reference")
        return "response", need(sample, "response")

    def _flow(self, sample: GoldenSample) -> Flow:
        question: str = need(sample, "user_input")
        contexts = self.contexts(need(sample, "retrieved_contexts"))
        used, answer = self._target(sample)
        if not contexts:
            return self.result(None, reason="No retrieved contexts.")
        asks = [
            Ask(
                LLMJudge.build_prompt(
                    "Given the question, the answer and one context, verify whether the "
                    "context was useful in arriving at the given answer. Give a reason, then "
                    "verdict 1 (useful) or 0 (not useful).",
                    {"Question": question, "Context": c, "Answer": answer},
                    '{"reason": "...", "verdict": 0 or 1}',
                ),
                v_single(("verdict", "useful")),
            )
            for c in contexts
        ]
        verdicts: list[int] = yield asks
        score = average_precision(verdicts)
        return self.result(
            score,
            reason=f"{sum(verdicts)}/{len(verdicts)} chunks useful; AP={score:.3f}.",
            verdicts=verdicts,
            judged_against=used,
        )


class ContextPrecisionWithoutReference(ContextPrecision):
    """Reference-free context precision (judges usefulness for the ``response``)."""

    name = "context_precision_without_reference"

    def __init__(self, llm: Any = None, **kwargs: Any) -> None:
        kwargs["use"] = "response"
        super().__init__(llm, **kwargs)


# ═════════════════════════════════════════════════════════════════════════
class ContextRecall(FlowMetric):
    """Ragas LLM context recall: share of reference sentences (or claims, with
    ``decompose="claims"``) attributable to the retrieved contexts.  Empty
    reference -> ``None``; empty contexts -> 0.
    """

    name = "context_recall"
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        decompose: str = "sentences",
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        if decompose not in ("sentences", "claims"):
            raise ValueError("decompose must be 'sentences' or 'claims'")
        self.decompose = decompose

    def _flow(self, sample: GoldenSample) -> Flow:
        reference: str = need(sample, "reference")
        contexts = self.contexts(need(sample, "retrieved_contexts"))
        if self.decompose == "claims":
            (parts,) = yield from extract_claims_many([reference], sample.user_input)
        else:
            parts = split_sentences(reference)
        if not parts:
            return self.result(None, reason="Reference has no statements.")
        if not contexts:
            return self.result(0.0, reason="No contexts.", statements=parts)
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(parts))
        prompt = LLMJudge.build_prompt(
            "Given a context and a reference answer split into numbered statements, decide "
            "for each statement whether it can be attributed to the context: attributed = 1 "
            "if the context supports it, otherwise 0. Give a reason first.",
            {
                "Question": sample.user_input or "",
                "Context": join_contexts(contexts),
                "Statements": numbered,
            },
            '{"classifications": [{"statement": "...", "reason": "...", "attributed": 0 or 1}]}',
        )
        attributed: list[int] = yield Ask(prompt, v_verdicts(len(parts)))
        return self.result(
            sum(attributed) / len(parts),
            reason=f"{sum(attributed)}/{len(parts)} reference statements attributed.",
            statements=parts,
            attributed=attributed,
        )


# ═════════════════════════════════════════════════════════════════════════
def _norm_entity(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    return " ".join(text.strip(" \t\n.,;:!?\"'()[]{}").split())


class ContextEntityRecall(FlowMetric):
    """Ragas context entity recall: ``|E_ctx ∩ E_ref| / |E_ref|``.

    Entities (people, places, dates, numbers, organisations, products) are
    extracted by the judge and normalised; ``fuzzy_threshold`` (e.g. 0.9)
    additionally accepts near-identical spellings.  No reference entities -> ``None``.
    """

    name = "context_entity_recall"
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        fuzzy_threshold: float | None = None,
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        self.fuzzy_threshold = fuzzy_threshold

    @staticmethod
    def _ask(text: str) -> Ask:
        return Ask(
            LLMJudge.build_prompt(
                "Extract every named entity from the text: people, places, organisations, "
                "dates, numbers and quantities, products, events. Keep each entity exactly as "
                "written, once.",
                {"Text": text},
                '{"entities": ["...", ...]}',
            ),
            v_strings,
        )

    def _flow(self, sample: GoldenSample) -> Flow:
        reference: str = need(sample, "reference")
        contexts = self.contexts(need(sample, "retrieved_contexts"))
        if not reference.strip():
            return self.result(None, reason="Empty reference.")
        asks = [self._ask(reference)]
        if contexts:
            asks.append(self._ask("\n\n".join(contexts)))
        replies: list[list[str]] = yield asks
        ref_ents = {e for e in map(_norm_entity, replies[0]) if e}
        ctx_ents = {e for e in map(_norm_entity, replies[1]) if e} if contexts else set()
        if not ref_ents:
            return self.result(None, reason="Reference has no entities.")

        def found(e: str) -> bool:
            if e in ctx_ents:
                return True
            fz = self.fuzzy_threshold
            return fz is not None and any(fuzzy_ratio(e, c) >= fz for c in ctx_ents)

        hit = sorted(e for e in ref_ents if found(e))
        return self.result(
            len(hit) / len(ref_ents),
            reason=f"{len(hit)}/{len(ref_ents)} reference entities in contexts.",
            reference_entities=sorted(ref_ents),
            context_entities=sorted(ctx_ents),
            matched=hit,
        )


# ═════════════════════════════════════════════════════════════════════════
def _v_labelled_statements(data: Any) -> list[tuple[str, int]]:
    out = []
    for item in _as_list(data):
        if not isinstance(item, dict):
            raise ValueError("Each statement must be an object")
        text = str(item.get("statement", "")).strip()
        if text:
            out.append((text, to_binary(item.get("verdict", item.get("relevant", 0)))))
    return out


class ContextRelevance(FlowMetric):
    """Relevance of the retrieved contexts to ``user_input``; three ``mode`` values:

    * ``"ragas_nvidia"`` (default, Ragas ``ContextRelevance``): two independent
      templates rate the concatenated contexts 0/1/2; each /2, averaged (a single
      valid rating is used alone).
    * ``"statement"`` (DeepEval): statements of each context labelled relevant;
      ``#relevant / #statements``.
    * ``"chunk"`` (TruLens): each chunk rated 0-3, /3, then ``aggregate`` mean|max.

    Empty contexts -> 0.
    """

    name = "context_relevance"
    required_fields = ("user_input",)

    def __init__(
        self,
        llm: Any = None,
        *,
        mode: str = "ragas_nvidia",
        aggregate: str = "mean",
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        if mode not in ("ragas_nvidia", "statement", "chunk"):
            raise ValueError("mode must be 'ragas_nvidia', 'statement' or 'chunk'")
        if aggregate not in ("mean", "max"):
            raise ValueError("aggregate must be 'mean' or 'max'")
        self.mode = mode
        self.aggregate = aggregate

    def _flow(self, sample: GoldenSample) -> Flow:
        question: str = need(sample, "user_input")
        contexts = self.contexts(need(sample, "retrieved_contexts"))
        if not contexts:
            return self.result(0.0, reason="No contexts.")
        if self.mode == "chunk":
            asks = [
                Ask(
                    LLMJudge.build_prompt(
                        "Rate how relevant the context is to the question on a 0-3 scale: "
                        "0 = unrelated, 1 = related but does not help answer, 2 = partly "
                        "answers, 3 = directly and fully relevant. Reason first.",
                        {"Question": question, "Context": c},
                        '{"reason": "...", "score": 0-3}',
                    ),
                    v_single(("score", "verdict"), lambda x: clamp(to_number(x), 0.0, 3.0)),
                )
                for c in contexts
            ]
            grades: list[float] = yield asks
            normed = [g / 3.0 for g in grades]
            score = max(normed) if self.aggregate == "max" else sum(normed) / len(normed)
            return self.result(score, reason=f"Chunk grades {grades}.", grades=grades)
        if self.mode == "statement":
            asks = [
                Ask(
                    LLMJudge.build_prompt(
                        "Extract the factual statements in the context and label each as "
                        "relevant (1) or irrelevant (0) to the input. Reason first.",
                        {"Input": question, "Context": c},
                        '{"statements": [{"statement": "...", "reason": "...", '
                        '"verdict": 0 or 1}]}',
                    ),
                    _v_labelled_statements,
                )
                for c in contexts
            ]
            per_ctx: list[list[tuple[str, int]]] = yield asks
            flat = [v for ctx in per_ctx for _, v in ctx]
            if not flat:
                return self.result(None, reason="Contexts contain no statements.")
            return self.result(
                sum(flat) / len(flat),
                reason=f"{sum(flat)}/{len(flat)} statements relevant.",
                statements=[[s for s, _ in ctx] for ctx in per_ctx],
            )
        joined = join_contexts(contexts)
        templates = [
            (
                (
                    "Rate how relevant the context is to answering the question: 0 = not "
                    "relevant, 1 = partially relevant, 2 = fully relevant. Reason first."
                ),
                {"Question": question, "Context": joined},
            ),
            (
                (
                    "Does the passage below contain information that answers the user's query? "
                    "Score 2 if it fully answers it, 1 if it partially does, 0 if not at all. "
                    "Explain briefly before scoring."
                ),
                {"Passage": joined, "User query": question},
            ),
        ]
        ratings: list[float | None] = yield [
            Ask(
                LLMJudge.build_prompt(text, payload, '{"reason": "...", "rating": 0, 1 or 2}'),
                v_single(("rating", "score", "verdict"), lambda x: clamp(to_number(x), 0, 2)),
                optional=True,
            )
            for text, payload in templates
        ]
        valid = [r / 2.0 for r in ratings if r is not None]
        if not valid:
            raise JudgeError("Both context-relevance judge templates failed")
        return self.result(sum(valid) / len(valid), reason=f"Ratings {ratings}.", ratings=ratings)


# ═════════════════════════════════════════════════════════════════════════
class NoiseSensitivity(FlowMetric):
    """Ragas noise sensitivity (lower is better).

    Claims of the response and the reference are extracted; each retrieved
    context is NLI-checked against both claim sets.  A context entailing >= 1
    reference claim is *relevant*.  An incorrect response claim (not entailed by
    the reference) counts in ``mode="relevant"`` when a relevant context entails
    it and in ``mode="irrelevant"`` when an irrelevant one does — with
    ``exclusive=True`` (Ragas source) a claim already explained by a relevant
    context is not counted as irrelevant-faithful.  Zero response claims -> ``None``.
    """

    name = "noise_sensitivity"
    higher_is_better = False
    required_fields = ()

    def __init__(
        self,
        llm: Any = None,
        *,
        mode: str = "relevant",
        exclusive: bool = True,
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(
            llm, threshold=threshold, max_context_chars=max_context_chars, max_retries=max_retries
        )
        if mode not in ("relevant", "irrelevant"):
            raise ValueError("mode must be 'relevant' or 'irrelevant'")
        self.mode = mode
        self.exclusive = exclusive
        set_instance_name(self, f"noise_sensitivity_{mode}")

    def _traced(self, relevant: list[bool], entails: list[list[int]], n_claims: int) -> list[bool]:
        """Claims that a context of the kind ``mode`` asks for entails."""

        def backed_by(kind: bool) -> list[bool]:
            rows = [row for row, rel in zip(entails, relevant, strict=True) if rel is kind]
            return [any(row[a] for row in rows) for a in range(n_claims)]

        if self.mode == "relevant":
            return backed_by(True)
        noise = backed_by(False)
        if self.exclusive:
            return [n and not r for n, r in zip(noise, backed_by(True), strict=True)]
        return noise

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        reference: str = need(sample, "reference")
        contexts = self.contexts(need(sample, "retrieved_contexts"))
        ans, gt = yield from extract_claims_many([response, reference], sample.user_input)
        if not ans:
            return self.result(None, reason="Response has no claims.")
        per_ctx: list[list[int]] = yield [nli_ask(c, gt + ans) for c in contexts]
        ans_in_ref = yield from entailment(reference, ans)
        relevant_ctx = [any(v[: len(gt)]) for v in per_ctx]
        traced = self._traced(relevant_ctx, [v[len(gt) :] for v in per_ctx], len(ans))
        hits = sum(1 for t, ok in zip(traced, ans_in_ref, strict=True) if t and not ok)
        return self.result(
            hits / len(ans),
            reason=f"{hits}/{len(ans)} incorrect claims traced to {self.mode} contexts.",
            response_claims=ans,
            reference_claims=gt,
            relevant_contexts=relevant_ctx,
            incorrect_claims=[c for c, ok in zip(ans, ans_in_ref, strict=True) if not ok],
        )


__all__ = [
    "ContextEntityRecall",
    "ContextPrecision",
    "ContextPrecisionWithoutReference",
    "ContextRecall",
    "ContextRelevance",
    "NoiseSensitivity",
    "average_precision",
]

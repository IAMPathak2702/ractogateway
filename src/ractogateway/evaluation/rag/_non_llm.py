"""Deterministic RAG metrics (no judge): lexical, string and embedding based."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._text import (
    exact_match,
    normalize_answer,
    split_sentences,
    text_matches,
    token_containment,
    token_f1,
    tokens,
)
from ractogateway.evaluation.rag._context import average_precision
from ractogateway.evaluation.rag._flow import Embed, Flow, FlowMetric, cosine, need


class ExactMatch(BaseMetric):
    """SQuAD exact match after normalisation (lowercase, no punctuation / articles)."""

    name = "exact_match"
    required_fields = ()

    def _score(self, sample: GoldenSample) -> MetricResult:
        response: str = need(sample, "response")
        reference: str = need(sample, "reference")
        return self.result(exact_match(response, reference))


class TokenF1(BaseMetric):
    """SQuAD token-level F1 between ``response`` and ``reference``."""

    name = "token_f1"
    required_fields = ()

    def _score(self, sample: GoldenSample) -> MetricResult:
        response: str = need(sample, "response")
        reference: str = need(sample, "reference")
        return self.result(token_f1(response, reference))


def tfidf_cosine(a: str, b: str) -> float:
    """Bag-of-words TF-IDF cosine between two texts (smoothed idf, 2-doc corpus)."""
    ta, tb = Counter(tokens(a)), Counter(tokens(b))
    if not ta or not tb:
        return 0.0
    vocab = set(ta) | set(tb)

    def idf(t: str) -> float:
        df = (t in ta) + (t in tb)
        return math.log((1 + 2) / (1 + df)) + 1

    va = [ta[t] * idf(t) for t in vocab]
    vb = [tb[t] * idf(t) for t in vocab]
    return cosine(va, vb)


class SemanticSimilarity(FlowMetric):
    """Cosine similarity of ``response`` and ``reference`` embeddings.

    Without an embedder a dependency-free TF-IDF bag-of-words cosine is used.
    ``rescale=True`` maps cosine ``[-1, 1]`` to ``[0, 1]`` via ``(c + 1) / 2``;
    otherwise negatives clamp to 0.  Embedding failure -> ``None`` with ``error``.
    """

    name = "semantic_similarity"
    uses_llm = False
    required_fields = ()

    def __init__(
        self,
        embedder: Any = None,
        *,
        rescale: bool = False,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(None, embedder=embedder, threshold=threshold)
        self.rescale = rescale

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        reference: str = need(sample, "reference")
        if not response.strip() or not reference.strip():
            return self.result(0.0, reason="Empty text.", backend="none")
        if self.embedder is None:
            sim = tfidf_cosine(response, reference)
            backend = "tfidf"
        else:
            vecs = yield Embed([response, reference], optional=True)
            if vecs is None:
                res = self.result(None, reason="Embedding failed.")
                res.error = "EmbeddingError: embedder raised"
                return res
            sim = cosine(vecs[0], vecs[1])
            backend = "embedding"
        score = (sim + 1) / 2 if self.rescale else max(0.0, sim)
        return self.result(score, reason=f"cosine={sim:.3f}", cosine=sim, backend=backend)


class LexicalFaithfulness(BaseMetric):
    """Token-overlap proxy for faithfulness.

    Each response sentence's support is its best token containment in any
    context.  ``mode="binary"``: share of sentences with support >= ``min_overlap``;
    ``mode="soft"``: mean support.  No sentences -> ``None``; no contexts -> 0.
    """

    name = "lexical_faithfulness"
    required_fields = ()

    def __init__(
        self,
        *,
        min_overlap: float = 0.5,
        mode: str = "binary",
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        if mode not in ("binary", "soft"):
            raise ValueError("mode must be 'binary' or 'soft'")
        self.min_overlap = min_overlap
        self.mode = mode

    def _score(self, sample: GoldenSample) -> MetricResult:
        response: str = need(sample, "response")
        contexts: list[str] = need(sample, "retrieved_contexts")
        sentences = [s for s in split_sentences(response) if tokens(s)]
        if not sentences:
            return self.result(None, reason="Response has no sentences.")
        support = [
            max((token_containment(s, c) for c in contexts), default=0.0) for s in sentences
        ]
        if self.mode == "soft":
            score = sum(support) / len(support)
        else:
            score = sum(v >= self.min_overlap for v in support) / len(support)
        return self.result(score, support=support, sentences=sentences)


class _ContextMatchMetric(BaseMetric):
    required_fields = ()

    def __init__(
        self,
        *,
        mode: str = "auto",
        match_threshold: float = 0.5,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        if mode not in ("auto", "exact", "contains", "token", "fuzzy"):
            raise ValueError("mode must be auto|exact|contains|token|fuzzy")
        self.mode = mode
        self.match_threshold = match_threshold

    def _match(self, candidate: str, gold: str) -> bool:
        return text_matches(candidate, gold, mode=self.mode, threshold=self.match_threshold)


class NonLLMContextRecall(_ContextMatchMetric):
    """``|{ref_j : some retrieved chunk matches ref_j}| / |reference_contexts|``.

    Matching uses :func:`text_matches` (``mode`` / ``match_threshold``).  No
    reference contexts -> ``None``.
    """

    name = "non_llm_context_recall"

    def _score(self, sample: GoldenSample) -> MetricResult:
        retrieved: list[str] = need(sample, "retrieved_contexts")
        refs: list[str] = need(sample, "reference_contexts")
        if not refs:
            return self.result(None, reason="No reference contexts.")
        found = [any(self._match(r, g) for r in retrieved) for g in refs]
        return self.result(
            sum(found) / len(refs),
            reason=f"{sum(found)}/{len(refs)} reference contexts retrieved.",
            found=found,
        )


class NonLLMContextPrecision(_ContextMatchMetric):
    """Ragas non-LLM context precision with reference.

    ``v_k = 1`` if retrieved chunk *k* matches any reference context; score is the
    rank-aware average precision ``sum P@k v_k / (sum v_k + 1e-10)``
    (``ranked=False``: plain ``sum v_k / K``).  No retrieved chunks -> ``None``.
    """

    name = "non_llm_context_precision"

    def __init__(
        self,
        *,
        ranked: bool = True,
        mode: str = "auto",
        match_threshold: float = 0.5,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(mode=mode, match_threshold=match_threshold, threshold=threshold)
        self.ranked = ranked

    def _score(self, sample: GoldenSample) -> MetricResult:
        retrieved: list[str] = need(sample, "retrieved_contexts")
        refs: list[str] = need(sample, "reference_contexts")
        if not retrieved:
            return self.result(None, reason="No retrieved contexts.")
        verdicts = [int(any(self._match(r, g) for g in refs)) for r in retrieved]
        score = average_precision(verdicts) if self.ranked else sum(verdicts) / len(verdicts)
        return self.result(score, verdicts=verdicts)


class StringPresence(BaseMetric):
    """Ragas string presence: 1 if ``reference`` occurs in ``response``.

    ``strings=[...]`` checks those instead (``require="all"`` or ``"any"``).
    ``case_sensitive=False`` by default.
    """

    name = "string_presence"
    required_fields = ()

    def __init__(
        self,
        strings: list[str] | None = None,
        *,
        require: str = "all",
        case_sensitive: bool = False,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        if require not in ("all", "any"):
            raise ValueError("require must be 'all' or 'any'")
        self.strings = strings
        self.require = require
        self.case_sensitive = case_sensitive

    def _prep(self, text: str) -> str:
        return text if self.case_sensitive else text.casefold()

    def _score(self, sample: GoldenSample) -> MetricResult:
        response: str = need(sample, "response")
        needles = self.strings if self.strings is not None else [need(sample, "reference")]
        needles = [n for n in needles if n]
        if not needles:
            return self.result(None, reason="Nothing to look for.")
        hay = self._prep(response)
        hits = [self._prep(n) in hay for n in needles]
        ok = all(hits) if self.require == "all" else any(hits)
        return self.result(float(ok), present=hits)


class ContainsReference(BaseMetric):
    """1 if the SQuAD-normalised ``reference`` is contained in the normalised
    ``response`` (punctuation, case and article insensitive).  Several
    acceptable answers may be given separated by ``||`` — any one suffices.  ASCII
    answers must match on word boundaries; non-ASCII (e.g. CJK) answers as substrings.
    """

    name = "contains_reference"
    required_fields = ()

    def _score(self, sample: GoldenSample) -> MetricResult:
        response: str = need(sample, "response")
        reference: str = need(sample, "reference")
        options = [normalize_answer(r) for r in reference.split("||")]
        options = [o for o in options if o]
        if not options:
            return self.result(None, reason="Empty reference.")
        hay = f" {normalize_answer(response)} "
        hit = next((o for o in options if f" {o} " in hay or (not o.isascii() and o in hay)), None)
        return self.result(float(hit is not None), matched=hit)


__all__ = [
    "ContainsReference",
    "ExactMatch",
    "LexicalFaithfulness",
    "NonLLMContextPrecision",
    "NonLLMContextRecall",
    "SemanticSimilarity",
    "StringPresence",
    "TokenF1",
    "tfidf_cosine",
]

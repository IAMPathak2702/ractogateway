"""Ready-made metric lists."""

from __future__ import annotations

from typing import Any

from ractogateway.evaluation._base import BaseMetric
from ractogateway.evaluation.rag._context import (
    ContextEntityRecall,
    ContextPrecision,
    ContextRecall,
    ContextRelevance,
    NoiseSensitivity,
)
from ractogateway.evaluation.rag._generation import (
    AnswerCorrectness,
    AnswerRelevancy,
    Completeness,
    FactualCorrectness,
    Faithfulness,
    Groundedness,
    HallucinationRate,
)
from ractogateway.evaluation.rag._non_llm import (
    ContainsReference,
    ExactMatch,
    LexicalFaithfulness,
    NonLLMContextPrecision,
    NonLLMContextRecall,
    SemanticSimilarity,
    TokenF1,
)


def rag_metrics(
    llm: Any = None,
    embedder: Any = None,
    *,
    preset: str = "core",
    threshold: float | None = 0.5,
) -> list[BaseMetric]:
    """Return a ready list of RAG metrics.

    * ``"non_llm"`` — exact match, token F1, semantic similarity (TF-IDF without an
      embedder), lexical faithfulness, non-LLM context recall / precision,
      contains-reference.  No judge needed.
    * ``"core"`` — faithfulness, answer relevancy, context precision, context
      recall, factual correctness (needs ``llm``).
    * ``"full"`` — core + entity recall, context relevance, groundedness, noise
      sensitivity (relevant + irrelevant), answer correctness, hallucination
      rate, completeness, and every non-LLM metric.  :class:`CitationAccuracy`,
      the RAGChecker suite and the conversational metrics are opt-in.

    Metrics whose fields a sample lacks record an ``error`` for that sample in
    the report instead of aborting the run.
    """
    non_llm: list[BaseMetric] = [
        ExactMatch(threshold=threshold),
        TokenF1(threshold=threshold),
        SemanticSimilarity(embedder, threshold=threshold),
        LexicalFaithfulness(threshold=threshold),
        NonLLMContextRecall(threshold=threshold),
        NonLLMContextPrecision(threshold=threshold),
        ContainsReference(threshold=threshold),
    ]
    if preset == "non_llm":
        return non_llm
    if preset not in ("core", "full"):
        raise ValueError("preset must be 'core', 'full' or 'non_llm'")
    if llm is None:
        raise ValueError(f"preset={preset!r} needs llm=...; use preset='non_llm' without one")
    core: list[BaseMetric] = [
        Faithfulness(llm, threshold=threshold),
        AnswerRelevancy(llm, embedder=embedder, threshold=threshold),
        ContextPrecision(llm, threshold=threshold),
        ContextRecall(llm, threshold=threshold),
        FactualCorrectness(llm, threshold=threshold),
    ]
    if preset == "core":
        return core
    return [
        *core,
        ContextEntityRecall(llm, threshold=threshold),
        ContextRelevance(llm, threshold=threshold),
        Groundedness(llm, threshold=threshold),
        NoiseSensitivity(llm, mode="relevant", threshold=threshold),
        NoiseSensitivity(llm, mode="irrelevant", threshold=threshold),
        AnswerCorrectness(llm, embedder=embedder, threshold=threshold),
        HallucinationRate(llm, threshold=threshold),
        Completeness(llm, threshold=threshold),
        *non_llm,
    ]


__all__ = ["rag_metrics"]

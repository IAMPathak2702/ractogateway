"""RAG evaluation metrics (Ragas 0.4 / RAGChecker / TruLens / ALCE semantics).

LLM-judged metrics take ``llm=`` (any RactoGateway kit, a ``prompt -> str``
callable or an :class:`~ractogateway.evaluation.LLMJudge`) and, where needed,
``embedder=``.  Every metric runs sync (``score``) and async (``ascore``) and
returns ``score=None`` when the metric is undefined for a sample.

Examples
--------
>>> from ractogateway.evaluation import evaluate
>>> from ractogateway.evaluation.rag import rag_metrics, RAGCheckerEvaluator
>>> report = evaluate("golden.jsonl", rag_metrics(llm=kit, embedder=emb))
>>> report = evaluate("golden.jsonl", RAGCheckerEvaluator(kit).metrics())
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.evaluation.rag._context import (
        ContextEntityRecall,
        ContextPrecision,
        ContextPrecisionWithoutReference,
        ContextRecall,
        ContextRelevance,
        NoiseSensitivity,
        average_precision,
    )
    from ractogateway.evaluation.rag._flow import Ask, Embed, FlowMetric
    from ractogateway.evaluation.rag._generation import (
        AnswerCorrectness,
        AnswerRelevancy,
        CitationAccuracy,
        Completeness,
        FactualCorrectness,
        Faithfulness,
        Groundedness,
        HallucinationRate,
        parse_citations,
    )
    from ractogateway.evaluation.rag._multiturn import (
        ConversationalFaithfulness,
        ConversationalRelevancy,
    )
    from ractogateway.evaluation.rag._non_llm import (
        ContainsReference,
        ExactMatch,
        LexicalFaithfulness,
        NonLLMContextPrecision,
        NonLLMContextRecall,
        SemanticSimilarity,
        StringPresence,
        TokenF1,
        tfidf_cosine,
    )
    from ractogateway.evaluation.rag._presets import rag_metrics
    from ractogateway.evaluation.rag._ragchecker import (
        RAGCHECKER_METRICS,
        EntailmentMatrix,
        RAGCheckerEvaluator,
        RAGCheckerMetric,
    )
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.evaluation.rag._context": (
                "ContextEntityRecall",
                "ContextPrecision",
                "ContextPrecisionWithoutReference",
                "ContextRecall",
                "ContextRelevance",
                "NoiseSensitivity",
                "average_precision",
            ),
            "ractogateway.evaluation.rag._flow": ("Ask", "Embed", "FlowMetric"),
            "ractogateway.evaluation.rag._generation": (
                "AnswerCorrectness",
                "AnswerRelevancy",
                "CitationAccuracy",
                "Completeness",
                "FactualCorrectness",
                "Faithfulness",
                "Groundedness",
                "HallucinationRate",
                "parse_citations",
            ),
            "ractogateway.evaluation.rag._multiturn": (
                "ConversationalFaithfulness",
                "ConversationalRelevancy",
            ),
            "ractogateway.evaluation.rag._non_llm": (
                "ContainsReference",
                "ExactMatch",
                "LexicalFaithfulness",
                "NonLLMContextPrecision",
                "NonLLMContextRecall",
                "SemanticSimilarity",
                "StringPresence",
                "TokenF1",
                "tfidf_cosine",
            ),
            "ractogateway.evaluation.rag._presets": ("rag_metrics",),
            "ractogateway.evaluation.rag._ragchecker": (
                "RAGCHECKER_METRICS",
                "EntailmentMatrix",
                "RAGCheckerEvaluator",
                "RAGCheckerMetric",
            ),
        },
    )


__all__ = [
    "RAGCHECKER_METRICS",
    "AnswerCorrectness",
    "AnswerRelevancy",
    "Ask",
    "CitationAccuracy",
    "Completeness",
    "ContainsReference",
    "ContextEntityRecall",
    "ContextPrecision",
    "ContextPrecisionWithoutReference",
    "ContextRecall",
    "ContextRelevance",
    "ConversationalFaithfulness",
    "ConversationalRelevancy",
    "Embed",
    "EntailmentMatrix",
    "ExactMatch",
    "FactualCorrectness",
    "Faithfulness",
    "FlowMetric",
    "Groundedness",
    "HallucinationRate",
    "LexicalFaithfulness",
    "NoiseSensitivity",
    "NonLLMContextPrecision",
    "NonLLMContextRecall",
    "RAGCheckerEvaluator",
    "RAGCheckerMetric",
    "SemanticSimilarity",
    "StringPresence",
    "TokenF1",
    "average_precision",
    "parse_citations",
    "rag_metrics",
    "tfidf_cosine",
]

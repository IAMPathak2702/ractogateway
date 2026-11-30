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

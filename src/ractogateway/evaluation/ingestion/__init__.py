"""Ingestion-layer evaluation: parsing / OCR, chunking, embeddings, retrievability.

Quick start (no LLM, no network)::

    from ractogateway.evaluation.ingestion import IngestionEvaluator

    report = IngestionEvaluator().run(documents=docs, chunks=chunks, sources=raw_texts)
    print(report.passed, report.health_score)
    print(report.to_markdown())
    for issue in report.filter_issues(min_severity="warning"):
        print(issue.severity, issue.code, issue.location.describe(), issue.message)

Evaluate a :class:`~ractogateway.rag.RactoRAG`'s own reader + chunker on files::

    from ractogateway.evaluation.ingestion import evaluate_rag_ingestion
    report = evaluate_rag_ingestion(rag, "./docs")

Build a golden set from documents (LLM optional)::

    from ractogateway.evaluation.ingestion import SyntheticTestsetGenerator
    dataset = SyntheticTestsetGenerator(llm=kit).generate(docs, testset_size=50)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.evaluation.ingestion._models import (
        CheckResult,
        IngestionIssue,
        IngestionReport,
        IngestionThresholds,
        IssueLocation,
        Severity,
    )
    from ractogateway.evaluation.ingestion._pii import PiiMatch, mask, scan_pii
    from ractogateway.evaluation.ingestion._textlib import (
        MinHasher,
        approx_tokens,
        detect_language,
        dominant_script,
        find_mojibake,
        near_duplicate_pairs,
        simhash,
        word_quality,
    )
    from ractogateway.evaluation.ingestion.evaluator import (
        ALL_CHECKS,
        CHUNK_CHECKS,
        DOCUMENT_CHECKS,
        EMBEDDING_CHECKS,
        RETRIEVAL_CHECKS,
        IngestionEvaluator,
        evaluate_rag_ingestion,
    )
    from ractogateway.evaluation.ingestion.parsing import coverage_stats, extract_headings
    from ractogateway.evaluation.ingestion.retrievability import Retriever, default_retriever
    from ractogateway.evaluation.ingestion.synthetic import (
        DEFAULT_DISTRIBUTION,
        SyntheticTestsetGenerator,
    )
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.evaluation.ingestion._models": (
                "CheckResult",
                "IngestionIssue",
                "IngestionReport",
                "IngestionThresholds",
                "IssueLocation",
                "Severity",
            ),
            "ractogateway.evaluation.ingestion._pii": ("PiiMatch", "mask", "scan_pii"),
            "ractogateway.evaluation.ingestion._textlib": (
                "MinHasher",
                "approx_tokens",
                "detect_language",
                "dominant_script",
                "find_mojibake",
                "near_duplicate_pairs",
                "simhash",
                "word_quality",
            ),
            "ractogateway.evaluation.ingestion.evaluator": (
                "ALL_CHECKS",
                "CHUNK_CHECKS",
                "DOCUMENT_CHECKS",
                "EMBEDDING_CHECKS",
                "RETRIEVAL_CHECKS",
                "IngestionEvaluator",
                "evaluate_rag_ingestion",
            ),
            "ractogateway.evaluation.ingestion.parsing": ("coverage_stats", "extract_headings"),
            "ractogateway.evaluation.ingestion.retrievability": ("Retriever", "default_retriever"),
            "ractogateway.evaluation.ingestion.synthetic": (
                "DEFAULT_DISTRIBUTION",
                "SyntheticTestsetGenerator",
            ),
        },
    )


__all__ = [
    "IngestionEvaluator",
    "IngestionReport",
    "IngestionIssue",
    "IssueLocation",
    "CheckResult",
    "IngestionThresholds",
    "Severity",
    "evaluate_rag_ingestion",
    "SyntheticTestsetGenerator",
    "DEFAULT_DISTRIBUTION",
    "Retriever",
    "default_retriever",
    "ALL_CHECKS",
    "DOCUMENT_CHECKS",
    "CHUNK_CHECKS",
    "EMBEDDING_CHECKS",
    "RETRIEVAL_CHECKS",
    # utilities
    "PiiMatch",
    "scan_pii",
    "mask",
    "approx_tokens",
    "detect_language",
    "dominant_script",
    "find_mojibake",
    "MinHasher",
    "near_duplicate_pairs",
    "simhash",
    "word_quality",
    "coverage_stats",
    "extract_headings",
]

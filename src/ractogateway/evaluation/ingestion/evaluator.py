"""``IngestionEvaluator`` — run every ingestion check and build an :class:`IngestionReport`."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path
from typing import Any

from ractogateway._steps import Steps, adrive, drive
from ractogateway.evaluation.ingestion import chunking as ck
from ractogateway.evaluation.ingestion import embeddings as em
from ractogateway.evaluation.ingestion import parsing as ps
from ractogateway.evaluation.ingestion import retrievability as rt
from ractogateway.evaluation.ingestion._common import (
    DEFAULT_REQUIRED_METADATA,
    CheckOutcome,
    EvalConfig,
    IssueCollector,
)
from ractogateway.evaluation.ingestion._inputs import (
    ChunkRecord,
    DocRecord,
    coerce_chunks,
    coerce_documents,
    coerce_sources,
)
from ractogateway.evaluation.ingestion._models import (
    CheckResult,
    IngestionIssue,
    IngestionReport,
    IngestionThresholds,
)
from ractogateway.evaluation.ingestion._textlib import (
    LanguageDetector,
    TokenCounter,
    make_token_counter,
)

DOCUMENT_CHECKS: tuple[str, ...] = (
    "empty_content",
    "text_coverage",
    "encoding",
    "layout_artifacts",
    "boilerplate",
    "table_structure",
    "heading_structure",
    "text_quality",
    "language_consistency",
    "document_duplicates",
    "pii",
)
CHUNK_CHECKS: tuple[str, ...] = (
    "chunk_size",
    "chunk_boundaries",
    "chunk_overlap",
    "chunk_offsets",
    "chunk_coverage",
    "chunk_duplicates",
    "chunk_orphans",
    "chunk_metadata",
    "chunk_index_consistency",
    "boilerplate_leakage",
    "chunk_language",
    "evidence_alignment",
    "pii",
)
EMBEDDING_CHECKS: tuple[str, ...] = (
    "embedding_validity",
    "embedding_norms",
    "embedding_duplicates",
    "embedding_isotropy",
    "embedding_consistency",
)
RETRIEVAL_CHECKS: tuple[str, ...] = ("self_retrieval",)
ALL_CHECKS: tuple[str, ...] = tuple(
    dict.fromkeys(DOCUMENT_CHECKS + CHUNK_CHECKS + EMBEDDING_CHECKS + RETRIEVAL_CHECKS)
)


class IngestionEvaluator:
    """Evaluate the ingestion layer: parsing, chunking, embeddings and retrievability.

    Every check returns a score in ``[0, 1]`` (``None`` when it could not run)
    and concrete :class:`IngestionIssue` items with locations and fixes.

    Parameters
    ----------
    thresholds:
        :class:`IngestionThresholds` (defaults from the research spec).
    checks / skip_checks:
        Run only these checks / never these checks (names in ``ALL_CHECKS``).
    required_metadata:
        Chunk metadata keys that must be present (``page`` is added automatically
        for chunks of paginated documents).
    tokenizer:
        ``"auto"`` (tiktoken when usable, else ``len // 4``), ``"approx"``,
        ``"tiktoken"`` or a callable ``str -> int``.
    expected_overlap:
        Configured chunk overlap in characters (compared with the actual overlap).
    language_detector:
        ``"auto"`` / ``"builtin"`` / ``"langdetect"`` / ``"fasttext"`` or a callable.
    near_duplicate_method:
        ``"minhash"`` (LSH + exact Jaccard) or ``"simhash"``.
    pii_policy:
        ``"flag"`` (warnings; credentials are always errors), ``"redact"`` (any PII
        is an error) or ``"allow"`` (info only).
    embedder / llm / retriever:
        Optional: re-embedding consistency, LLM-written retrieval questions, and
        the retriever to test (default: an in-memory ``ractosearch.SearchIndex``).
    raise_exceptions:
        Re-raise a failing check instead of recording a ``check_failed`` issue.
    """

    def __init__(
        self,
        *,
        thresholds: IngestionThresholds | None = None,
        checks: Collection[str] | None = None,
        skip_checks: Collection[str] = (),
        required_metadata: Sequence[str] = DEFAULT_REQUIRED_METADATA,
        tokenizer: str | TokenCounter = "auto",
        expected_overlap: int | None = None,
        language_detector: str | LanguageDetector = "auto",
        fasttext_model: Any = None,
        near_duplicate_method: str = "minhash",
        pii_policy: str = "flag",
        pii_kinds: Collection[str] | None = None,
        vocabulary: Iterable[str] | None = None,
        embedder: Any = None,
        llm: Any = None,
        retriever: Any = None,
        k: int = 5,
        sample_size: int = 50,
        questions_per_chunk: int = 1,
        expected_dim: int | None = None,
        max_issues_per_code: int = 200,
        seed: int = 0,
        name: str = "ingestion",
        raise_exceptions: bool = False,
    ) -> None:
        unknown = (set(checks or ()) | set(skip_checks)) - set(ALL_CHECKS)
        if unknown:
            raise ValueError(f"unknown check(s) {sorted(unknown)}; valid: {list(ALL_CHECKS)}")
        if pii_policy not in ("flag", "redact", "allow"):
            raise ValueError("pii_policy must be 'flag', 'redact' or 'allow'")
        if near_duplicate_method not in ("minhash", "simhash"):
            raise ValueError("near_duplicate_method must be 'minhash' or 'simhash'")
        self.thresholds = thresholds or IngestionThresholds()
        self.enabled = set(checks) if checks is not None else set(ALL_CHECKS)
        self.enabled -= set(skip_checks)
        self.config = EvalConfig(
            thresholds=self.thresholds,
            token_counter=make_token_counter(tokenizer),
            required_metadata=tuple(required_metadata),
            expected_overlap=expected_overlap,
            language_backend=language_detector,
            fasttext_model=fasttext_model,
            near_duplicate_method=near_duplicate_method,
            pii_policy=pii_policy,
            pii_kinds=frozenset(pii_kinds) if pii_kinds is not None else None,
            vocabulary=frozenset(w.lower() for w in vocabulary) if vocabulary else None,
            max_issues_per_code=max_issues_per_code,
            seed=seed,
        )
        self.embedder = embedder
        self.llm = llm
        self.retriever = retriever
        self.k = k
        self.sample_size = sample_size
        self.questions_per_chunk = questions_per_chunk
        self.expected_dim = expected_dim
        self.name = name
        self.raise_exceptions = raise_exceptions

    # ── plumbing ─────────────────────────────────────────────────────────
    def _guard_steps(self, name: str, call: Callable[[], Any]) -> Steps[CheckOutcome]:
        try:
            outcome: CheckOutcome = yield call()
            return outcome
        except Exception as exc:  # check isolation: reported as an issue, or re-raised on request
            if self.raise_exceptions:
                raise
            return self._failed(name, exc)

    def _guard(self, name: str, fn: Callable[[], CheckOutcome]) -> CheckOutcome:
        return drive(self._guard_steps(name, fn))

    async def _aguard(self, name: str, coro: Any) -> CheckOutcome:
        return await adrive(self._guard_steps(name, lambda: coro))

    def _failed(self, name: str, exc: Exception) -> CheckOutcome:
        col = IssueCollector(name, self.config.max_issues_per_code)
        col.add(
            "check_failed",
            "error",
            f"check raised {type(exc).__name__}: {exc}",
            suggestion="Pass raise_exceptions=True to see the traceback.",
        )
        return col.finish(None, skipped=True, reason=f"{type(exc).__name__}: {exc}")

    def _report(self, outcomes: Sequence[CheckOutcome], stats: dict[str, Any]) -> IngestionReport:
        checks: dict[str, CheckResult] = {}
        issues: list[IngestionIssue] = []
        for result, found in outcomes:
            checks[result.name] = result
            issues.extend(found)
        return IngestionReport(
            name=self.name, checks=checks, issues=issues, thresholds=self.thresholds, stats=stats
        )

    def _on(self, name: str) -> bool:
        return name in self.enabled

    # ── documents ────────────────────────────────────────────────────────
    def _document_outcomes(
        self, docs: list[DocRecord], refs: dict[str, str], *, scan_pii: bool
    ) -> list[CheckOutcome]:
        cfg = self.config
        plan: list[tuple[str, Callable[[], CheckOutcome]]] = [
            ("empty_content", lambda: ps.check_empty_content(docs, cfg)),
            ("text_coverage", lambda: ps.check_text_coverage(docs, refs, cfg)),
            ("encoding", lambda: ps.check_encoding(docs, cfg)),
            ("layout_artifacts", lambda: ps.check_layout(docs, refs, cfg)),
            ("boilerplate", lambda: ps.check_boilerplate(docs, cfg)),
            ("table_structure", lambda: ps.check_tables(docs, refs, cfg)),
            ("heading_structure", lambda: ps.check_headings(docs, refs, cfg)),
            ("text_quality", lambda: ps.check_text_quality(docs, cfg)),
            ("language_consistency", lambda: ps.check_language(docs, cfg)),
            ("document_duplicates", lambda: ps.check_document_duplicates(docs, cfg)),
        ]
        if scan_pii:
            items = [(d.doc_id, None, d.text) for d in docs]
            plan.append(("pii", lambda: ck.check_pii(items, cfg)))
        return [self._guard(n, fn) for n, fn in plan if self._on(n)]

    def evaluate_documents(
        self, documents: Iterable[Any], *, sources: Any = None, scan_pii: bool = True
    ) -> IngestionReport:
        """Parsing / extraction quality of *documents* (optionally vs *sources*).

        *sources*: reference texts as ``{doc_id or source path: text | Path}`` or a
        list aligned with *documents*; ``metadata["reference_text"]`` also works.
        """
        docs = coerce_documents(documents)
        refs = coerce_sources(sources, docs)
        outcomes = self._document_outcomes(docs, refs, scan_pii=scan_pii)
        return self._report(outcomes, {"documents": len(docs), "sources": len(refs)})

    # ── chunks ───────────────────────────────────────────────────────────
    def _chunk_outcomes(
        self,
        chunks: list[ChunkRecord],
        docs: list[DocRecord],
        gold_spans: Sequence[Any] | None,
        boilerplate: Sequence[str] | None,
    ) -> tuple[list[CheckOutcome], ck.ChunkContext]:
        cfg = self.config
        ctx = ck.build_context(chunks, docs)
        if boilerplate is None and docs and self._on("boilerplate_leakage"):
            bp_result, _ = self._guard("boilerplate", lambda: ps.check_boilerplate(docs, cfg))
            boilerplate = bp_result.details.get("boilerplate_lines", [])
        lines = list(boilerplate or [])
        items = [(c.doc_id, c.chunk_id, c.text) for c in chunks]
        plan: list[tuple[str, Callable[[], CheckOutcome]]] = [
            ("chunk_size", lambda: ck.check_chunk_size(ctx, cfg)),
            ("chunk_boundaries", lambda: ck.check_boundaries(ctx, cfg)),
            ("chunk_overlap", lambda: ck.check_overlap(ctx, cfg)),
            ("chunk_offsets", lambda: ck.check_offsets(ctx, cfg)),
            ("chunk_coverage", lambda: ck.check_coverage(ctx, cfg)),
            ("chunk_duplicates", lambda: ck.check_duplicates(ctx, cfg)),
            ("chunk_orphans", lambda: ck.check_orphans(ctx, cfg)),
            ("chunk_metadata", lambda: ck.check_metadata(ctx, cfg)),
            ("chunk_index_consistency", lambda: ck.check_index_consistency(ctx, cfg)),
            ("boilerplate_leakage", lambda: ck.check_boilerplate_leakage(ctx, lines, cfg)),
            ("chunk_language", lambda: ck.check_chunk_language(ctx, cfg)),
            (
                "evidence_alignment",
                lambda: ck.check_evidence_alignment(ctx, gold_spans or [], cfg),
            ),
            ("pii", lambda: ck.check_pii(items, cfg)),
        ]
        return [self._guard(n, fn) for n, fn in plan if self._on(n)], ctx

    def evaluate_chunks(
        self,
        chunks: Iterable[Any],
        *,
        documents: Iterable[Any] | None = None,
        gold_spans: Sequence[Any] | None = None,
        boilerplate_lines: Sequence[str] | None = None,
    ) -> IngestionReport:
        """Chunking quality.  *documents* enable offsets, coverage, orphan and
        mid-word checks; *gold_spans* (texts, ``{doc_id, start, end}`` or
        ``(doc_id, start, end)``) enable evidence alignment (token IoU / P / R)."""
        docs = coerce_documents(documents)
        recs = coerce_chunks(chunks)
        outcomes, _ = self._chunk_outcomes(recs, docs, gold_spans, boilerplate_lines)
        return self._report(outcomes, {"chunks": len(recs), "documents": len(docs)})

    # ── embeddings ───────────────────────────────────────────────────────
    def _embedding_outcomes(
        self, es: em.EmbeddingSet, *, consistency: bool
    ) -> tuple[list[CheckOutcome], int | None]:
        cfg = self.config
        expected = self.expected_dim
        if expected is None and self.embedder is not None:
            dim = getattr(self.embedder, "dimension", None)
            expected = dim if isinstance(dim, int) and dim > 0 else None
        validity = self._guard("embedding_validity", lambda: em.check_validity(es, cfg, expected))
        dim = validity[0].details.get("dimension")
        plan: list[tuple[str, Callable[[], CheckOutcome]]] = [
            ("embedding_norms", lambda: em.check_norms(es, cfg, dim)),
            ("embedding_duplicates", lambda: em.check_vector_duplicates(es, cfg, dim)),
            ("embedding_isotropy", lambda: em.check_isotropy(es, cfg, dim)),
        ]
        if consistency:
            plan.append(
                (
                    "embedding_consistency",
                    lambda: em.check_consistency(es, self.embedder, cfg),
                )
            )
        out = [validity] if self._on("embedding_validity") else []
        out += [self._guard(n, fn) for n, fn in plan if self._on(n)]
        return out, dim

    def _embedding_set(
        self, embeddings: Any, chunks: Any, texts: Any, ids: Any, embedder: Any
    ) -> em.EmbeddingSet:
        if embedder is not None:
            self.embedder = embedder
        recs = coerce_chunks(chunks)
        return em.coerce_embeddings(embeddings, chunks=recs, texts=texts, ids=ids)

    def evaluate_embeddings(
        self,
        embeddings: Any = None,
        *,
        chunks: Iterable[Any] | None = None,
        texts: Sequence[str] | None = None,
        ids: Sequence[str] | None = None,
        embedder: Any = None,
    ) -> IngestionReport:
        """Embedding sanity.  *embeddings*: list of vectors, 2-D array or ``{id: vector}``;
        omitted = the chunks' own ``embedding`` fields."""
        es = self._embedding_set(embeddings, chunks, texts, ids, embedder)
        outcomes, _ = self._embedding_outcomes(es, consistency=True)
        return self._report(outcomes, {"embeddings": len(es.vectors)})

    async def aevaluate_embeddings(
        self,
        embeddings: Any = None,
        *,
        chunks: Iterable[Any] | None = None,
        texts: Sequence[str] | None = None,
        ids: Sequence[str] | None = None,
        embedder: Any = None,
    ) -> IngestionReport:
        es = self._embedding_set(embeddings, chunks, texts, ids, embedder)
        outcomes, _ = await asyncio.to_thread(self._embedding_outcomes, es, consistency=False)
        if self._on("embedding_consistency"):
            outcomes.append(
                await self._aguard(
                    "embedding_consistency",
                    em.acheck_consistency(es, self.embedder, self.config),
                )
            )
        return self._report(outcomes, {"embeddings": len(es.vectors)})

    # ── retrievability ───────────────────────────────────────────────────
    def _dup_groups(self, recs: list[ChunkRecord]) -> list[list[str]]:
        try:
            return ck.find_duplicate_groups(recs, self.config)[1]
        except (ImportError, ValueError):  # optional near-dup backend missing / no shingles
            return []

    def _retrieval_options(
        self,
        recs: list[ChunkRecord],
        retriever: Any,
        llm: Any,
        k: int | None,
        sample_size: int | None,
    ) -> dict[str, Any]:
        return {
            "retriever": retriever if retriever is not None else self.retriever,
            "llm": llm if llm is not None else self.llm,
            "k": k or self.k,
            "sample_size": sample_size or self.sample_size,
            "questions_per_chunk": self.questions_per_chunk,
            "dup_groups": self._dup_groups(recs),
        }

    def evaluate_retrievability(
        self,
        chunks: Iterable[Any],
        *,
        retriever: Any = None,
        llm: Any = None,
        k: int | None = None,
        sample_size: int | None = None,
    ) -> IngestionReport:
        """Round-trip test: query each sampled chunk and check it comes back in top-k."""
        recs = coerce_chunks(chunks)
        outcome = self._guard(
            "self_retrieval",
            lambda: rt.check_self_retrieval(
                recs, self.config, **self._retrieval_options(recs, retriever, llm, k, sample_size)
            ),
        )
        return self._report([outcome], {"chunks": len(recs)})

    async def aevaluate_retrievability(
        self,
        chunks: Iterable[Any],
        *,
        retriever: Any = None,
        llm: Any = None,
        k: int | None = None,
        sample_size: int | None = None,
    ) -> IngestionReport:
        recs = coerce_chunks(chunks)
        outcome = await self._aguard(
            "self_retrieval",
            rt.acheck_self_retrieval(
                recs, self.config, **self._retrieval_options(recs, retriever, llm, k, sample_size)
            ),
        )
        return self._report([outcome], {"chunks": len(recs)})

    # ── everything ───────────────────────────────────────────────────────
    def _prepare(
        self, documents: Any, chunks: Any, embeddings: Any, sources: Any
    ) -> tuple[list[DocRecord], list[ChunkRecord], dict[str, str], em.EmbeddingSet | None]:
        docs = coerce_documents(documents)
        recs = coerce_chunks(chunks)
        refs = coerce_sources(sources, docs)
        has_vectors = embeddings is not None or any(c.embedding is not None for c in recs)
        es = em.coerce_embeddings(embeddings, chunks=recs) if has_vectors else None
        return docs, recs, refs, es

    def _sync_part(
        self,
        docs: list[DocRecord],
        recs: list[ChunkRecord],
        refs: dict[str, str],
        es: em.EmbeddingSet | None,
        gold_spans: Sequence[Any] | None,
        *,
        consistency: bool,
    ) -> tuple[list[CheckOutcome], dict[str, Any]]:
        outcomes: list[CheckOutcome] = []
        stats: dict[str, Any] = {"documents": len(docs), "chunks": len(recs)}
        boiler: list[str] | None = None
        if docs:
            outcomes += self._document_outcomes(docs, refs, scan_pii=not recs)
            stats["sources"] = len(refs)
            bp = next((r for r, _ in outcomes if r.name == "boilerplate"), None)
            boiler = list(bp.details.get("boilerplate_lines", [])) if bp else None
        if recs:
            chunk_out, _ = self._chunk_outcomes(recs, docs, gold_spans, boiler)
            outcomes += chunk_out
        if es is not None:
            emb_out, _ = self._embedding_outcomes(es, consistency=consistency)
            outcomes += emb_out
            stats["embeddings"] = len(es.vectors)
        return outcomes, stats

    def run(
        self,
        documents: Iterable[Any] | None = None,
        chunks: Iterable[Any] | None = None,
        embeddings: Any = None,
        sources: Any = None,
        *,
        gold_spans: Sequence[Any] | None = None,
        retriever: Any = None,
        embedder: Any = None,
        llm: Any = None,
        retrievability: bool = True,
    ) -> IngestionReport:
        """Run every applicable check on whatever inputs are given."""
        if embedder is not None:
            self.embedder = embedder
        docs, recs, refs, es = self._prepare(documents, chunks, embeddings, sources)
        outcomes, stats = self._sync_part(docs, recs, refs, es, gold_spans, consistency=True)
        if recs and retrievability and self._on("self_retrieval"):
            rep = self.evaluate_retrievability(recs, retriever=retriever, llm=llm)
            outcomes += [
                (c, [i for i in rep.issues if i.check == c.name]) for c in rep.checks.values()
            ]
        return self._report(outcomes, stats)

    async def arun(
        self,
        documents: Iterable[Any] | None = None,
        chunks: Iterable[Any] | None = None,
        embeddings: Any = None,
        sources: Any = None,
        *,
        gold_spans: Sequence[Any] | None = None,
        retriever: Any = None,
        embedder: Any = None,
        llm: Any = None,
        retrievability: bool = True,
    ) -> IngestionReport:
        """Async :meth:`run`: CPU checks in a worker thread, LLM / retriever / embedder
        calls concurrently."""
        if embedder is not None:
            self.embedder = embedder
        docs, recs, refs, es = self._prepare(documents, chunks, embeddings, sources)
        outcomes, stats = await asyncio.to_thread(
            self._sync_part, docs, recs, refs, es, gold_spans, consistency=False
        )
        if es is not None and self._on("embedding_consistency"):
            outcomes.append(
                await self._aguard(
                    "embedding_consistency",
                    em.acheck_consistency(es, self.embedder, self.config),
                )
            )
        if recs and retrievability and self._on("self_retrieval"):
            rep = await self.aevaluate_retrievability(recs, retriever=retriever, llm=llm)
            outcomes += [(c, list(rep.issues)) for c in rep.checks.values()]
        return self._report(outcomes, stats)


def _expand_files(files: Any, supported: Collection[str]) -> list[Path]:
    items = [files] if isinstance(files, (str, Path)) else list(files)
    out: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in supported)
        else:
            out.append(p)
    return out


def evaluate_rag_ingestion(
    rag: Any,
    files: Any,
    *,
    sources: Any = None,
    evaluator: IngestionEvaluator | None = None,
    embed: bool = False,
    retriever: Any = None,
    gold_spans: Sequence[Any] | None = None,
    retrievability: bool = True,
    **evaluator_kwargs: Any,
) -> IngestionReport:
    """Run a :class:`~ractogateway.rag.RactoRAG`'s *own* reader, chunker and
    processors on *files* (paths or directories) and evaluate the result.

    Nothing is written to the vector store and no network call is made unless
    ``embed=True`` (then the RAG's embedder embeds the chunks and the embedding
    checks run, including a re-embedding consistency spot check).
    Unreadable files become ``read_failed`` error issues.
    """
    registry = rag._reader_registry
    chunker = rag._chunker
    if evaluator is None:
        overlap = getattr(chunker, "overlap", None)
        evaluator_kwargs.setdefault(
            "expected_overlap", overlap if isinstance(overlap, int) else None
        )
        if embed:
            evaluator_kwargs.setdefault("embedder", rag._embedder)
        evaluator = IngestionEvaluator(**evaluator_kwargs)
    documents: list[Any] = []
    chunks: list[Any] = []
    failures = IssueCollector("reader", evaluator.config.max_issues_per_code)
    paths = _expand_files(files, registry.supported_extensions)
    for path in paths:
        try:
            doc = registry.read(path)
        except Exception as exc:  # noqa: BLE001 - per-file isolation: any reader failure is reported as read_failed
            failures.add(
                "read_failed",
                "error",
                f"{type(exc).__name__}: {exc}",
                source=str(path),
                suggestion="Install the reader extra for this file type or fix the file.",
            )
            continue
        documents.append(doc)
        chunks += rag._apply_processors(chunker.chunk(doc))
    if embed and chunks:
        chunks = rag._embed_chunks(chunks)
    report = evaluator.run(
        documents=documents,
        chunks=chunks,
        sources=sources,
        gold_spans=gold_spans,
        retriever=retriever,
        retrievability=retrievability,
    )
    reader_result, reader_issues = failures.finish(
        (len(paths) - failures.counts["error"]) / len(paths) if paths else None,
        threshold=1.0,
        files=len(paths),
    )
    report.checks = {"reader": reader_result, **report.checks}
    report.issues = [*reader_issues, *report.issues]
    report.stats["files"] = len(paths)
    return report

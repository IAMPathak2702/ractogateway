"""Chunk self-retrievability (round-trip test): ask a question that a chunk answers,
retrieve, and check that the chunk (or one of its near-duplicates) comes back."""

from __future__ import annotations

import asyncio
import inspect
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation._stats import mean
from ractogateway.evaluation.ingestion._common import (
    CheckOutcome,
    EvalConfig,
    IssueCollector,
    skipped,
)
from ractogateway.evaluation.ingestion._inputs import ChunkRecord
from ractogateway.evaluation.ingestion._textlib import (
    content_hash,
    keyphrases,
    preview,
    tokens,
)

_QUESTION_INSTRUCTIONS = """\
You write evaluation questions for a retrieval system.
Read the passage and write {n} question(s) that this passage ALONE fully answers.
Rules:
- A user who has not seen the passage must be able to ask it (no "according to the text",
  "in this passage", "the author").
- Do not copy long phrases verbatim; paraphrase, but keep the key names and terms.
- Each question must be answerable from the passage without outside knowledge.
- Write the questions in the language of the passage.
First explain briefly in "reason" which facts you used, then give the questions."""

_QUESTION_SPEC = '{"reason": "<short>", "questions": ["<question>", ...]}'


def _validate_questions(data: Any) -> list[str]:
    qs = data.get("questions") if isinstance(data, Mapping) else data
    if not isinstance(qs, list):
        raise ValueError("questions must be a list")
    out = [str(q).strip() for q in qs if str(q).strip()]
    if not out:
        raise ValueError("no questions")
    return out


class Retriever:
    """Adapts any retriever to ``search(query, k) -> list[chunk_id]``.

    Accepted: a callable ``fn(query[, k])`` (sync or async) returning ids, texts,
    dicts or result objects; a :class:`~ractogateway.ractosearch.SearchIndex`;
    a :class:`~ractogateway.rag.RactoRAG` (``retrieve``); LangChain retrievers
    (``invoke``); LlamaIndex retrievers (``retrieve``); anything with ``search``.
    Results are mapped back to chunk ids by id, then by exact text.
    """

    def __init__(
        self, target: Any, chunks: Sequence[ChunkRecord], id_map: Mapping[str, str] | None = None
    ) -> None:
        self.target = target
        self.ids = {c.chunk_id for c in chunks}
        self.id_map = dict(id_map or {})
        self.by_text: dict[str, str] = {}
        for c in chunks:
            self.by_text.setdefault(content_hash(c.text), c.chunk_id)

    # ── id resolution ────────────────────────────────────────────────────
    def _id_of(self, item: Any) -> str | None:
        if isinstance(item, str):
            if item in self.id_map:
                return self.id_map[item]
            if item in self.ids:
                return item
            return self.by_text.get(content_hash(item))
        if isinstance(item, (int,)) and not isinstance(item, bool):
            return self._id_of(str(item))
        for attr in ("chunk", "node"):
            inner = getattr(item, attr, None)
            if inner is not None and not isinstance(item, Mapping):
                return self._id_of(inner)

        def get(key: str) -> Any:
            if isinstance(item, Mapping):
                return item.get(key)
            return getattr(item, key, None)

        for key in ("chunk_id", "id", "node_id", "id_", "entry_id"):
            val = get(key)
            if val is not None:
                found = self._id_of(str(val))
                if found is not None:
                    return found
        doc = get("document")
        if isinstance(doc, Mapping):
            found = self._id_of(doc)
            if found is not None:
                return found
        meta = get("metadata")
        if isinstance(meta, Mapping) and meta.get("chunk_id") is not None:
            return self._id_of(str(meta["chunk_id"]))
        for key in ("content", "text", "page_content"):
            val = get(key)
            if isinstance(val, str):
                return self.by_text.get(content_hash(val))
        return None

    def _ids(self, results: Any) -> list[str]:
        hits = getattr(results, "hits", None)
        items = hits if hits is not None else results
        out: list[str] = []
        for item in items or []:
            cid = self._id_of(item)
            if cid is not None and cid not in out:
                out.append(cid)
        return out

    # ── calls ────────────────────────────────────────────────────────────
    @staticmethod
    def _positional(fn: Callable[..., Any]) -> int:
        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            return 1
        if any(p.kind is p.VAR_POSITIONAL for p in params):
            return 2
        return sum(1 for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))

    def _call(self, query: str, k: int) -> Any:
        t = self.target
        from ractogateway.ractosearch import SearchIndex

        if isinstance(t, SearchIndex):
            return t.search(query, limit=k)
        if hasattr(t, "retrieve"):
            try:
                return t.retrieve(query, top_k=k)
            except TypeError:
                return t.retrieve(query)
        if hasattr(t, "invoke"):
            return t.invoke(query)
        if hasattr(t, "search"):
            try:
                return t.search(query, top_k=k)
            except TypeError:
                return t.search(query, k)
        if callable(t):
            return t(query, k) if self._positional(t) >= 2 else t(query)
        raise TypeError(f"Unsupported retriever {type(t).__name__}")

    def search(self, query: str, k: int) -> list[str]:
        out = self._call(query, k)
        if inspect.isawaitable(out):
            raise TypeError("async retriever used from sync code; use the async API")
        return self._ids(out)[:k]

    async def asearch(self, query: str, k: int) -> list[str]:
        t = self.target
        for name, kwargs in (("aretrieve", {"top_k": k}), ("asearch", {"limit": k})):
            fn = getattr(t, name, None)
            if fn is not None:
                from ractogateway.ractosearch import SearchIndex

                if name == "asearch" and not isinstance(t, SearchIndex):
                    kwargs = {"top_k": k}
                try:
                    return self._ids(await fn(query, **kwargs))[:k]
                except TypeError:
                    return self._ids(await fn(query))[:k]
        if hasattr(t, "ainvoke"):
            return self._ids(await t.ainvoke(query))[:k]
        if callable(t) and inspect.iscoroutinefunction(t):
            out = t(query, k) if self._positional(t) >= 2 else t(query)
            return self._ids(await out)[:k]
        out = await asyncio.to_thread(self._call, query, k)
        if inspect.isawaitable(out):
            out = await out
        return self._ids(out)[:k]


def default_retriever(chunks: Sequence[ChunkRecord]) -> Retriever:
    """An in-memory :class:`~ractogateway.ractosearch.SearchIndex` over the chunks."""
    from ractogateway.ractosearch import IndexSettings, SearchIndex

    index = SearchIndex(
        "ingestion-eval",
        primary_key="id",
        settings=IndexSettings(searchable_attributes=["text"], max_total_hits=1000),
    )
    id_map = {f"c{i}": c.chunk_id for i, c in enumerate(chunks)}
    index.add_documents([{"id": f"c{i}", "text": c.text} for i, c in enumerate(chunks)])
    return Retriever(index, chunks, id_map)


def as_retriever(retriever: Any, chunks: Sequence[ChunkRecord]) -> Retriever:
    if retriever is None:
        return default_retriever(chunks)
    if isinstance(retriever, Retriever):
        return retriever
    return Retriever(retriever, chunks)


def keyphrase_query(chunk: ChunkRecord, doc_freq: Counter[str], n_docs: int, top: int = 6) -> str:
    """Deterministic offline query: the chunk's most distinctive tokens."""
    return " ".join(keyphrases(chunk.text, doc_freq, n_docs, top=top))


def _sample(chunks: Sequence[ChunkRecord], n: int, seed: int) -> list[ChunkRecord]:
    live = [c for c in chunks if len(tokens(c.text)) >= 3]
    if len(live) <= n:
        return live
    return random.Random(seed).sample(live, n)


def _doc_freq(chunks: Sequence[ChunkRecord]) -> Counter[str]:
    df: Counter[str] = Counter()
    for c in chunks:
        df.update(set(tokens(c.text)))
    return df


def _score(
    plans: Sequence[tuple[ChunkRecord, str, set[str]]],
    retrieved: Sequence[list[str]],
    k: int,
    cfg: EvalConfig,
    *,
    mode: str,
) -> CheckOutcome:
    col = IssueCollector("self_retrieval", cfg.max_issues_per_code)
    th = cfg.thresholds
    hits: list[float] = []
    rr: list[float] = []
    ndcg: list[float] = []
    for (ch, query, relevant), ids in zip(plans, retrieved, strict=True):
        rank = next((r for r, cid in enumerate(ids[:k], 1) if cid in relevant), None)
        hits.append(1.0 if rank else 0.0)
        rr.append(1.0 / rank if rank else 0.0)
        ndcg.append(1.0 / math.log2(rank + 1) if rank else 0.0)
        if rank is None:
            col.add(
                "not_self_retrievable",
                "warning",
                f"query {preview(query, 60)!r} did not return this chunk in the top {k} "
                f"(got {ids[:3]})",
                doc_id=ch.doc_id,
                chunk_id=ch.chunk_id,
                suggestion="Chunk may be too generic, mostly boilerplate, truncated, or "
                "badly embedded; inspect it and its neighbours.",
                query=query,
            )
        elif rank > 1:
            col.add(
                "low_rank",
                "info",
                f"retrieved at rank {rank} for {preview(query, 60)!r}",
                doc_id=ch.doc_id,
                chunk_id=ch.chunk_id,
                rank=rank,
            )
    if not plans:
        return skipped("self_retrieval", "no chunk with enough text to query")
    hit_rate = mean(hits) or 0.0
    mrr = mean(rr) or 0.0
    return col.finish(
        hit_rate,
        threshold=th.min_hit_rate,
        passed=hit_rate >= th.min_hit_rate and mrr >= th.min_mrr,
        hit_rate=hit_rate,
        mrr=mrr,
        ndcg=mean(ndcg),
        k=k,
        sampled=len(plans),
        query_mode=mode,
    )


def _relevant(ch: ChunkRecord, dup_groups: Sequence[Sequence[str]]) -> set[str]:
    rel = {ch.chunk_id}
    for g in dup_groups:
        if ch.chunk_id in g:
            rel.update(g)
    return rel


def plan_queries(
    chunks: Sequence[ChunkRecord],
    sample: Sequence[ChunkRecord],
    judge: LLMJudge | None,
    dup_groups: Sequence[Sequence[str]],
    questions_per_chunk: int,
) -> list[tuple[ChunkRecord, str, set[str]]]:
    df, n = _doc_freq(chunks), len(chunks)
    plans: list[tuple[ChunkRecord, str, set[str]]] = []
    for ch in sample:
        rel = _relevant(ch, dup_groups)
        if judge is None:
            plans.append((ch, keyphrase_query(ch, df, n), rel))
            continue
        prompt = LLMJudge.build_prompt(
            _QUESTION_INSTRUCTIONS.format(n=questions_per_chunk),
            {"Passage": ch.text},
            _QUESTION_SPEC,
        )
        qs = judge.ask_json(prompt, _validate_questions)
        plans.extend((ch, q, rel) for q in qs[:questions_per_chunk])
    return plans


async def aplan_queries(
    chunks: Sequence[ChunkRecord],
    sample: Sequence[ChunkRecord],
    judge: LLMJudge | None,
    dup_groups: Sequence[Sequence[str]],
    questions_per_chunk: int,
    max_concurrency: int = 8,
) -> list[tuple[ChunkRecord, str, set[str]]]:
    if judge is None:
        return plan_queries(chunks, sample, None, dup_groups, questions_per_chunk)
    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def one(ch: ChunkRecord) -> list[tuple[ChunkRecord, str, set[str]]]:
        prompt = LLMJudge.build_prompt(
            _QUESTION_INSTRUCTIONS.format(n=questions_per_chunk),
            {"Passage": ch.text},
            _QUESTION_SPEC,
        )
        async with sem:
            qs = await judge.aask_json(prompt, _validate_questions)
        rel = _relevant(ch, dup_groups)
        return [(ch, q, rel) for q in qs[:questions_per_chunk]]

    nested = await asyncio.gather(*(one(c) for c in sample))
    return [p for group in nested for p in group]


def check_self_retrieval(
    chunks: Sequence[ChunkRecord],
    cfg: EvalConfig,
    *,
    retriever: Any = None,
    llm: Any = None,
    k: int = 5,
    sample_size: int = 50,
    questions_per_chunk: int = 1,
    dup_groups: Sequence[Sequence[str]] = (),
) -> CheckOutcome:
    if not chunks:
        return skipped("self_retrieval", "no chunks")
    judge = LLMJudge(llm) if llm is not None and not isinstance(llm, LLMJudge) else llm
    sample = _sample(chunks, sample_size, cfg.seed)
    plans = plan_queries(chunks, sample, judge, dup_groups, questions_per_chunk)
    r = as_retriever(retriever, chunks)
    retrieved = [r.search(q, k) for _, q, _ in plans]
    return _score(plans, retrieved, k, cfg, mode="llm" if judge else "keyphrase")


async def acheck_self_retrieval(
    chunks: Sequence[ChunkRecord],
    cfg: EvalConfig,
    *,
    retriever: Any = None,
    llm: Any = None,
    k: int = 5,
    sample_size: int = 50,
    questions_per_chunk: int = 1,
    dup_groups: Sequence[Sequence[str]] = (),
    max_concurrency: int = 8,
) -> CheckOutcome:
    if not chunks:
        return skipped("self_retrieval", "no chunks")
    judge = LLMJudge(llm) if llm is not None and not isinstance(llm, LLMJudge) else llm
    sample = _sample(chunks, sample_size, cfg.seed)
    plans = await aplan_queries(
        chunks, sample, judge, dup_groups, questions_per_chunk, max_concurrency
    )
    r = as_retriever(retriever, chunks)
    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def one(q: str) -> list[str]:
        async with sem:
            return await r.asearch(q, k)

    retrieved = await asyncio.gather(*(one(q) for _, q, _ in plans))
    return _score(plans, list(retrieved), k, cfg, mode="llm" if judge else "keyphrase")

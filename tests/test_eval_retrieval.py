"""Offline tests for ractogateway.evaluation.retrieval."""

from __future__ import annotations

import asyncio
import json
import math
import re

import pytest

from ractogateway.evaluation import GoldenDataset, GoldenSample, evaluate
from ractogateway.evaluation.retrieval import (
    MAP,
    MRR,
    NDCG,
    F1AtK,
    HitRate,
    LLMContextRelevance,
    PrecisionAtK,
    RecallAtK,
    RetrieverEvaluator,
    RPrecision,
    acompare_retrievers,
    average_precision_at_k,
    build_ranking,
    compare_retrievers,
    ndcg_at_k,
    normalise_hit,
    percentile,
    reciprocal_rank,
)


def ids_sample(
    retrieved: list[str], relevant: list[str] | None = None, **kw: object
) -> GoldenSample:
    return GoldenSample(
        id=str(kw.pop("id", "q")),
        user_input="q",
        retrieved_context_ids=retrieved,
        reference_context_ids=relevant,
        **kw,  # type: ignore[arg-type]
    )


S = ids_sample(["d1", "d2", "d3", "d4", "d5"], ["d1", "d3"])


# ── formulas ──────────────────────────────────────────────────────────────
def test_hit_recall_precision_at_k() -> None:
    assert HitRate(1).score(S).score == 1.0
    assert RecallAtK(1).score(S).score == 0.5
    assert RecallAtK(3).score(S).score == 1.0
    assert PrecisionAtK(3).score(S).score == pytest.approx(2 / 3)
    assert PrecisionAtK(1).score(S).score == 1.0
    assert F1AtK(3).score(S).score == pytest.approx(2 * (2 / 3) * 1 / (2 / 3 + 1))
    miss = ids_sample(["x", "y"], ["d1"])
    assert HitRate(2).score(miss).score == 0.0
    assert HitRate(1).name == "hit_rate@1"


def test_mrr_and_map_hand_computed() -> None:
    assert MRR(5).score(S).score == 1.0
    late = ids_sample(["a", "b", "d3"], ["d3"])
    assert MRR(5).score(late).score == pytest.approx(1 / 3)
    assert MRR(2).score(late).score == 0.0  # first relevant beyond k
    assert reciprocal_rank([False, True]) == 0.5
    # relevant at ranks 1 and 3, |Rel| = 2: (1/1 + 2/3) / 2
    assert MAP(5).score(S).score == pytest.approx((1 + 2 / 3) / 2)
    three = ids_sample(["d1", "x", "d3"], ["d1", "d3", "d9"])
    rel = [True, False, True]
    assert average_precision_at_k(rel, 3, 3) == pytest.approx((1 + 2 / 3) / 3)
    assert average_precision_at_k(rel, 3, 2, denominator="min") == pytest.approx(1 / 2)
    assert average_precision_at_k(rel, 3, 3, denominator="retrieved") == pytest.approx(
        (1 + 2 / 3) / 2
    )
    assert MAP(3, denominator="relevant").score(three).score == pytest.approx((1 + 2 / 3) / 3)


def test_ndcg_graded_linear_and_exponential() -> None:
    s = GoldenSample(
        user_input="q",
        retrieved_context_ids=["d3", "x", "d1", "d2"],
        relevance={"d1": 3, "d2": 2, "d3": 1},
    )
    dcg = 1 / math.log2(2) + 3 / math.log2(4) + 2 / math.log2(5)
    idcg = 3 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    assert NDCG(4).score(s).score == pytest.approx(dcg / idcg)
    dcg_e = 1 / 1 + 7 / math.log2(4) + 3 / math.log2(5)
    idcg_e = 7 / 1 + 3 / math.log2(3) + 1 / math.log2(4)
    assert NDCG(4, gain="exponential").score(s).score == pytest.approx(dcg_e / idcg_e)
    perfect = s.model_copy(update={"retrieved_context_ids": ["d1", "d2", "d3"]})
    assert NDCG(10).score(perfect).score == pytest.approx(1.0)
    # IDCG uses the full judged set: missing d2/d3 does not hurt @1 but does @2
    only_top = s.model_copy(update={"retrieved_context_ids": ["d1"]})
    assert NDCG(1).score(only_top).score == pytest.approx(1.0)
    assert NDCG(2).score(only_top).score == pytest.approx(3 / (3 + 2 / math.log2(3)))
    assert ndcg_at_k([0, 0], [1], 2) == 0.0


def test_binary_relevance_same_gain() -> None:
    lin = NDCG(5).score(S).score
    exp = NDCG(5, gain="exp").score(S).score
    assert lin == pytest.approx(exp)


def test_r_precision() -> None:
    assert RPrecision().score(S).score == pytest.approx(0.5)  # top-2 = d1, d2
    assert RPrecision().name == "r_precision"


# ── edge cases ────────────────────────────────────────────────────────────
def test_k_larger_than_list() -> None:
    s = ids_sample(["d1", "x"], ["d1"])
    assert PrecisionAtK(10).score(s).score == pytest.approx(0.1)
    assert PrecisionAtK(10, denominator="retrieved").score(s).score == pytest.approx(0.5)
    assert RecallAtK(10).score(s).score == 1.0
    assert NDCG(10).score(s).score == 1.0


def test_duplicates_are_removed() -> None:
    s = ids_sample(["d1", "d1", "d2"], ["d1", "d2"])
    res = PrecisionAtK(2).score(s)
    assert res.score == 1.0
    assert res.details["duplicates_removed"] == 1
    assert NDCG(3).score(s).score == pytest.approx(1.0)


def test_no_relevant_docs_is_none_not_zero() -> None:
    s = ids_sample(["d1", "d2"], [])
    for m in (HitRate(3), RecallAtK(3), PrecisionAtK(3), MRR(3), MAP(3), NDCG(3), RPrecision()):
        res = m.score(s)
        assert res.score is None, m.name
        assert res.details["skipped"] is True
    zero_grade = GoldenSample(user_input="q", retrieved_context_ids=["a"], relevance={"a": 0})
    assert NDCG(3).score(zero_grade).score is None


def test_empty_retrieved_list() -> None:
    s = ids_sample([], ["d1"])
    assert HitRate(3).score(s).score == 0.0
    assert PrecisionAtK(3).score(s).score == 0.0
    assert MRR(3).score(s).score == 0.0


def test_missing_gold_is_error_via_runner() -> None:
    report = evaluate([{"question": "q", "retrieved_ids": ["a"]}], [HitRate(1)])
    assert "DatasetError" in (report.samples[0].results["hit_rate@1"].error or "")
    with pytest.raises(ValueError):
        HitRate(0)


def test_text_fallback_matching_counts_gold_once() -> None:
    s = GoldenSample(
        user_input="q",
        retrieved_contexts=[
            "Paris is the capital of France and a big city.",
            "As noted, Paris is the capital of France.",
            "Unrelated chunk about bikes.",
            "Berlin hosts the Bundestag building.",
        ],
        reference_contexts=["Paris is the capital of France", "Berlin hosts the Bundestag"],
    )
    r = build_ranking(s)
    assert r.source == "text"
    assert r.gains == [1.0, 0.0, 0.0, 1.0]
    assert r.matched == [True, True, False, True]
    assert r.redundant == 1
    assert RecallAtK(2).score(s).score == 0.5
    assert RecallAtK(4).score(s).score == 1.0
    assert PrecisionAtK(2).score(s).score == 1.0  # redundant chunk credited (spec)
    assert PrecisionAtK(2, credit_redundant=False).score(s).score == 0.5
    assert NDCG(4).score(s).score <= 1.0
    dup = s.model_copy(update={"retrieved_contexts": ["Paris is the capital of France!"] * 3})
    assert build_ranking(dup).duplicates_removed == 2
    strict = PrecisionAtK(1, match_mode="exact").score(s)
    assert strict.score == 0.0


def test_text_fallback_unicode() -> None:
    s = GoldenSample(
        user_input="首都",
        retrieved_contexts=["日本の首都は東京です。", "大阪はたこ焼きで有名です。"],
        reference_contexts=["日本の首都は東京です"],
    )
    assert MRR(2).score(s).score == 1.0
    assert HitRate(1).score(s).score == 1.0


def test_ids_preferred_over_text() -> None:
    s = GoldenSample(
        user_input="q",
        retrieved_context_ids=["x"],
        reference_context_ids=["d1"],
        retrieved_contexts=["same"],
        reference_contexts=["same"],
    )
    assert HitRate(1).score(s).score == 0.0
    assert HitRate(1, prefer="text").score(s).score == 1.0


async def test_async_parity() -> None:
    for m in (HitRate(3), MAP(5), NDCG(5), RPrecision()):
        assert (await m.ascore(S)).score == m.score(S).score


# ── LLM context relevance ─────────────────────────────────────────────────
def _section(prompt: str, name: str) -> str:
    m = re.search(rf"### {re.escape(name)}\n(.*?)\n(?=### )", prompt, re.S)
    return m.group(1) if m else ""


def judge(prompt: str) -> str:
    rel = "paris" in _section(prompt, "Passage").lower()
    if "0-3" in prompt:
        return json.dumps({"reason": "r", "score": 3 if rel else 1})
    return json.dumps({"reason": "r", "verdict": int(rel)})


LS = GoldenSample(
    user_input="Tell me about Paris",
    retrieved_contexts=["Bikes are fun.", "Paris is lovely.", "Paris is lovely.", "Rome."],
)


def test_llm_context_relevance_binary_and_graded() -> None:
    res = LLMContextRelevance(judge, k=3).score(LS)
    assert res.name == "llm_context_relevance@3"
    assert res.details["grades"] == [0.0, 1.0, 0.0]  # duplicate judged once
    assert res.score == pytest.approx(1 / 3)
    assert res.details["judged_mrr"] == 0.5
    graded = LLMContextRelevance(judge, graded=True).score(LS)
    assert graded.details["grades"] == [1.0, 3.0, 1.0]
    assert graded.score == pytest.approx((1 + 3 + 1) / 9)
    assert (
        LLMContextRelevance(judge).score(LS.model_copy(update={"retrieved_contexts": []})).score
        == 0.0
    )


def test_llm_context_relevance_clamps_out_of_range() -> None:
    res = LLMContextRelevance(lambda p: '{"reason": "r", "score": 9}', graded=True).score(LS)
    assert res.score == 1.0


async def test_llm_context_relevance_async() -> None:
    res = await LLMContextRelevance(judge, k=3).ascore(LS)
    assert res.score == pytest.approx(1 / 3)


# ── RetrieverEvaluator ────────────────────────────────────────────────────
CORPUS = {
    "d1": "Paris is the capital of France.",
    "d2": "Berlin is the capital of Germany.",
    "d3": "Madrid is the capital of Spain.",
    "d4": "Bananas are yellow fruit.",
}
GOLDEN = [
    {"id": "q1", "question": "capital of France", "relevant_ids": ["d1"]},
    {"id": "q2", "question": "capital of Germany", "relevant_ids": ["d2"]},
    {"id": "q3", "question": "capital of Spain", "relevant_ids": ["d3"]},
]


def keyword_retriever(query: str, k: int) -> list[dict[str, str]]:
    q = set(query.lower().split())
    ranked = sorted(
        CORPUS, key=lambda d: (-len(q & set(CORPUS[d].lower().rstrip(".").split())), d)
    )
    return [{"id": d, "text": CORPUS[d]} for d in ranked[:k]]


def bad_retriever(query: str, k: int) -> list[dict[str, str]]:
    return [{"id": d, "text": CORPUS[d]} for d in ("d4", "d1")][:k]


def text_only_retriever(query: str, k: int) -> list[str]:
    return [CORPUS["d4"], CORPUS["d1"]][:k]


def test_retriever_evaluator_callable() -> None:
    ev = RetrieverEvaluator(keyword_retriever, ks=[1, 3])
    report = ev.run(GOLDEN, keep_retrieved=True)
    summary = report.summary()
    assert summary["hit_rate@1"].mean == 1.0
    assert summary["ndcg@3"].mean == 1.0
    assert "r_precision" in summary
    names = report.metric_names()
    assert {"recall@1", "precision@3", "mrr@3", "map@1"} <= set(names)
    lat = report.metadata["latency_ms"]
    assert lat["p50"] is not None and lat["p95"] >= lat["p50"]
    assert report.metadata["ks"] == [1, 3]
    assert report.metadata["retrieved"]["q1"]["ids"][0] == "d1"
    assert all(s.latency_ms is not None for s in report.samples)


def test_retriever_text_only_hits_fall_back_to_text() -> None:
    golden = [
        {"question": "capital of France", "reference_contexts": ["Paris is the capital of France"]}
    ]
    report = RetrieverEvaluator(text_only_retriever, ks=[1, 2]).run(golden)
    s = report.summary()
    assert s["hit_rate@1"].mean == 0.0
    assert s["mrr@2"].mean == 0.5
    assert report.samples[0].results["mrr@2"].details["source"] == "text"


def test_retriever_evaluator_with_searchindex() -> None:
    from ractogateway.ractosearch import SearchIndex

    idx = SearchIndex("evaltest", primary_key="id")
    idx.add_documents([{"id": k, "text": v} for k, v in CORPUS.items()])
    report = RetrieverEvaluator(idx, ks=[1, 2]).run(GOLDEN)
    assert report.summary()["hit_rate@2"].mean == 1.0
    assert report.metadata["retrieval_errors"] == 0


async def test_retriever_evaluator_searchindex_async() -> None:
    from ractogateway.ractosearch import SearchIndex

    idx = SearchIndex("evaltest2", primary_key="id")
    idx.add_documents([{"id": k, "text": v} for k, v in CORPUS.items()])
    report = await RetrieverEvaluator(idx, ks=[2]).arun(GOLDEN)
    assert report.summary()["recall@2"].mean == 1.0


async def test_retriever_evaluator_async_callable() -> None:
    async def aretr(query: str, k: int) -> list[dict[str, str]]:
        await asyncio.sleep(0)
        return keyword_retriever(query, k)

    report = await RetrieverEvaluator(aretr, ks=[1, 3], max_concurrency=2).arun(GOLDEN)
    assert report.summary()["hit_rate@1"].mean == 1.0
    assert report.metadata["latency_ms"]["n"] == 3.0
    with pytest.raises(TypeError):
        RetrieverEvaluator(aretr, ks=[1]).adapter.call("q", 1)


def test_retriever_evaluator_ractorag_like_object() -> None:
    from ractogateway.rag._models.document import Chunk, ChunkMetadata
    from ractogateway.rag._models.retrieval import RetrievalResult

    class FakeRAG:
        def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
            out = []
            for rank, item in enumerate(keyword_retriever(query, top_k), start=1):
                meta = ChunkMetadata(
                    source=f"{item['id']}.txt", chunk_index=0, total_chunks=1,
                    start_char=0, end_char=10, doc_id=item["id"],
                )  # fmt: skip
                chunk = Chunk(chunk_id=f"c-{item['id']}", doc_id=item["id"],
                              content=item["text"], metadata=meta)  # fmt: skip
                out.append(RetrievalResult(chunk=chunk, score=1.0 / rank, rank=rank))
            return out

    by_doc = RetrieverEvaluator(FakeRAG(), ks=[1], id_field="doc_id").run(GOLDEN)
    assert by_doc.summary()["hit_rate@1"].mean == 1.0
    by_chunk = RetrieverEvaluator(FakeRAG(), ks=[1]).run(GOLDEN)  # chunk ids != gold ids
    assert by_chunk.summary()["hit_rate@1"].mean == 0.0
    custom = RetrieverEvaluator(
        FakeRAG(), ks=[1], id_field=lambda r: r.chunk.chunk_id.removeprefix("c-")
    ).run(GOLDEN)
    assert custom.summary()["hit_rate@1"].mean == 1.0


def test_retriever_errors_are_recorded() -> None:
    def boom(query: str, k: int) -> list[str]:
        raise RuntimeError("index offline")

    report = RetrieverEvaluator(boom, ks=[1]).run(GOLDEN)
    res = report.samples[0].results["hit_rate@1"]
    assert res.score is None and "index offline" in (res.error or "")
    assert report.metadata["retrieval_errors"] == 3


def test_extra_llm_metric_in_evaluator() -> None:
    def j(prompt: str) -> str:
        return json.dumps({"reason": "r", "verdict": int("Paris" in _section(prompt, "Passage"))})

    ev = RetrieverEvaluator(keyword_retriever, ks=[2], extra_metrics=[LLMContextRelevance(j, k=2)])
    report = ev.run(GoldenDataset.load(GOLDEN))
    assert report.samples[0].results["llm_context_relevance@2"].score == 0.5


def test_compare_retrievers() -> None:
    cmp = compare_retrievers({"keyword": keyword_retriever, "bad": bad_retriever}, GOLDEN, ks=[1])
    assert cmp.baseline == "keyword"
    delta = cmp.comparisons["bad"]["hit_rate@1"]
    assert delta["delta"] == pytest.approx(-1.0)
    assert delta["n"] == 3.0
    assert cmp.best("hit_rate@1") == "keyword"
    assert "| hit_rate@1 |" in cmp.to_markdown()
    with pytest.raises(ValueError):
        compare_retrievers({"a": keyword_retriever}, GOLDEN, baseline="zzz")


async def test_acompare_retrievers() -> None:
    cmp = await acompare_retrievers(
        {"bad": bad_retriever, "keyword": keyword_retriever}, GOLDEN, ks=[1], baseline="bad"
    )
    assert cmp.comparisons["keyword"]["hit_rate@1"]["delta"] == pytest.approx(1.0)


def test_helpers() -> None:
    assert percentile([], 50) is None
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([10.0], 95) == 10.0
    assert normalise_hit("abc") == ("abc", None)
    assert normalise_hit({"doc_id": "7", "content": "x"}) == ("x", "7")
    with pytest.raises(ValueError):
        RetrieverEvaluator(keyword_retriever, ks=[])
    with pytest.raises(ValueError):
        RetrieverEvaluator(keyword_retriever, metrics=["nope"])

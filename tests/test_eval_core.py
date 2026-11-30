"""Tests for the shared evaluation core: golden datasets, runner, report, stats, judge."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import ClassVar

import pytest

from ractogateway.evaluation import (
    BaseMetric,
    DatasetError,
    GoldenDataset,
    GoldenSample,
    JudgeError,
    LLMJudge,
    MetricResult,
    aevaluate,
    evaluate,
    extract_json,
    stats,
)
from ractogateway.evaluation._text import exact_match, text_matches, token_f1

# ── dataset loading ─────────────────────────────────────────────────────────


def test_load_json_string_with_aliases_and_context_dicts() -> None:
    ds = GoldenDataset.load(
        json.dumps(
            {
                "data": [
                    {
                        "question": "Capital of France?",
                        "answer": "Paris",
                        "ground_truth": "Paris",
                        "contexts": [{"id": "d1", "text": "Paris is the capital."}],
                    }
                ]
            }
        )
    )
    s = ds[0]
    assert (s.user_input, s.response, s.reference) == ("Capital of France?", "Paris", "Paris")
    assert s.retrieved_contexts == ["Paris is the capital."]
    assert s.retrieved_context_ids == ["d1"]


def test_load_ragas_v1_and_v2_names_and_relevance_default() -> None:
    ds = GoldenDataset.load(
        [
            {"user_input": "q", "response": "r", "reference": "g", "relevant_doc_ids": ["a", "b"]},
            {"input": "q2", "actual_output": "r2", "expected_output": "g2"},
        ]
    )
    assert ds[0].relevance == {"a": 1.0, "b": 1.0}
    assert ds[1].response == "r2" and ds[1].reference == "g2"


def test_load_jsonl_csv_tsv_text_markdown(tmp_path: Path) -> None:
    jsonl = tmp_path / "g.jsonl"
    jsonl.write_text('{"query": "a"}\n\n{"query": "b"}\n', encoding="utf-8")
    assert [s.user_input for s in GoldenDataset.load(jsonl)] == ["a", "b"]
    assert GoldenDataset.load(jsonl).name == "g"

    csv_text = 'question,answer,contexts\n"Who?",Ann,"[""c1"", ""c2""]"\n'
    s = GoldenDataset.load(csv_text)[0]
    assert s.retrieved_contexts == ["c1", "c2"]

    tsv = tmp_path / "g.tsv"
    tsv.write_text("query\treference\nx\ty\n", encoding="utf-8")
    assert GoldenDataset.load(tsv)[0].reference == "y"

    qa = GoldenDataset.load("Q: 2+2?\nA: 4\n\nQuestion: Sky?\nAnswer: Blue\nmultiline")
    assert [(s.user_input, s.reference) for s in qa] == [
        ("2+2?", "4"),
        ("Sky?", "Blue\nmultiline"),
    ]

    md = "| question | answer |\n|---|---|\n| hi | there |\n"
    assert GoldenDataset.load(md)[0].response == "there"

    lines = GoldenDataset.load("what is rag?\n# comment\nwhat is bm25?")
    assert [s.user_input for s in lines] == ["what is rag?", "what is bm25?"]


def test_load_column_oriented_and_field_map_and_extras() -> None:
    ds = GoldenDataset.load(
        {"prompt": ["a", "b"], "gold": ["1", "2"]}, field_map={"gold": "reference"}
    )
    assert [s.reference for s in ds] == ["1", "2"]
    extra = GoldenDataset.load([{"query": "q", "difficulty": "hard"}])[0]
    assert extra.model_extra == {"difficulty": "hard"}


def test_load_beir_directory(tmp_path: Path) -> None:
    (tmp_path / "qrels").mkdir()
    (tmp_path / "queries.jsonl").write_text('{"_id": "q1", "text": "what?"}\n', encoding="utf-8")
    (tmp_path / "corpus.jsonl").write_text(
        '{"_id": "d1", "title": "T", "text": "body"}\n', encoding="utf-8"
    )
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t2\nq1\td2\t0\n", encoding="utf-8"
    )
    s = GoldenDataset.load(tmp_path)[0]
    assert s.user_input == "what?" and s.relevance == {"d1": 2.0}
    assert s.reference_contexts == ["T\nbody"]


def test_duplicate_ids_are_disambiguated_and_errors() -> None:
    ds = GoldenDataset.load([{"id": 1, "query": "a"}, {"id": 1, "query": "b"}])
    assert len({s.id for s in ds}) == 2
    with pytest.raises(DatasetError):
        GoldenDataset.load("[]")
    with pytest.raises(DatasetError):
        GoldenDataset.load('{"a": 1}\n{bad json')
    with pytest.raises(DatasetError):
        GoldenSample(id="x").require("response")


def test_pandas_dataframe_and_nan() -> None:
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"question": ["a", "b"], "answer": ["x", float("nan")]})
    ds = GoldenDataset.load(df)
    assert ds[1].response is None


def test_to_jsonl_roundtrip(tmp_path: Path) -> None:
    ds = GoldenDataset.load([{"query": "a", "contexts": ["c"]}])
    again = GoldenDataset.load(ds.to_jsonl(tmp_path / "out.jsonl"))
    assert again[0].retrieved_contexts == ["c"]


# ── metrics, runner, report ─────────────────────────────────────────────────


class F1(BaseMetric):
    name = "f1"
    required_fields = ("response", "reference")

    def _score(self, sample: GoldenSample) -> MetricResult:
        return self.result(token_f1(sample.response or "", sample.reference or ""))


class Undefined(BaseMetric):
    name = "undefined"

    def _score(self, sample: GoldenSample) -> MetricResult:
        return self.result(math.nan)


class Boom(BaseMetric):
    name = "boom"

    def _score(self, sample: GoldenSample) -> MetricResult:
        raise RuntimeError("judge down")


DATA = [
    {"id": "a", "query": "q", "answer": "Paris France", "reference": "Paris"},
    {"id": "b", "query": "q", "answer": "London", "reference": "Paris"},
    {"id": "c", "query": "q", "reference": "Paris"},
]


def test_evaluate_report_summary_and_errors() -> None:
    progress: list[int] = []
    rep = evaluate(
        DATA, [F1(threshold=0.5), Undefined(), Boom()], on_progress=lambda d, t: progress.append(d)
    )
    assert sorted(progress) == [1, 2, 3]
    summ = rep.summary()
    assert summ["f1"].count == 3 and summ["f1"].errors == 1  # sample c has no response
    assert summ["f1"].mean == pytest.approx((2 / 3 + 0) / 2)
    assert summ["undefined"].undefined == 3 and summ["undefined"].mean is None
    assert summ["boom"].errors == 3
    assert "judge down" in (rep.samples[0].results["boom"].error or "")
    assert len(rep.failures("f1")) == 2
    md = rep.to_markdown()
    assert "| f1 |" in md
    assert json.loads(rep.to_json())["summary"]["f1"]["count"] == 3
    assert rep.to_csv().splitlines()[0].startswith("sample_id,f1")
    assert "<table" in rep.to_html()


def test_raise_exceptions_and_async_parity() -> None:
    with pytest.raises(RuntimeError):
        evaluate(DATA, [Boom()], raise_exceptions=True)
    rep = asyncio.run(aevaluate(DATA, [F1()], max_concurrency=2))
    assert [s.sample_id for s in rep.samples] == ["a", "b", "c"]


def test_compare_reports() -> None:
    a = evaluate(DATA[:2], [F1()])
    better = [dict(d, answer="Paris") for d in DATA[:2]]
    b = evaluate(better, [F1()])
    cmp = a.compare(b)["f1"]
    assert cmp["delta"] > 0 and cmp["n"] == 2


# ── stats ───────────────────────────────────────────────────────────────────


def test_stats_helpers() -> None:
    assert stats.mean([1, 2, 3]) == 2 and stats.median([3, 1, 2, 4]) == 2.5
    lo, hi = stats.bootstrap_ci([0.0, 1.0] * 50)  # type: ignore[misc]
    assert lo < 0.5 < hi
    wl, wh = stats.wilson_interval(0, 10)  # type: ignore[misc]
    assert wl == 0 and 0 < wh < 0.4
    assert stats.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert stats.cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == pytest.approx(-1.0)
    assert stats.pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert stats.pass_hat_k(10, 10, 5) == 1.0 and stats.pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)
    assert stats.mcnemar([True] * 5, [True] * 5)["p_value"] == 1.0
    res = stats.paired_bootstrap([0.1] * 20, [0.9] * 20)
    assert res["delta"] == pytest.approx(0.8) and res["p_value"] < 0.05


def test_text_helpers() -> None:
    assert exact_match("The Paris!", "paris") == 1.0
    assert token_f1("", "") == 1.0 and token_f1("x", "") == 0.0
    assert text_matches("Paris is the capital of France.", "capital of France")
    assert not text_matches("", "x")


# ── judge ───────────────────────────────────────────────────────────────────


def test_extract_json_variants() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": [1, 2]} hope it helps') == {"a": [1, 2]}
    assert extract_json("[1, 2]") == [1, 2]
    with pytest.raises(JudgeError):
        extract_json("no json here")


def test_judge_retries_and_async_callable() -> None:
    replies = iter(["garbage", '{"verdict": 1}'])
    judge = LLMJudge(lambda prompt: next(replies), max_retries=1)
    assert judge.ask_json("p") == {"verdict": 1} and judge.calls == 2

    async def afake(prompt: str) -> str:
        return '{"ok": true}'

    assert asyncio.run(LLMJudge(afake).aask_json("p")) == {"ok": True}
    with pytest.raises(JudgeError):
        LLMJudge(lambda p: "nope", max_retries=0).ask_json("p")
    with pytest.raises(JudgeError):
        LLMJudge(None)


def test_judge_with_kit_like_object() -> None:
    class Resp:
        content = '{"score": 3}'
        usage: ClassVar[dict[str, int]] = {"input_tokens": 10, "output_tokens": 5}

    class Kit:
        def chat(self, config: object) -> Resp:
            assert getattr(config, "temperature", None) == 0.0
            return Resp()

    judge = LLMJudge(Kit())
    assert judge.ask_json(
        LLMJudge.build_prompt("Rate it.", {"answer": "x"}, '{"score": int}')
    ) == {"score": 3}
    assert judge.tokens == 15


def test_lazy_family_aliases() -> None:
    import ractogateway.evaluation as ev

    assert "rag_evaluation" in dir(ev)
    with pytest.raises(AttributeError):
        _ = ev.not_a_family  # type: ignore[attr-defined]

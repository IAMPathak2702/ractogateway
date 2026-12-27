"""The pipelines behave the same through ``run`` and ``arun``."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest

from ractogateway.adapters.base import LLMResponse
from ractogateway.pipelines.list_classifier import ListClassifierPipeline
from ractogateway.pipelines.sql_analyst import SQLAnalystPipeline
from ractogateway.pipelines.video_processor import VideoProcessorPipeline

BOTH = pytest.mark.parametrize("mode", ["run", "arun"])


def _go(pipeline: Any, mode: str, *args: Any, **kwargs: Any) -> Any:
    result = getattr(pipeline, mode)(*args, **kwargs)
    return asyncio.run(result) if mode == "arun" else result


class FakeKit:
    """Answers with the queued replies and records the prompts it was given."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.messages: list[str] = []

    def chat(self, config: Any) -> LLMResponse:
        self.messages.append(config.user_message)
        return LLMResponse(
            content=self.replies.pop(0), usage={"prompt_tokens": 10, "completion_tokens": 5}
        )

    async def achat(self, config: Any) -> LLMResponse:
        return self.chat(config)


class Broken:
    """Every method of this collaborator fails."""

    def __getattr__(self, name: str) -> Callable[..., Any]:
        def fail(*_a: Any, **_k: Any) -> Any:
            raise ConnectionError("store is down")

        return fail


class Memory:
    def __init__(self) -> None:
        self.turns = [{"role": "user", "content": "x" * 2000}]

    def get_history(self, _session: str) -> list[dict[str, str]]:
        return self.turns

    def append(self, _session: str, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})


class Limiter:
    def check_and_consume(self, _user: str, _tokens: int) -> bool:
        return False

    def get_remaining(self, _user: str) -> int:
        raise ConnectionError("store is down")


# -- SQL analyst ------------------------------------------------------------

SQL = "```sql\nSELECT name, amount FROM sales\n```"
CODE = "```python\nresult = df[df['amount'] > 1]\n```"


@pytest.fixture
def engine() -> Any:
    sa = pytest.importorskip("sqlalchemy")
    pytest.importorskip("pandas")
    pool = pytest.importorskip("sqlalchemy.pool")
    eng = sa.create_engine(
        "sqlite://", poolclass=pool.StaticPool, connect_args={"check_same_thread": False}
    )
    with eng.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE region (id INTEGER PRIMARY KEY)")
        conn.exec_driver_sql(
            "CREATE TABLE sales (id INTEGER PRIMARY KEY, name VARCHAR(20) NOT NULL,"
            " amount INTEGER, region_id INTEGER REFERENCES region (id))"
        )
        conn.exec_driver_sql("CREATE UNIQUE INDEX by_name ON sales (name)")
        conn.exec_driver_sql("INSERT INTO sales VALUES (1, 'ada', 1, NULL), (2, 'bob', 2, NULL)")
    yield eng
    eng.dispose()


@BOTH
def test_sql_full_run(engine: Any, mode: str) -> None:
    memory = Memory()
    kit = FakeKit(SQL, CODE, "Bob sold most.")
    pipeline = SQLAnalystPipeline(kit=kit, engine=engine, memory=memory)
    result = _go(pipeline, mode, "Who sold more than 1?", session_id="s")

    assert result.columns == ["name", "amount"]
    assert result.row_count == 2
    assert result.pandas_result.to_dict("records") == [{"name": "bob", "amount": 2}]
    assert result.answer == "Bob sold most."
    assert (result.usage.total_input_tokens, result.usage.total_output_tokens) == (30, 15)
    assert "USER: " + "x" * 500 + "\n" in kit.messages[0]
    assert [t["role"] for t in memory.turns] == ["user", "user", "assistant"]


@BOTH
def test_sql_error_is_sent_back_to_the_model(engine: Any, mode: str) -> None:
    kit = FakeKit("SELECT nope FROM sales", SQL)
    pipeline = SQLAnalystPipeline(
        kit=kit, engine=engine, run_pandas=False, run_answer=False, max_sql_retries=1
    )
    assert _go(pipeline, mode, "q").row_count == 2
    assert "no such column: nope" in kit.messages[1]
    assert "SELECT nope FROM sales" in kit.messages[1]


@BOTH
def test_sql_retries_are_bounded(engine: Any, mode: str) -> None:
    def make(safe_mode: bool) -> SQLAnalystPipeline:
        kit = FakeKit("SELECT nope FROM sales", "SELECT nope FROM sales")
        return SQLAnalystPipeline(kit=kit, engine=engine, max_sql_retries=1, safe_mode=safe_mode)

    with pytest.raises(Exception, match="no such column"):
        _go(make(False), mode, "q")
    assert "no such column" in _go(make(True), mode, "q").error


@BOTH
def test_sql_polars_engine(engine: Any, mode: str) -> None:
    pytest.importorskip("polars")
    kit = FakeKit(SQL, "```python\nresult = df.filter(pl.col('amount') > 1)\n```", "ok")
    pipeline = SQLAnalystPipeline(kit=kit, engine=engine, analysis_engine="polars")
    result = _go(pipeline, mode, "q")
    assert result.pandas_result.to_dicts() == [{"name": "bob", "amount": 2}]
    assert "polars (`pl`)" in kit.messages[1]


def test_sql_schema_hints(engine: Any) -> None:
    from ractogateway.pipelines.sql_analyst._schema import SchemaFetcher

    schema = SchemaFetcher.fetch(
        engine, include_indexes=True, include_row_counts=True, include_sample_values=True
    )
    assert "Table: sales  (~2 rows)" in schema
    assert "  name VARCHAR(20) NOT NULL  -- e.g. 'ada', 'bob'" in schema
    assert "  FOREIGN KEY (region_id) REFERENCES region(id)" in schema
    assert "  INDEX UNIQUE (name)" in schema


@BOTH
def test_sql_allowed_tables_work_with_row_counts(engine: Any, mode: str) -> None:
    kit = FakeKit(SQL)
    pipeline = SQLAnalystPipeline(
        kit=kit,
        engine=engine,
        run_pandas=False,
        run_answer=False,
        allowed_tables=["sales"],
        table_docs={"sales": "One row per sale"},
        schema_include_row_counts=True,
    )
    _go(pipeline, mode, "q")
    assert "Table: sales  (~2 rows)  -- One row per sale" in kit.messages[0]
    assert "Table: region" not in kit.messages[0]


# -- Shared: rate limit and optional stores ---------------------------------


@BOTH
@pytest.mark.parametrize("limiter", [Limiter(), Broken()])
def test_rate_limit_denies(engine: Any, mode: str, limiter: Any) -> None:
    kit = FakeKit()
    for pipeline in (
        SQLAnalystPipeline(kit=kit, engine=engine, rate_limiter=limiter, user_id="u"),
        ListClassifierPipeline(kit, options=["A", "B"], rate_limiter=limiter, user_id="u"),
    ):
        with pytest.raises(Exception, match="Rate limit"):
            _go(pipeline, mode, "q")
    assert kit.messages == []


@BOTH
def test_classifier_survives_broken_stores(mode: str, caplog: Any) -> None:
    broken = Broken()
    pipeline = ListClassifierPipeline(
        FakeKit('{"selected": "C"}', '{"selected": "A", "confidence": 0.9}'),
        options=["A", "B"],
        exact_cache=broken,
        semantic_cache=broken,
        audit_logger=broken,
        memory=broken,
        fuzzy_fallback=False,
    )
    result = _go(pipeline, mode, "q", session_id="s")
    assert result.selected == ["A"]
    assert result.usage.retry_count == 1
    for step in ("exact-cache read", "semantic-cache write", "audit log write", "memory write"):
        assert step in caplog.text


# -- Video ------------------------------------------------------------------

VIDEO = "ractogateway.pipelines.video_processor"


@BOTH
def test_video_stops_at_the_first_failed_stage(mode: str) -> None:
    def make(safe_mode: bool) -> VideoProcessorPipeline:
        return VideoProcessorPipeline(kit=FakeKit(), safe_mode=safe_mode)

    with patch(f"{VIDEO}._loader.resolve_video_source", side_effect=OSError("gone")):
        with pytest.raises(OSError, match="gone"):
            _go(make(False), mode, "v.mp4")
        result = _go(make(True), mode, "v.mp4")
    assert result.failed_stage == "load"
    assert result.stage_errors[0].error_type == "OSError"

    with (
        patch(f"{VIDEO}._loader.resolve_video_source", return_value=("v.mp4", None)),
        patch(f"{VIDEO}._extractor.extract_frames", side_effect=OSError("codec")),
        pytest.raises(RuntimeError, match=r"\[Stage: extract\] OSError: codec"),
    ):
        _go(make(False), mode, "v.mp4")


@BOTH
def test_video_rejects_a_frame_list_in_passive_mode(mode: str) -> None:
    pipeline = VideoProcessorPipeline(kit=FakeKit())
    with (
        patch(f"{VIDEO}._loader.resolve_video_source", return_value=(None, ["a.jpg"])),
        pytest.raises(ValueError, match="does not support pre-extracted"),
    ):
        _go(pipeline, mode, ["a.jpg"], processing_mode="passive", focus_time_seconds=1)


def _with_frames(**patches: Any) -> Any:
    from contextlib import ExitStack

    stack = ExitStack()
    base = {
        "_loader.resolve_video_source": lambda _s: ("v.mp4", None),
        "_extractor.extract_frames": lambda *_a, **_k: [],
        "_extractor.deduplicate_frames": lambda frames, **_k: frames,
        "_extractor.deduplicate_frames_fast": lambda frames, **_k: frames,
    }
    for name, value in {**base, **patches}.items():
        stack.enter_context(patch(f"{VIDEO}.{name}", value))
    return stack


@BOTH
def test_video_keeps_going_after_a_non_fatal_failure(mode: str) -> None:
    pipeline = VideoProcessorPipeline(kit=FakeKit(), safe_mode=True, generate_summary=False)
    with (
        _with_frames(),
        patch.object(pipeline, "_run_transcription", side_effect=OSError("no audio")),
    ):
        result = _go(pipeline, mode, "v.mp4", analyze_frames=False)
    assert result.failed_stage is None
    assert [e.stage for e in result.stage_errors] == ["transcribe"]
    assert result.error == str(result.stage_errors[0])


def test_async_video_overlaps_transcription_and_analysis() -> None:
    analysing = threading.Event()

    async def analyze(frames: Any, *_a: Any, **_k: Any) -> Any:
        analysing.set()
        return frames

    def transcribe(*_a: Any) -> list[Any]:
        assert analysing.wait(5), "analysis did not start while audio was transcribed"
        return []

    pipeline = VideoProcessorPipeline(kit=FakeKit(), generate_summary=False)
    with (
        _with_frames(**{"_analyzer.analyze_frames_async": analyze}),
        patch.object(pipeline, "_run_transcription", side_effect=transcribe),
    ):
        assert asyncio.run(pipeline.arun("v.mp4")).stage_errors == []


def test_async_video_cancels_analysis_when_transcription_fails() -> None:
    cancelled = threading.Event()

    async def analyze(*_a: Any, **_k: Any) -> Any:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    pipeline = VideoProcessorPipeline(kit=FakeKit())
    with (
        _with_frames(**{"_analyzer.analyze_frames_async": analyze}),
        patch.object(pipeline, "_run_transcription", side_effect=OSError("no audio")),
        pytest.raises(RuntimeError, match=r"\[Stage: transcribe\]"),
    ):
        asyncio.run(pipeline.arun("v.mp4"))
    assert cancelled.is_set()


@BOTH
def test_video_question_is_answered(mode: str) -> None:
    from ractogateway.pipelines.video_processor._models import TranscriptSegment

    segments = [TranscriptSegment(start=0, end=2, text="The answer is 42.")]
    ask = "answer_question" if mode == "run" else "aanswer_question"

    def answer(kit: Any, **kwargs: Any) -> Any:
        pipeline = VideoProcessorPipeline(kit=kit, safe_mode=True)
        with _with_frames(), patch.object(pipeline, "_run_transcription", return_value=segments):
            result = getattr(pipeline, ask)("v.mp4", question="What is it?", **kwargs)
            return asyncio.run(result) if mode == "arun" else result

    result = answer(FakeKit("42 [0.0s]"))
    assert result.answer == "42 [0.0s]"
    assert result.usage.summary_input_tokens == 10
    failed = answer(FakeKit())  # the model call raises
    assert [e.stage for e in failed.stage_errors] == ["answer"]
    assert failed.question == "What is it?"
    assert failed.failed_stage is None
    nothing = answer(FakeKit(), transcribe_audio=False)
    assert "No analyzable context" in nothing.answer
    with pytest.raises(ValueError, match="cannot be empty"):
        pipeline = VideoProcessorPipeline(kit=FakeKit())
        outcome = getattr(pipeline, ask)("v.mp4", question=" ")
        if mode == "arun":
            asyncio.run(outcome)


# -- Agent ------------------------------------------------------------------


@BOTH
def test_agent_extends_its_steps_and_reformats_the_answer(mode: str) -> None:
    from pydantic import BaseModel

    from ractogateway.pipelines.agent import AgentPipeline

    class Total(BaseModel):
        total: int

    kit = FakeKit(
        '{"thought": "more", "tool_name": "request_more_steps", "tool_input": {"additional": 1}}',
        '{"thought": "done", "tool_name": "finish", "tool_input": {"answer": "it is three"}}',
        '{"total": 3}',
    )
    pipeline = AgentPipeline(kit, max_steps=1, max_step_extension=2)
    result = _go(pipeline, mode, "add 1 and 2", response_format=Total)
    assert result.final_answer == "it is three"
    assert result.parsed_output == Total(total=3)
    assert result.steps[0].observation == "Granted 1 extra steps. New cap: 2."


@BOTH
def test_agent_rate_limit(mode: str) -> None:
    from ractogateway.pipelines.agent import AgentPipeline

    with pytest.raises(Exception, match="Rate limit exceeded for user 'default'"):
        _go(AgentPipeline(FakeKit(), rate_limiter=Limiter()), mode, "goal")


@BOTH
def test_sql_auto_chart(engine: Any, mode: str) -> None:
    pytest.importorskip("plotly")
    pipeline = SQLAnalystPipeline(
        kit=FakeKit(SQL), engine=engine, run_pandas=False, run_answer=False, chart="auto"
    )
    result = _go(pipeline, mode, "q")
    assert result.chart_spec["chart_type"] == "pie"
    assert result.plotly_figure is not None


def test_generated_code_rules() -> None:
    from ractogateway.pipelines.sql_analyst._schema import UnsafeCodeError, validate_dataframe_code

    validate_dataframe_code("result = df.groupby('a')['b'].sum() * 2")
    for code, reason in {
        "result = (": "not valid Python",
        "import os": "forbidden construct",
        "result = open('x')": "forbidden name",
        "result = df.to_pickle('x')": "forbidden attribute",
        "result = df.agg('to_pickle')": "forbidden method in a string",
        "result = '__class__'": "dunder string",
        "result = 10 ** 10 ** 9": "oversized|constant",
        "result = 'a' * len(df)": "repeats a sequence",
        "result = df.apply(lambda _x: 1)": "private argument",
        "@df\ndef f(a):\n    return a": "decorators",
        "result = df.head(path=1)": "file argument",
        "result = 99999999999999999999": "constant larger",
    }.items():
        with pytest.raises(UnsafeCodeError, match=reason):
            validate_dataframe_code(code)

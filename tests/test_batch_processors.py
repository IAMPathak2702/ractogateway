"""Batch processors: submit, poll, wait and parse, sync and async."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as Obj
from typing import Any

import pytest

from ractogateway.adapters.base import FinishReason
from ractogateway.batch import (
    AnthropicBatchProcessor,
    BatchItem,
    BatchStatus,
    OpenAIBatchProcessor,
)
from ractogateway.prompts.engine import RactoPrompt

PROMPT = RactoPrompt(role="r", aim="a", constraints=["c"], tone="t", output_format="text")
ITEMS = [BatchItem(custom_id="q1", user_message="one", extra={"seed": 7})]
BOTH = pytest.mark.parametrize("prefix", ["", "a"])


class Api:
    """A provider client: each attribute path answers with the next queued reply."""

    def __init__(self, replies: dict[str, list[Any]], *, async_: bool, path: str = "") -> None:
        self._replies, self._async, self._path = replies, async_, path
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Api:
        child = Api(self._replies, async_=self._async, path=f"{self._path}.{name}".lstrip("."))
        child.calls = self.calls
        return child

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((self._path, args, kwargs))
        queue = self._replies[self._path]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if not self._async:
            return reply

        async def answer() -> Any:
            return reply

        return answer()


def _go(processor: Any, prefix: str, name: str, *args: Any, **kwargs: Any) -> Any:
    result = getattr(processor, prefix + name)(*args, **kwargs)
    return asyncio.run(result) if prefix else result


def _wire(processor: Any, prefix: str, replies: dict[str, list[Any]]) -> Api:
    api = Api(replies, async_=bool(prefix))
    setattr(processor, "_async_client" if prefix else "_sync_client", lambda: api)
    return api


# -- OpenAI -----------------------------------------------------------------


def _openai_batch(status: str) -> Any:
    return Obj(
        id="b1",
        status=status,
        created_at=1,
        request_counts=Obj(total=3),
        output_file_id="out" if status == "completed" else None,
    )


def _line(custom_id: str, **fields: Any) -> str:
    return json.dumps({"custom_id": custom_id, **fields})


def _body(content: str, reason: str) -> dict[str, Any]:
    return {
        "status_code": 200,
        "body": {
            "choices": [{"message": {"content": content}, "finish_reason": reason}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        },
    }


OUTPUT = "\n".join(
    [
        _line("q1", response=_body('```json\n{"a": 1}\n```', "stop")),
        _line("q2", response=_body("no", "content_filter")),
        _line("q3", error={"message": "bad request"}),
        _line("q4", response={"status_code": 500, "body": {"error": "x"}}),
        "",
        "{broken",
    ]
)


@BOTH
def test_openai_submit_and_wait(prefix: str) -> None:
    processor = OpenAIBatchProcessor(default_prompt=PROMPT)
    api = _wire(
        processor,
        prefix,
        {
            "files.create": [Obj(id="f1")],
            "batches.create": [_openai_batch("validating")],
            "batches.retrieve": [_openai_batch("in_progress"), _openai_batch("completed")],
            "files.content": [Obj(text=OUTPUT)],
        },
    )
    results = _go(processor, prefix, "submit_and_wait", ITEMS, poll_interval_s=0)

    upload = next(c for c in api.calls if c[0] == "files.create")[2]["file"][1].getvalue()
    request = json.loads(upload)
    assert request["custom_id"] == "q1"
    assert request["body"]["seed"] == 7
    assert request["body"]["messages"][1] == {"role": "user", "content": "one"}
    created = next(c for c in api.calls if c[0] == "batches.create")[2]
    assert created["input_file_id"] == "f1"
    assert created["completion_window"] == "24h"

    by_id = {r.custom_id: r for r in results}
    assert by_id["q1"].response.parsed == {"a": 1}
    assert by_id["q1"].response.usage["total_tokens"] == 3
    assert by_id["q2"].response.finish_reason is FinishReason.CONTENT_FILTER
    assert by_id["q3"].error == "bad request"
    assert "500" in by_id["q4"].error
    assert "JSON decode error" in by_id["<parse_error>"].error


@BOTH
def test_openai_poll_and_unfinished_results(prefix: str) -> None:
    processor = OpenAIBatchProcessor()
    _wire(processor, prefix, {"batches.retrieve": [_openai_batch("finalizing")]})
    info = _go(processor, prefix, "poll_status", "b1")
    assert (info.status, info.request_count) == (BatchStatus.FINALIZING, 3)
    with pytest.raises(RuntimeError, match="not completed yet"):
        _go(processor, prefix, "get_results", "b1")


@BOTH
@pytest.mark.parametrize(
    ("status", "error", "match"),
    [("failed", RuntimeError, "'failed'"), ("in_progress", TimeoutError, "did not complete")],
)
def test_waiting_ends(prefix: str, status: str, error: type[Exception], match: str) -> None:
    processor = OpenAIBatchProcessor(default_prompt=PROMPT)
    _wire(
        processor,
        prefix,
        {
            "files.create": [Obj(id="f1")],
            "batches.create": [_openai_batch("validating")],
            "batches.retrieve": [_openai_batch(status)],
        },
    )
    with pytest.raises(error, match=match):
        _go(processor, prefix, "submit_and_wait", ITEMS, poll_interval_s=0, max_wait_s=-1)


@BOTH
def test_a_prompt_is_required(prefix: str) -> None:
    with pytest.raises(ValueError, match="No prompt provided"):
        _go(OpenAIBatchProcessor(), prefix, "submit_batch", ITEMS)


# -- Anthropic --------------------------------------------------------------


def _claude_batch(status: str) -> Any:
    counts = Obj(processing=1, succeeded=1, errored=0, canceled=0, expired=0)
    return Obj(id="b1", processing_status=status, created_at=None, request_counts=counts)


def _claude_results() -> list[Any]:
    message = Obj(
        content=[Obj(type="thinking"), Obj(type="text", text="hi")],
        stop_reason="max_tokens",
        usage=Obj(input_tokens=4, output_tokens=2),
    )
    return [
        Obj(custom_id="q1", result=Obj(type="succeeded", message=message)),
        Obj(custom_id="q2", result=Obj(type="errored", error="overloaded")),
        Obj(custom_id="q3", result=Obj(type="expired")),
    ]


@BOTH
def test_anthropic_submit_and_wait(prefix: str) -> None:
    async def stream() -> Any:
        for item in _claude_results():
            yield item

    processor = AnthropicBatchProcessor(default_prompt=PROMPT)
    base = "beta.messages.batches"
    api = _wire(
        processor,
        prefix,
        {
            f"{base}.create": [_claude_batch("in_progress")],
            f"{base}.retrieve": [_claude_batch("in_progress"), _claude_batch("ended")],
            f"{base}.results": [stream() if prefix else _claude_results()],
        },
    )
    first, second, third = _go(processor, prefix, "submit_and_wait", ITEMS, poll_interval_s=0)

    params = api.calls[0][2]["requests"][0]["params"]
    assert params["messages"] == [{"role": "user", "content": "one"}]
    assert params["seed"] == 7
    assert first.response.content == "hi"
    assert first.response.finish_reason is FinishReason.LENGTH
    assert first.response.usage["prompt_tokens"] == 4
    assert second.error == "overloaded"
    assert "expired" in third.error


@BOTH
def test_anthropic_unfinished_results(prefix: str) -> None:
    processor = AnthropicBatchProcessor()
    _wire(processor, prefix, {"beta.messages.batches.retrieve": [_claude_batch("canceling")]})
    info = _go(processor, prefix, "poll_status", "b1")
    assert (info.status, info.request_count) == (BatchStatus.CANCELLING, 2)
    with pytest.raises(RuntimeError, match="not completed yet"):
        _go(processor, prefix, "get_results", "b1")

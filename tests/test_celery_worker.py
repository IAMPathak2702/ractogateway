"""RactoCeleryWorker task bodies with a fake Celery app (celery need not be installed)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from ractogateway._models.chat import ChatConfig
from ractogateway.adapters.base import LLMResponse
from ractogateway.exceptions import RactoGatewayAPIError, RactoGatewayTimeoutError


class Retry(Exception):  # noqa: N818 - mirrors celery.exceptions.Retry
    pass


class FakeApp:
    def __init__(self) -> None:
        self.tasks: dict[str, Any] = {}

    def task(self, **opts: Any) -> Any:
        def deco(fn: Any) -> Any:
            self.tasks[opts["name"]] = fn
            fn.delay = lambda *a, **k: SimpleNamespace(id="t1", args=a, kwargs=k)
            return fn

        return deco


def _task_self(retries: int = 0) -> Any:
    def retry(exc: Exception, countdown: float, max_retries: int) -> Retry:
        return Retry(f"retry in {countdown}s: {exc}")

    return SimpleNamespace(request=SimpleNamespace(retries=retries), retry=retry)


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Any:
    import ractogateway.celery.worker as mod

    monkeypatch.setattr(mod, "_require_celery", lambda: None)
    state: dict[str, Any] = {"exc": None}

    class Kit:
        def chat(self, config: ChatConfig) -> LLMResponse:
            if state["exc"] is not None:
                raise state["exc"]
            return LLMResponse(content=f"echo {config.user_message}", raw=object(), cost_usd=0.1)

    app = FakeApp()
    w = mod.RactoCeleryWorker(app, kit=Kit())
    return app, state, w


def test_generate_result_is_json_serialisable(worker: Any) -> None:
    app, _, _ = worker
    out = app.tasks["ractogateway.generate"](_task_self(), "hi", 0.0, 100, [], {})
    json.dumps(out)  # must not raise: raw SDK object excluded
    assert out["content"] == "echo hi" and "raw" not in out


def test_transient_errors_retry(worker: Any) -> None:
    app, state, _ = worker
    state["exc"] = RactoGatewayTimeoutError("slow")
    with pytest.raises(Retry):
        app.tasks["ractogateway.generate"](_task_self(), "hi", 0.0, 100, [], {})
    state["exc"] = RactoGatewayAPIError("busy", status_code=503)
    with pytest.raises(Retry):
        app.tasks["ractogateway.generate"](_task_self(), "hi", 0.0, 100, [], {})


def test_bad_request_is_not_retried(worker: Any) -> None:
    app, state, _ = worker
    state["exc"] = RactoGatewayAPIError("bad", status_code=400)
    with pytest.raises(RactoGatewayAPIError):
        app.tasks["ractogateway.generate"](_task_self(), "hi", 0.0, 100, [], {})


def test_ingest_requires_rag(worker: Any) -> None:
    app, _, _ = worker
    with pytest.raises(RuntimeError, match="RactoRAG is required"):
        app.tasks["ractogateway.ingest"](_task_self(), "f.txt", {})


def test_backoff_is_capped() -> None:
    from ractogateway.celery._models import RetryConfig
    from ractogateway.celery.worker import _backoff_delay

    cfg = RetryConfig(initial_delay_s=1, backoff_factor=2, max_delay_s=5)
    assert [_backoff_delay(cfg, a) for a in range(5)] == [1, 2, 4, 5, 5]

"""Hard budget limits, estimate correction, abandoned streams and breaker accounting."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from ractogateway._models.chat import ChatConfig
from ractogateway._models.stream import StreamChunk, StreamDelta
from ractogateway.adapters.base import LLMResponse
from ractogateway.budget import BudgetExceededError, SpendBudget
from ractogateway.exceptions import RactoGatewayAPIError, RactoGatewayTimeoutError
from ractogateway.fallback import FallbackKit
from ractogateway.guardrails import GuardedKit
from ractogateway.resilience import RetryPolicy

HI = ChatConfig(user_message="hi")
RETRY = RetryPolicy(max_attempts=3, initial_delay=0)


def _spend(budget: SpendBudget, estimate: float, cost: float, calls: int = 20) -> int:
    admitted = 0
    for _ in range(calls):
        try:
            hold = budget.reserve(estimate, "u")
        except BudgetExceededError:
            continue
        budget.settle(hold, cost)
        admitted += 1
    return admitted


@pytest.mark.parametrize("cost", [0.9, 1.0])
def test_limit_is_never_passed_when_estimates_hold(cost: float) -> None:
    budget = SpendBudget(5.0)
    assert _spend(budget, 1.0, cost) == 5
    assert budget.spent("u") <= 5.0


def test_low_estimates_are_corrected_after_the_first_call() -> None:
    budget = SpendBudget(5.0)
    assert _spend(budget, 1.0, 3.0) == 1  # a second call would reach 6.0
    assert budget.spent("u") == 3.0
    assert _spend(SpendBudget(5.0), 1.0, 1.0) == 5  # each budget learns for itself


def test_one_expensive_call_does_not_lock_out_cheap_ones() -> None:
    budget = SpendBudget(10.0)
    budget.settle(budget.reserve(0.001, "u"), 1.0)  # 1000x over its estimate
    assert budget.reserve(1.0, "u").amount_usd == 1.0  # not 1000.0


def test_correction_is_forgotten_with_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr("ractogateway.budget.time.monotonic", lambda: now[0])
    budget = SpendBudget(5.0, window_seconds=60)
    budget.settle(budget.reserve(1.0, "u"), 3.0)
    now[0] = 61.0
    assert budget.reserve(1.0, "u").amount_usd == 1.0


def test_overshoot_can_be_allowed() -> None:
    budget = SpendBudget(5.0, allow_overshoot=True)
    assert _spend(budget, 1.0, 0.9) == 6


def test_unpriced_call_without_usage_is_never_free() -> None:
    budget = SpendBudget(100.0)
    assert budget.record(None, "u") > 0
    assert budget.record(0.0, "u") == 0.0  # a known zero (cache hit) stays free


class _Streamer:
    provider = "p"
    _model = "gpt-4o"

    def __init__(self, fail_after: int | None = None) -> None:
        self.fail_after = fail_after

    def stream(self, config: ChatConfig) -> Any:
        for i in range(3):
            if i == self.fail_after:
                raise RuntimeError("broken")
            yield StreamChunk(delta=StreamDelta(text="x"), accumulated_text="x" * (i + 1))

    async def astream(self, config: ChatConfig) -> Any:
        for chunk in self.stream(config):
            yield chunk


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_abandoned_stream_is_charged(mode: str) -> None:
    budget = SpendBudget(1.0)
    kit = GuardedKit(_Streamer(), budget=budget, user_id="u")

    async def take_one() -> None:
        stream: Any = kit.astream(HI)
        await stream.__anext__()
        await stream.aclose()

    if mode == "sync":
        stream: Any = kit.stream(HI)
        next(stream)
        stream.close()
    else:
        asyncio.run(take_one())
    assert budget.spent("u") > 0
    assert budget.held("u") == 0


@pytest.mark.parametrize(("fail_after", "charged"), [(0, False), (1, True)])
def test_broken_stream_is_charged_only_after_output(fail_after: int, charged: bool) -> None:
    budget = SpendBudget(1.0)
    with pytest.raises(RuntimeError):
        list(GuardedKit(_Streamer(fail_after), budget=budget, user_id="u").stream(HI))
    assert (budget.spent("u") > 0) is charged
    assert budget.held("u") == 0


class _Kit:
    provider = "p"

    def __init__(self, name: str, error: Exception | None = None) -> None:
        self._model = name
        self.error = error
        self.calls = 0

    def chat(self, config: ChatConfig) -> LLMResponse:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return LLMResponse(content="ok", model=self._model)

    async def achat(self, config: ChatConfig) -> LLMResponse:
        return self.chat(config)

    def stream(self, config: ChatConfig) -> Any:
        yield StreamChunk(accumulated_text=self.chat(config).model or "", is_final=True)

    async def astream(self, config: ChatConfig) -> Any:
        for chunk in self.stream(config):
            yield chunk


def _ask(kit: FallbackKit, method: str) -> str:
    async def run() -> str:
        if method == "achat":
            return (await kit.achat(HI)).model or ""
        return "".join([c.accumulated_text async for c in kit.astream(HI)])

    if method == "chat":
        return kit.chat(HI).model or ""
    if method == "stream":
        return next(iter(kit.stream(HI))).accumulated_text
    return asyncio.run(run())


@pytest.mark.parametrize("method", ["chat", "achat", "stream", "astream"])
def test_dead_provider_is_called_at_most_threshold_times(method: str) -> None:
    dead, alive = _Kit("dead", RactoGatewayTimeoutError("t")), _Kit("alive")
    kit = FallbackKit([dead, alive], retry=RETRY, breaker_threshold=5, breaker_cooldown=60)
    for _ in range(10):
        assert _ask(kit, method) == "alive"
    assert dead.calls == 5


@pytest.mark.parametrize("method", ["chat", "achat", "stream", "astream"])
def test_unused_backup_is_not_locked_out(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr("ractogateway.fallback.time.monotonic", lambda: now[0])
    first, backup = _Kit("first", RactoGatewayTimeoutError("t")), _Kit("backup")
    kit = FallbackKit([first, backup], breaker_threshold=1, breaker_cooldown=30)
    backup.error = RactoGatewayTimeoutError("t")
    with pytest.raises(Exception, match="All 2 providers failed"):
        _ask(kit, method)
    now[0], first.error, backup.error = 31.0, None, None
    assert _ask(kit, method) == "first"  # the backup's trial must not be used up here
    first.error = RactoGatewayTimeoutError("t")
    assert _ask(kit, method) == "backup"


def test_request_error_gives_the_trial_back(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr("ractogateway.fallback.time.monotonic", lambda: now[0])
    only = _Kit("a", RactoGatewayTimeoutError("t"))
    kit = FallbackKit([only, _Kit("b")], breaker_threshold=1, breaker_cooldown=30)
    assert _ask(kit, "chat") == "b"
    now[0], only.error = 31.0, RactoGatewayAPIError("bad request", status_code=400)
    with pytest.raises(RactoGatewayAPIError):
        _ask(kit, "chat")
    only.error = None
    assert _ask(kit, "chat") == "a"

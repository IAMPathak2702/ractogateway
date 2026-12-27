"""Chaos tests: random provider faults against the resilience stack.

Fault-injecting fake kits fail with a seeded mix of 5xx, 429, timeouts,
connection resets, auth errors, programming bugs and mid-stream drops.  The
tests then check the invariants that matter in production:

* a request either returns a response or raises a ``RactoGatewayError`` /
  the original programming bug (never something stranger);
* total provider calls never exceed first attempts + the shared retry budget;
* budget holds are always released or settled, whatever failed;
* the circuit breaker stops sending traffic to a dead provider;
* concurrent callers see the same guarantees.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

from ractogateway._models.chat import ChatConfig
from ractogateway.adapters.base import LLMResponse
from ractogateway.budget import BudgetExceededError, SpendBudget
from ractogateway.exceptions import (
    RactoGatewayAPIError,
    RactoGatewayAuthError,
    RactoGatewayConnectionError,
    RactoGatewayError,
    RactoGatewayRateLimitError,
    RactoGatewayTimeoutError,
)
from ractogateway.fallback import FallbackKit
from ractogateway.guardrails import GuardedKit
from ractogateway.resilience import RetryPolicy

NO_WAIT = RetryPolicy(max_attempts=3, initial_delay=0.0, jitter=False, respect_retry_after=False)

_FAULTS: list[Any] = [
    lambda: RactoGatewayAPIError("upstream 503", status_code=503),
    lambda: RactoGatewayAPIError("upstream 500", status_code=500),
    lambda: RactoGatewayRateLimitError("slow down", status_code=429),
    lambda: RactoGatewayTimeoutError("timed out"),
    lambda: RactoGatewayConnectionError("reset by peer"),
    lambda: RactoGatewayAuthError("bad key"),
]


class ChaosKit:
    """A kit that fails with probability *p* using a seeded RNG."""

    provider = "chaos"

    def __init__(self, name: str, p: float, rng: random.Random, *, bug_rate: float = 0.0):
        self._model = name
        self.p = p
        self.rng = rng
        self.bug_rate = bug_rate
        self.calls = 0
        self._lock = threading.Lock()

    def _roll(self) -> None:
        with self._lock:
            self.calls += 1
            r = self.rng.random()
            fault = self.rng.choice(_FAULTS)
        if r < self.bug_rate:
            raise TypeError("programming bug in caller code")
        if r < self.p:
            raise fault()

    def chat(self, config: ChatConfig) -> LLMResponse:
        self._roll()
        return LLMResponse(
            content=f"{self._model}:ok",
            model=self._model,
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            cost_usd=0.01,
        )

    async def achat(self, config: ChatConfig) -> LLMResponse:
        await asyncio.sleep(0)
        return self.chat(config)

    def stream(self, config: ChatConfig) -> Iterator[Any]:
        from ractogateway._models.stream import StreamChunk, StreamDelta

        self._roll()
        yield StreamChunk(delta=StreamDelta(text="a"), accumulated_text="a")
        if self.rng.random() < self.p / 2:
            raise RactoGatewayConnectionError("stream dropped")
        yield StreamChunk(delta=StreamDelta(text="b"), accumulated_text="ab", is_final=True)

    async def astream(self, config: ChatConfig) -> AsyncIterator[Any]:
        for chunk in self.stream(config):
            yield chunk


def _chain(seed: int, p: float, **kw: Any) -> tuple[FallbackKit, list[ChaosKit]]:
    rng = random.Random(seed)
    kits = [ChaosKit(n, p, rng) for n in ("a", "b", "c")]
    return FallbackKit(kits, retry=NO_WAIT, breaker_threshold=0, **kw), kits


@pytest.mark.parametrize("seed", range(25))
def test_outcome_is_response_or_gateway_error(seed: int) -> None:
    kit, _ = _chain(seed, p=0.6)
    for _ in range(20):
        try:
            out = kit.chat(ChatConfig(user_message="q"))
        except RactoGatewayError:
            continue
        assert out.content.endswith(":ok")


@pytest.mark.parametrize("seed", range(25))
def test_calls_never_exceed_first_attempts_plus_retry_budget(seed: int) -> None:
    kit, kits = _chain(seed, p=0.9, retry_budget=2)
    for _ in range(10):
        before = sum(k.calls for k in kits)
        with contextlib.suppress(RactoGatewayError):
            kit.chat(ChatConfig(user_message="q"))
        assert sum(k.calls for k in kits) - before <= len(kits) + 2


@pytest.mark.parametrize("seed", range(10))
def test_programming_bugs_are_not_swallowed(seed: int) -> None:
    rng = random.Random(seed)
    kit = FallbackKit([ChaosKit("a", 1.0, rng, bug_rate=1.0)], retry=NO_WAIT)
    with pytest.raises(TypeError):
        kit.chat(ChatConfig(user_message="q"))


@pytest.mark.parametrize("seed", range(15))
def test_budget_holds_always_released(seed: int) -> None:
    chain, _ = _chain(seed, p=0.7)
    budget = SpendBudget(1_000.0, max_in_flight=4)
    guarded = GuardedKit(chain, budget=budget, user_id="u")
    ok = 0
    for _ in range(30):
        try:
            guarded.chat(ChatConfig(user_message="q", max_tokens=16))
            ok += 1
        except RactoGatewayError:
            pass
        assert budget.in_flight("u") == 0
        assert budget.held("u") == 0.0
    assert budget.spent("u") == pytest.approx(ok * 0.01)


@pytest.mark.parametrize("seed", range(10))
def test_stream_faults_release_holds(seed: int) -> None:
    chain, _ = _chain(seed, p=0.7)
    budget = SpendBudget(1_000.0, max_in_flight=4)
    guarded = GuardedKit(chain, budget=budget, user_id="u")
    for _ in range(20):
        try:
            for _chunk in guarded.stream(ChatConfig(user_message="q", max_tokens=16)):
                pass
        except RactoGatewayError:
            pass
        assert budget.in_flight("u") == 0


def test_breaker_isolates_dead_provider() -> None:
    rng = random.Random(0)
    dead = ChaosKit("dead", 1.0, rng)
    alive = ChaosKit("alive", 0.0, rng)
    kit = FallbackKit(
        [dead, alive],
        retry=RetryPolicy(max_attempts=1),
        breaker_threshold=3,
        breaker_cooldown=60,
        should_fallback=lambda exc: True,
    )
    for _ in range(50):
        assert kit.chat(ChatConfig(user_message="q")).model == "alive"
    assert dead.calls == 3  # breaker opened after 3 failures; no more traffic


def test_concurrent_chaos_respects_budget_and_in_flight_cap() -> None:
    chain, _ = _chain(7, p=0.5)
    budget = SpendBudget(0.2, max_in_flight=3)
    guarded = GuardedKit(chain, budget=budget, user_id="u")
    errors: list[BaseException] = []

    def worker() -> None:
        for _ in range(20):
            try:
                guarded.chat(ChatConfig(user_message="q", max_tokens=16))
            except (RactoGatewayError, BudgetExceededError):
                pass
            except BaseException as exc:  # noqa: BLE001 - collected for the assertion
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert budget.in_flight("u") == 0
    # Settled cost per call is 0.01; at most one call can overshoot.
    assert budget.spent("u") <= 0.2 + 0.01 + 1e-9


@pytest.mark.parametrize("seed", range(10))
async def test_async_chaos(seed: int) -> None:
    chain, kits = _chain(seed, p=0.6, retry_budget=1)
    budget = SpendBudget(1_000.0, max_in_flight=None)
    guarded = GuardedKit(chain, budget=budget, user_id="u")

    async def one() -> None:
        with contextlib.suppress(RactoGatewayError):
            await guarded.achat(ChatConfig(user_message="q", max_tokens=16))

    await asyncio.gather(*(one() for _ in range(20)))
    assert budget.in_flight("u") == 0
    assert sum(k.calls for k in kits) <= 20 * (len(kits) + 1)

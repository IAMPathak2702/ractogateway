"""Tests for the 0.4.3 hardening work.

Budget settlement and in-flight caps, the single unknown-price policy, Aadhaar
identifiers, the SQL row-generator block, the shared retry budget, the
semantic-cache vector index and the sliding-window Redis limiter.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from ractogateway.budget import (
    BudgetExceededError,
    SpendBudget,
    TooManyInFlightError,
)
from ractogateway.exceptions import RactoGatewayAPIError
from ractogateway.identifiers import (
    Aadhaar,
    AadhaarNumber,
    iban_valid,
    is_valid_aadhaar,
    is_valid_aadhaar_vid,
    luhn_valid,
    mask_aadhaar,
    verhoeff_check_digit,
    verhoeff_valid,
)
from ractogateway.pricing import (
    UnknownModelPriceError,
    UnknownPricePolicy,
    active_cost_table,
    enforced_cost,
    price_of,
)
from ractogateway.resilience import (
    RetryBudget,
    RetryPolicy,
    current_retry_budget,
    retry_budget,
    retry_call,
)

NO_WAIT = RetryPolicy(max_attempts=5, initial_delay=0.0, jitter=False)
DOWN = RactoGatewayAPIError("down", status_code=503)


def _aadhaar(prefix: str = "23456789012") -> str:
    return prefix + verhoeff_check_digit(prefix)


# ---------------------------------------------------------------------------
# Unknown-price policy
# ---------------------------------------------------------------------------


class TestUnknownPricePolicy:
    def test_default_is_max_known(self) -> None:
        assert UnknownPricePolicy.coerce(None).mode == "max_known"
        assert UnknownPricePolicy.coerce("fixed").mode == "fixed"

    def test_invalid_mode_and_negative_fixed(self) -> None:
        with pytest.raises(ValueError):
            UnknownPricePolicy(mode="free")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            UnknownPricePolicy(mode="fixed", fixed_usd=-1)

    def test_max_known_uses_highest_rates(self) -> None:
        table = active_cost_table()
        in_rate = max(p.input_per_million for p in table.values())
        out_rate = max(p.output_per_million for p in table.values())
        charge = UnknownPricePolicy().charge("mystery-model", 1_000_000, 1_000_000)
        assert charge == pytest.approx(in_rate + out_rate)

    def test_fixed_and_reject(self) -> None:
        assert UnknownPricePolicy("fixed", 0.25).charge("m", 10**6, 10**6) == 0.25
        with pytest.raises(UnknownModelPriceError):
            UnknownPricePolicy("reject").charge("m", 1, 1)

    def test_price_of_unknown_is_none(self) -> None:
        assert price_of("definitely-not-a-model-xyz") is None
        assert price_of(None) is None

    def test_enforced_cost_without_usage_is_none(self) -> None:
        assert enforced_cost("m", None, UnknownPricePolicy()) is None
        assert enforced_cost("m", {"total_tokens": 5}, UnknownPricePolicy()) is None


# ---------------------------------------------------------------------------
# SpendBudget
# ---------------------------------------------------------------------------


class TestSpendBudget:
    def test_settle_from_usage_for_unknown_model(self) -> None:
        budget = SpendBudget(100.0, unknown_price=UnknownPricePolicy("fixed", 0.5))
        res = budget.reserve(10.0, "u")
        charged = budget.settle(res, None, model="mystery", usage={"prompt_tokens": 9})
        assert charged == 0.5
        assert budget.spent("u") == 0.5
        assert budget.held("u") == 0.0

    def test_settle_without_usage_charges_estimate(self) -> None:
        budget = SpendBudget(100.0)
        res = budget.reserve(3.0, "u")
        assert budget.settle(res) == 3.0

    def test_actual_cost_wins(self) -> None:
        budget = SpendBudget(100.0)
        res = budget.reserve(3.0, "u")
        assert budget.settle(res, 0.01, usage={"prompt_tokens": 10**9}) == 0.01

    def test_settle_is_idempotent(self) -> None:
        budget = SpendBudget(100.0)
        res = budget.reserve(1.0, "u")
        budget.settle(res, 1.0)
        assert budget.settle(res, 1.0) == 0.0
        assert budget.spent("u") == 1.0

    def test_release_records_nothing(self) -> None:
        budget = SpendBudget(100.0)
        res = budget.reserve(5.0, "u")
        assert budget.held("u") == 5.0
        budget.release(res)
        assert budget.held("u") == 0.0
        assert budget.spent("u") == 0.0

    def test_in_flight_cap(self) -> None:
        budget = SpendBudget(100.0, max_in_flight=2)
        a = budget.reserve(0.1, "u")
        budget.reserve(0.1, "u")
        with pytest.raises(TooManyInFlightError):
            budget.reserve(0.1, "u")
        budget.reserve(0.1, "other-user")  # caps are per key
        budget.release(a)
        budget.reserve(0.1, "u")

    def test_global_budget_has_no_default_cap(self) -> None:
        budget = SpendBudget(100.0, per_user=False)
        assert budget.max_in_flight is None
        assert SpendBudget(100.0).max_in_flight == 16
        assert SpendBudget(100.0, max_in_flight=0).max_in_flight is None

    def test_hold_ttl_expires_stale_reservations(self, monkeypatch: pytest.MonkeyPatch) -> None:
        budget = SpendBudget(1.0, hold_ttl_seconds=10)
        budget.reserve(1.0, "u")
        with pytest.raises(BudgetExceededError):
            budget.reserve(0.1, "u")
        real = time.monotonic
        monkeypatch.setattr("ractogateway.budget.time.monotonic", lambda: real() + 11)
        assert budget.held("u") == 0.0
        budget.reserve(0.1, "u")

    def test_hold_is_capped_at_remaining(self) -> None:
        with pytest.raises(BudgetExceededError):
            SpendBudget(1.0).reserve(50.0, "u")
        budget = SpendBudget(1.0, allow_overshoot=True)
        res = budget.reserve(50.0, "u")
        assert res.amount_usd == 1.0
        assert res.estimate_usd == 50.0

    def test_validation(self) -> None:
        for kwargs in ({"window_seconds": 0}, {"hold_ttl_seconds": 0}, {"max_in_flight": -1}):
            with pytest.raises(ValueError):
                SpendBudget(1.0, **kwargs)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            SpendBudget(0)

    def test_legacy_arguments_map_to_policy(self) -> None:
        from ractogateway._deprecation import RactoGatewayDeprecationWarning

        with pytest.warns(RactoGatewayDeprecationWarning, match="removed in 0.6.0"):
            strict = SpendBudget(1.0, strict_unknown_price=True)
        assert strict.unknown_price.mode == "reject"
        with pytest.warns(RactoGatewayDeprecationWarning):
            fixed = SpendBudget(1.0, unknown_cost_usd=0.2)
        assert fixed.unknown_price == UnknownPricePolicy("fixed", 0.2)
        assert fixed.unknown_cost_usd == 0.2
        with pytest.raises(ValueError):
            SpendBudget(1.0, unknown_price="fixed", unknown_cost_usd=0.2)

    def test_record_uses_policy(self) -> None:
        budget = SpendBudget(10.0, unknown_price=UnknownPricePolicy("fixed", 0.3))
        assert budget.record(None, "u") == 0.3
        assert budget.record(0.1, "u") == 0.1
        assert budget.spent("u") == pytest.approx(0.4)

    def test_concurrent_reserve_never_overcommits(self) -> None:
        budget = SpendBudget(1.0, max_in_flight=None)
        admitted: list[float] = []
        lock = threading.Lock()

        def worker() -> None:
            try:
                res = budget.reserve(0.3, "u")
            except BudgetExceededError:
                return
            with lock:
                admitted.append(res.amount_usd)

        threads = [threading.Thread(target=worker) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sum(admitted) <= 1.0 + 1e-9
        assert len(admitted) == 3  # a fourth would not fit


# ---------------------------------------------------------------------------
# Identifiers / Aadhaar
# ---------------------------------------------------------------------------


class TestIdentifiers:
    def test_verhoeff_round_trip(self) -> None:
        number = _aadhaar()
        assert verhoeff_valid(number)
        bad = number[:-1] + str((int(number[-1]) + 1) % 10)
        assert not verhoeff_valid(bad)

    def test_aadhaar_shape(self) -> None:
        good = _aadhaar()
        assert is_valid_aadhaar(good)
        assert is_valid_aadhaar(f"{good[:4]} {good[4:8]} {good[8:]}")
        assert not is_valid_aadhaar(_aadhaar("13456789012"))  # first digit 0/1
        assert not is_valid_aadhaar(good[:11])

    def test_vid(self) -> None:
        vid = "123456789012345" + verhoeff_check_digit("123456789012345")
        assert is_valid_aadhaar_vid(vid)
        assert not is_valid_aadhaar_vid(vid[:-1] + "x")

    def test_mask(self) -> None:
        assert mask_aadhaar(_aadhaar()) == f"XXXX XXXX {_aadhaar()[-4:]}"
        assert mask_aadhaar("1") == "XXXX XXXX XXXX"

    def test_luhn_and_iban(self) -> None:
        assert luhn_valid("4111111111111111")
        assert not luhn_valid("4111111111111112")
        assert iban_valid("GB82WEST12345698765432")
        assert not iban_valid("GB82WEST12345698765433")

    def test_aadhaar_type(self) -> None:
        number = _aadhaar()
        a = Aadhaar(f"{number[:4]}-{number[4:8]}-{number[8:]}")
        assert a.digits == number
        assert a.formatted == f"{number[:4]} {number[4:8]} {number[8:]}"
        assert number[:8] not in repr(a)
        with pytest.raises(ValueError):
            Aadhaar("123")

    def test_pydantic_field_masks_by_default(self) -> None:
        class Person(BaseModel):
            aadhaar: AadhaarNumber

        number = _aadhaar()
        p = Person(aadhaar=number)
        assert isinstance(p.aadhaar, Aadhaar)
        assert p.model_dump()["aadhaar"] == mask_aadhaar(number)
        assert p.model_dump(context={"reveal_pii": True})["aadhaar"] == number
        assert number not in p.model_dump_json()
        assert Person(aadhaar=int(number)).aadhaar.digits == number
        with pytest.raises(ValidationError):
            Person(aadhaar="234567890123")
        schema = Person.model_json_schema()
        assert schema["properties"]["aadhaar"]["type"] == "string"

    def test_redactor_finds_aadhaar_and_vid(self) -> None:
        from ractogateway.guardrails import PIIRedactor

        number = _aadhaar()
        vid = "923456789012345" + verhoeff_check_digit("923456789012345")
        vid_text = f"{vid[:4]} {vid[4:8]} {vid[8:12]} {vid[12:]}"
        out = PIIRedactor().check(f"id {number} vid {vid_text}", "input")
        assert number not in out.text
        assert vid_text not in out.text
        assert "AADHAAR" in out.findings

    def test_redactor_skips_bad_checksum(self) -> None:
        from ractogateway.guardrails import PIIRedactor

        number = _aadhaar()
        bad = number[:-1] + str((int(number[-1]) + 1) % 10)
        out = PIIRedactor(["AADHAAR"]).check(f"order {bad}", "input")
        assert bad in out.text


# ---------------------------------------------------------------------------
# SQL guard: row generators
# ---------------------------------------------------------------------------


class TestSQLGenerators:
    @pytest.fixture
    def guard(self) -> Any:
        from ractogateway.pipelines.sql_analyst._guard import ReadOnlySQLGuard

        return ReadOnlySQLGuard

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM generate_series(1, 1000000000)",
            "SELECT generate_series(1, 10)",
            "SELECT x FROM t, LATERAL generate_series(1, t.n) AS x",
            "SELECT * FROM system.numbers LIMIT 10",
            "SELECT repeat('x', 100000000)",
        ],
    )
    def test_blocked(self, guard: Any, sql: str) -> None:
        from ractogateway.pipelines.sql_analyst import ReadOnlyViolationError

        if "repeat" in sql:
            pytest.importorskip("sqlglot")  # length limits are checked on the syntax tree

        with pytest.raises(ReadOnlyViolationError):
            guard.check(sql, dialect="postgresql")

    def test_opt_in(self, guard: Any) -> None:
        guard.check(
            "SELECT * FROM generate_series(1, 10)",
            dialect="postgresql",
            allow_set_returning_functions=True,
        )

    def test_sqlalchemy_dialect_names_reach_the_ast_check(self) -> None:
        pytest.importorskip("sqlglot")
        from ractogateway.pipelines.sql_analyst._ast_guard import check_sql_ast

        assert check_sql_ast("SELECT a FROM t", dialect="postgresql") is True
        assert check_sql_ast("SELECT a FROM t", dialect="mssql") is True

    def test_names_in_strings_and_columns_are_fine(self, guard: Any) -> None:
        guard.check("SELECT 'generate_series(1,2)' AS label, series_id FROM t")
        guard.check("SELECT repeat('-', 20) FROM t", dialect="postgresql")


# ---------------------------------------------------------------------------
# Shared retry budget
# ---------------------------------------------------------------------------


class TestRetryBudget:
    def test_acquire_until_exhausted(self) -> None:
        budget = RetryBudget(2)
        assert budget.try_acquire(0.0)
        assert budget.try_acquire(0.0)
        assert not budget.try_acquire(0.0)
        assert budget.used == 2
        assert budget.remaining == 0

    def test_wait_cap(self) -> None:
        budget = RetryBudget(10, max_wait_seconds=1.0)
        assert budget.try_acquire(0.6)
        assert not budget.try_acquire(0.6)
        assert budget.waited_seconds == pytest.approx(0.6)

    def test_validation(self) -> None:
        with pytest.raises(ValueError):
            RetryBudget(-1)
        with pytest.raises(ValueError):
            RetryBudget(1, max_wait_seconds=-1)

    def test_outer_budget_wins(self) -> None:
        outer, inner = RetryBudget(1), RetryBudget(100)
        with retry_budget(outer), retry_budget(inner):
            assert current_retry_budget() is outer
        assert current_retry_budget() is None

    def test_retry_call_draws_from_shared_budget(self) -> None:
        calls = 0

        def flaky() -> str:
            nonlocal calls
            calls += 1
            raise DOWN

        with retry_budget(RetryBudget(1)), pytest.raises(RactoGatewayAPIError):
            retry_call(flaky, NO_WAIT)
        assert calls == 2  # first attempt + the single budgeted retry

    def test_fallback_layers_share_one_budget(self) -> None:
        from ractogateway._models.chat import ChatConfig
        from ractogateway.fallback import FallbackKit

        class Down:
            provider = "fake"

            def __init__(self, name: str) -> None:
                self._model = name
                self.calls = 0

            def chat(self, config: Any) -> Any:
                self.calls += 1
                raise DOWN

        kits = [Down("a"), Down("b"), Down("c")]
        kit = FallbackKit(kits, retry=NO_WAIT, retry_budget=2)
        with pytest.raises(Exception):  # noqa: B017 - AllProvidersFailedError
            kit.chat(ChatConfig(user_message="q"))
        # 3 first attempts + at most 2 retries across the whole chain.
        assert sum(k.calls for k in kits) == 5


# ---------------------------------------------------------------------------
# Semantic cache vector index
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["python", "numpy", "faiss"])
def test_vector_index_add_search_remove(kind: str) -> None:
    from ractogateway.cache._index import index_factory

    if kind != "python":
        pytest.importorskip(kind)
    index = index_factory(kind)(3)  # type: ignore[arg-type]
    index.add("x", [1.0, 0.0, 0.0])
    index.add("y", [0.0, 1.0, 0.0])
    index.add("z", [0.7, 0.7, 0.0])
    assert index.search([1.0, 0.0, 0.0], k=1)[0][0] == "x"
    assert len(index) == 3
    index.remove("x")
    assert len(index) == 2
    assert index.search([1.0, 0.0, 0.0], k=1)[0][0] == "z"
    index.add("y", [0.0, 0.0, 1.0])  # re-add replaces
    assert len(index) == 2
    assert index.search([0.0, 0.0, 1.0], k=1)[0][0] == "y"


@pytest.mark.parametrize("kind", ["python", "numpy"])
def test_semantic_cache_with_index(kind: str) -> None:
    from ractogateway.adapters.base import LLMResponse
    from ractogateway.cache import SemanticCache

    if kind == "numpy":
        pytest.importorskip("numpy")
    vectors = {"hello": [1.0, 0.0], "hi": [0.99, 0.05], "bye": [0.0, 1.0]}
    cache = SemanticCache(lambda q: vectors[q], similarity_threshold=0.9, index=kind)  # type: ignore[arg-type]
    cache.put("hello", LLMResponse(content="H"), scope="s")
    hit = cache.get("hi", scope="s")
    assert hit is not None
    assert hit.content == "H"
    assert cache.get("hi", scope="other") is None
    assert cache.get("bye", scope="s") is None
    cache.clear()
    assert cache.get("hi", scope="s") is None


# ---------------------------------------------------------------------------
# Sliding-window Redis limiter
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_redis() -> Any:
    fakeredis = pytest.importorskip("fakeredis")
    pytest.importorskip("lupa")
    return fakeredis.FakeRedis(decode_responses=True)


class TestSlidingLimiter:
    def _limiter(self, client: Any, **kw: Any) -> Any:
        from ractogateway.redis import RateLimitConfig, RedisRateLimiter

        return RedisRateLimiter(client=client, config=RateLimitConfig(**kw))

    def test_defaults_to_sliding(self) -> None:
        from ractogateway.redis import RateLimitConfig

        assert RateLimitConfig().algorithm == "sliding"

    def test_consume_and_remaining(self, fake_redis: Any) -> None:
        lim = self._limiter(fake_redis, max_tokens_per_minute=100)
        assert lim.check_and_consume("u", 60)
        assert lim.get_remaining("u") == 40
        assert not lim.check_and_consume("u", 41)
        assert lim.get_remaining("u") == 40  # a refused call consumes nothing
        assert lim.check_and_consume("u", 40)
        assert lim.check_and_consume("v", 100)  # per user

    def test_reset(self, fake_redis: Any) -> None:
        lim = self._limiter(fake_redis, max_tokens_per_minute=10)
        assert lim.check_and_consume("u", 10)
        lim.reset("u")
        assert lim.get_remaining("u") == 10

    def test_window_slides(self, fake_redis: Any) -> None:
        lim = self._limiter(fake_redis, max_tokens_per_minute=10, window_seconds=0.3)
        assert lim.check_and_consume("u", 10)
        assert not lim.check_and_consume("u", 1)
        time.sleep(0.35)
        assert lim.check_and_consume("u", 10)

    def test_fixed_algorithm_still_available(self, fake_redis: Any) -> None:
        lim = self._limiter(fake_redis, max_tokens_per_minute=5, algorithm="fixed")
        assert lim.check_and_consume("u", 5)
        assert not lim.check_and_consume("u", 1)

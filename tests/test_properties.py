"""Property-based and fuzz tests (hypothesis).

Each test states an invariant that must hold for every input hypothesis can
generate, not just hand-picked examples:

* checksums: generated valid numbers validate; any single-digit change fails;
* PII redaction: valid identifiers never survive; redaction is idempotent;
* SQL guard: no write / DDL / row generator is ever accepted, and the guard
  never crashes with anything but ``ReadOnlyViolationError`` on junk input;
* budget: concurrent reserve/settle never pushes spend past the limit by more
  than one call's cost; holds always return to zero;
* retry budget: total retries never exceed the budget, however it is shared.
"""

from __future__ import annotations

import random
import threading
from typing import Any

import pytest

hypothesis = pytest.importorskip("hypothesis")
import contextlib

from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from ractogateway.budget import BudgetExceededError, SpendBudget
from ractogateway.identifiers import (
    digits_only,
    is_valid_aadhaar,
    luhn_valid,
    verhoeff_check_digit,
    verhoeff_valid,
)
from ractogateway.resilience import RetryBudget

FAST = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])

digits = st.text(alphabet="0123456789", min_size=1, max_size=30)


def _luhn_complete(body: str) -> str:
    for d in "0123456789":
        if luhn_valid(body + d):
            return body + d
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------


@FAST
@given(digits)
def test_verhoeff_check_digit_always_validates(body: str) -> None:
    assert verhoeff_valid(body + verhoeff_check_digit(body))


@FAST
@given(digits, st.data())
def test_verhoeff_detects_every_single_digit_error(body: str, data: Any) -> None:
    number = body + verhoeff_check_digit(body)
    pos = data.draw(st.integers(0, len(number) - 1))
    new = data.draw(st.sampled_from([d for d in "0123456789" if d != number[pos]]))
    assert not verhoeff_valid(number[:pos] + new + number[pos + 1 :])


@FAST
@given(digits, st.data())
def test_verhoeff_detects_adjacent_transpositions(body: str, data: Any) -> None:
    number = body + verhoeff_check_digit(body)
    assume(len(number) >= 2)
    i = data.draw(st.integers(0, len(number) - 2))
    assume(number[i] != number[i + 1])
    swapped = number[:i] + number[i + 1] + number[i] + number[i + 2 :]
    assert not verhoeff_valid(swapped)


@FAST
@given(st.text(alphabet="0123456789", min_size=12, max_size=18))
def test_luhn_completion_validates(body: str) -> None:
    assert luhn_valid(_luhn_complete(body))


@FAST
@given(st.text(max_size=60))
def test_identifier_helpers_never_crash(text: str) -> None:
    verhoeff_valid(text)
    luhn_valid(text)
    is_valid_aadhaar(text)
    assert set(digits_only(text)) <= set("0123456789")


aadhaar_numbers = st.builds(
    lambda first, rest: (first + rest) + verhoeff_check_digit(first + rest),
    st.sampled_from("23456789"),
    st.text(alphabet="0123456789", min_size=10, max_size=10),
)


@FAST
@given(aadhaar_numbers)
def test_generated_aadhaar_is_valid(number: str) -> None:
    assert is_valid_aadhaar(number)
    assert is_valid_aadhaar(f"{number[:4]} {number[4:8]} {number[8:]}")


# ---------------------------------------------------------------------------
# PII redaction
# ---------------------------------------------------------------------------

filler = st.text(alphabet=st.characters(categories=["L", "Zs"]), max_size=40)


@FAST
@given(filler, aadhaar_numbers, filler, st.sampled_from(["", " ", "-"]))
def test_redactor_never_leaks_aadhaar(before: str, number: str, after: str, sep: str) -> None:
    from ractogateway.guardrails import PIIRedactor

    shown = sep.join([number[:4], number[4:8], number[8:]])
    out = PIIRedactor(["AADHAAR"]).check(f"{before} {shown} {after}", "input").text
    assert shown not in out
    assert number not in digits_only(out)


@FAST
@given(st.text(max_size=200))
def test_redaction_is_idempotent(text: str) -> None:
    from ractogateway.guardrails import PIIRedactor

    redactor = PIIRedactor()
    once = redactor.check(text, "input").text
    assert redactor.check(once, "input").text == once


# ---------------------------------------------------------------------------
# SQL guard
# ---------------------------------------------------------------------------

_WRITES = [
    "INSERT INTO t VALUES (1)",
    "UPDATE t SET a = 1",
    "DELETE FROM t",
    "DROP TABLE t",
    "TRUNCATE t",
    "ALTER TABLE t ADD c INT",
    "CREATE TABLE x (a INT)",
    "GRANT ALL ON t TO u",
    "SELECT * FROM generate_series(1, 100000000000)",
    "SELECT generate_series(1, 10)",
]

_case = st.sampled_from([str.lower, str.upper, str.title])


@FAST
@given(
    st.sampled_from(_WRITES),
    _case,
    st.sampled_from(["", " ", "\n", "/* c */ ", "-- c\n"]),
    st.sampled_from(["", ";", "; SELECT 1"]),
    st.sampled_from([None, "postgresql", "mysql", "sqlite"]),
)
def test_sql_guard_never_accepts_writes_or_generators(
    stmt: str, case: Any, prefix: str, suffix: str, dialect: str | None
) -> None:
    from ractogateway.pipelines.sql_analyst import ReadOnlyViolationError
    from ractogateway.pipelines.sql_analyst._guard import ReadOnlySQLGuard

    with pytest.raises(ReadOnlyViolationError):
        ReadOnlySQLGuard.check(prefix + case(stmt) + suffix, dialect=dialect)


@FAST
@given(st.text(max_size=300))
def test_sql_guard_only_raises_violation_on_junk(sql: str) -> None:
    from ractogateway.pipelines.sql_analyst import ReadOnlyViolationError
    from ractogateway.pipelines.sql_analyst._guard import ReadOnlySQLGuard

    with contextlib.suppress(ReadOnlyViolationError):
        ReadOnlySQLGuard.check(sql)


@FAST
@given(
    st.lists(st.from_regex(r"[a-z][a-z0-9_]{0,10}", fullmatch=True), min_size=1, max_size=4),
    st.from_regex(r"[a-z][a-z0-9_]{0,10}", fullmatch=True),
)
def test_plain_selects_are_accepted(cols: list[str], table: str) -> None:
    from ractogateway.pipelines.sql_analyst._guard import ReadOnlySQLGuard

    reserved = {"select", "from", "where", "table", "order", "group", "limit", "as", "on"}
    assume(not ({table, *cols} & reserved))
    quoted = ", ".join(f'"{c}"' for c in cols)
    ReadOnlySQLGuard.check(f'SELECT {quoted} FROM "{table}" LIMIT 10')


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    st.floats(0.5, 20.0),
    st.lists(st.floats(0.0, 5.0), min_size=1, max_size=40),
    st.integers(1, 8),
)
def test_budget_never_overspends_under_concurrency(
    limit: float, costs: list[float], workers: int
) -> None:
    budget = SpendBudget(limit, max_in_flight=None)
    biggest = max(costs)
    queue = list(costs)
    lock = threading.Lock()

    def worker() -> None:
        while True:
            with lock:
                if not queue:
                    return
                cost = queue.pop()
            try:
                res = budget.reserve(cost, "u")
            except BudgetExceededError:
                continue
            budget.settle(res, cost)

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert budget.held("u") == 0.0
    # Admission is atomic: the last admitted call may overshoot by its own cost.
    assert budget.spent("u") <= limit + biggest + 1e-9


@FAST
@given(st.lists(st.tuples(st.floats(0.0, 3.0), st.booleans()), max_size=30))
def test_budget_holds_return_to_zero(ops: list[tuple[float, bool]]) -> None:
    budget = SpendBudget(1_000.0, max_in_flight=None)
    reservations = [budget.reserve(est, "u") for est, _ in ops]
    for res, (_, settle) in zip(reservations, ops, strict=True):
        if settle:
            budget.settle(res, res.estimate_usd)
        else:
            budget.release(res)
    assert budget.held("u") == 0.0
    assert budget.in_flight("u") == 0
    expected = sum(est for est, settle in ops if settle)
    assert budget.spent("u") == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Retry budget
# ---------------------------------------------------------------------------


@settings(max_examples=50, deadline=None)
@given(st.integers(0, 20), st.integers(1, 8), st.integers(1, 30))
def test_retry_budget_is_never_exceeded(limit: int, threads_n: int, attempts: int) -> None:
    budget = RetryBudget(limit)
    granted = 0
    lock = threading.Lock()

    def worker() -> None:
        nonlocal granted
        for _ in range(attempts):
            if budget.try_acquire(random.random() * 0.001):
                with lock:
                    granted += 1

    threads = [threading.Thread(target=worker) for _ in range(threads_n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert granted == min(limit, threads_n * attempts)
    assert budget.used == granted

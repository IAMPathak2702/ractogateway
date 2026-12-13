"""Spend budgets — stop calling the model once a USD limit is reached.

Every :class:`~ractogateway.adapters.base.LLMResponse` carries ``cost_usd``.
A :class:`SpendBudget` adds those costs up per user (or globally) over a
rolling window and refuses further calls once the limit is hit::

    from ractogateway import GuardedKit, SpendBudget

    budget = SpendBudget(max_usd=5.00, window_seconds=86_400)   # $5 per user per day
    kit = GuardedKit(base_kit, budget=budget)
    kit.chat(config, user_id="alice")     # raises BudgetExceededError past $5

Concurrency
-----------
:class:`~ractogateway.guardrails.GuardedKit` calls :meth:`SpendBudget.reserve`
before each call: it atomically checks ``spent + held`` against the limit and
holds the estimate (``max_tokens`` x output price + prompt x input price,
capped at what is left) while the call is in flight.  :meth:`SpendBudget.settle` then records
the real cost and releases the hold.  N concurrent callers therefore cannot
all pass a check that only one of them fits under.

Unknown prices
--------------
A model missing from the pricing table has ``cost_usd=None``.  By default the
budget **fails closed**: it charges ``unknown_cost_usd`` (when set) or the
reserved estimate, and logs one warning per budget key.  Pass
``strict_unknown_price=True`` to refuse calls whose price is unknown.

Multiple workers
----------------
The default store and the in-flight holds are per process.  For several
workers, pass ``store=`` an object with ``add(key, amount, window_seconds)``
and ``total(key, window_seconds)`` (e.g. Redis-backed); holds still protect
each process, and the shared store bounds the fleet to roughly
``max_usd + (workers - 1) x one call``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Protocol

from ractogateway.exceptions import RactoGatewayError

logger = logging.getLogger(__name__)

#: Holds below this are treated as zero (float rounding).
_EPSILON_USD = 1e-12


class BudgetExceededError(RactoGatewayError):
    """The caller has spent its budget for the current window.

    Attributes
    ----------
    user_id:
        Whose budget ran out (``"*"`` for a global budget).
    spent_usd:
        Spend inside the current window.
    limit_usd:
        The configured limit.
    """

    def __init__(self, user_id: str, spent_usd: float, limit_usd: float) -> None:
        super().__init__(
            f"Budget exceeded for {user_id!r}: spent ${spent_usd:.4f} of ${limit_usd:.4f}."
        )
        self.user_id = user_id
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd


class UnknownModelPriceError(RactoGatewayError):
    """The model has no pricing entry and the budget is set to refuse such calls."""


@dataclass
class Reservation:
    """An in-flight hold created by :meth:`SpendBudget.reserve`."""

    key: str
    amount_usd: float
    settled: bool = field(default=False)


class SpendStore(Protocol):
    """Storage backend for :class:`SpendBudget`."""

    def add(self, key: str, amount: float, window_seconds: float) -> None:
        """Record *amount* USD for *key* now."""

    def total(self, key: str, window_seconds: float) -> float:
        """USD recorded for *key* within the last *window_seconds*."""


class InMemorySpendStore:
    """Thread-safe rolling-window spend store kept in process memory."""

    def __init__(self) -> None:
        self._events: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, window_seconds: float, now: float) -> None:
        events = self._events[key]
        cutoff = now - window_seconds
        while events and events[0][0] < cutoff:
            events.popleft()

    def add(self, key: str, amount: float, window_seconds: float) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune(key, window_seconds, now)
            self._events[key].append((now, amount))

    def total(self, key: str, window_seconds: float) -> float:
        now = time.monotonic()
        with self._lock:
            self._prune(key, window_seconds, now)
            return sum(amount for _, amount in self._events[key])


class SpendBudget:
    """A USD limit over a rolling time window.

    Parameters
    ----------
    max_usd:
        Maximum spend allowed inside one window.
    window_seconds:
        Length of the rolling window (default one day).
    per_user:
        ``True`` (default) keeps a separate budget per ``user_id``;
        ``False`` shares one global budget.
    store:
        Optional :class:`SpendStore`; defaults to :class:`InMemorySpendStore`.
    unknown_cost_usd:
        USD charged for a call whose model has no price.  ``None`` charges the
        reserved estimate instead (fail closed).
    strict_unknown_price:
        ``True`` makes :class:`~ractogateway.guardrails.GuardedKit` refuse calls
        to models with no price, raising :class:`UnknownModelPriceError`.
    """

    def __init__(
        self,
        max_usd: float,
        *,
        window_seconds: float = 86_400.0,
        per_user: bool = True,
        store: SpendStore | None = None,
        unknown_cost_usd: float | None = None,
        strict_unknown_price: bool = False,
    ) -> None:
        if max_usd <= 0:
            raise ValueError("max_usd must be positive.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        if unknown_cost_usd is not None and unknown_cost_usd < 0:
            raise ValueError("unknown_cost_usd must be >= 0.")
        self.max_usd = max_usd
        self.window_seconds = window_seconds
        self.per_user = per_user
        self.unknown_cost_usd = unknown_cost_usd
        self.strict_unknown_price = strict_unknown_price
        self._store: SpendStore = store or InMemorySpendStore()
        self._lock = threading.Lock()
        self._held: dict[str, float] = defaultdict(float)
        self._warned_unknown: set[str] = set()

    def _key(self, user_id: str | None) -> str:
        return (user_id or "default") if self.per_user else "*"

    def spent(self, user_id: str | None = None) -> float:
        """USD recorded inside the current window (in-flight holds excluded)."""
        return self._store.total(self._key(user_id), self.window_seconds)

    def held(self, user_id: str | None = None) -> float:
        """USD currently reserved by in-flight calls."""
        with self._lock:
            return self._held.get(self._key(user_id), 0.0)

    def remaining(self, user_id: str | None = None) -> float:
        """USD left inside the current window, after in-flight holds (never negative)."""
        return max(self.max_usd - self.spent(user_id) - self.held(user_id), 0.0)

    def check(self, user_id: str | None = None) -> None:
        """Raise :class:`BudgetExceededError` when the budget is used up."""
        key = self._key(user_id)
        with self._lock:
            used = self._store.total(key, self.window_seconds) + self._held.get(key, 0.0)
        if used >= self.max_usd:
            raise BudgetExceededError(key, used, self.max_usd)

    def reserve(self, estimate_usd: float, user_id: str | None = None) -> Reservation:
        """Atomically admit a call and hold budget for it while it is in flight.

        A call is admitted while ``spent + held < max_usd``; it then holds
        ``min(estimate_usd, remaining)``.  Concurrent callers see that hold, so
        a burst cannot all pass a check that only one of them fits under: the
        worst case is one call overshooting by its own cost, never N calls.

        Raises :class:`BudgetExceededError` when nothing is left.
        """
        key = self._key(user_id)
        est = max(float(estimate_usd), 0.0)
        with self._lock:
            used = self._store.total(key, self.window_seconds) + self._held.get(key, 0.0)
            if used >= self.max_usd:
                raise BudgetExceededError(key, used, self.max_usd)
            hold = min(est, self.max_usd - used)
            self._held[key] += hold
        return Reservation(key=key, amount_usd=hold)

    def _release(self, reservation: Reservation) -> None:
        held = self._held.get(reservation.key, 0.0) - reservation.amount_usd
        if held <= _EPSILON_USD:
            self._held.pop(reservation.key, None)
        else:
            self._held[reservation.key] = held

    def settle(self, reservation: Reservation, actual_usd: float | None) -> None:
        """Release the hold and record the real cost of the call.

        ``actual_usd=None`` (unknown price) is charged ``unknown_cost_usd``
        when configured, otherwise the reserved estimate (fail closed).
        """
        if reservation.settled:
            return
        cost = self._resolve_cost(actual_usd, reservation.key, fallback=reservation.amount_usd)
        with self._lock:
            reservation.settled = True
            self._release(reservation)
            if cost > 0:
                self._store.add(reservation.key, cost, self.window_seconds)

    def release(self, reservation: Reservation) -> None:
        """Drop a hold without recording spend (the call failed before billing)."""
        if reservation.settled:
            return
        with self._lock:
            reservation.settled = True
            self._release(reservation)

    def _resolve_cost(self, cost_usd: float | None, key: str, *, fallback: float) -> float:
        if cost_usd is not None:
            return max(float(cost_usd), 0.0)
        charge = self.unknown_cost_usd if self.unknown_cost_usd is not None else fallback
        if key not in self._warned_unknown:
            self._warned_unknown.add(key)
            logger.warning(
                "SpendBudget: response has no price (model missing from the pricing "
                "table); charging $%.6f for %r. Add the model with price_table= or set "
                "unknown_cost_usd=.",
                charge,
                key,
            )
        return charge

    def record(self, cost_usd: float | None, user_id: str | None = None) -> None:
        """Add one call's cost.

        ``None`` (unknown model price) is charged ``unknown_cost_usd`` when set;
        otherwise nothing is recorded and a warning is logged once per key.
        Prefer :meth:`reserve` / :meth:`settle`, which fail closed.
        """
        key = self._key(user_id)
        cost = self._resolve_cost(cost_usd, key, fallback=0.0)
        if cost > 0:
            self._store.add(key, cost, self.window_seconds)


__all__ = [
    "BudgetExceededError",
    "InMemorySpendStore",
    "Reservation",
    "SpendBudget",
    "SpendStore",
    "UnknownModelPriceError",
]

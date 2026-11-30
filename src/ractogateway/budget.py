"""Spend budgets — stop calling the model once a USD limit is reached.

Every :class:`~ractogateway.adapters.base.LLMResponse` carries ``cost_usd``.
A :class:`SpendBudget` adds those costs up per user (or globally) over a
rolling window and refuses further calls once the limit is hit::

    from ractogateway import GuardedKit, SpendBudget

    budget = SpendBudget(max_usd=5.00, window_seconds=86_400)   # $5 per user per day
    kit = GuardedKit(base_kit, budget=budget)
    kit.chat(config, user_id="alice")     # raises BudgetExceededError past $5

The store is in-process.  For several workers, pass ``store=`` an object
with ``add(key, amount, window_seconds) -> None`` and
``total(key, window_seconds) -> float`` (e.g. backed by Redis).
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Protocol

from ractogateway.exceptions import RactoGatewayError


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
    """

    def __init__(
        self,
        max_usd: float,
        *,
        window_seconds: float = 86_400.0,
        per_user: bool = True,
        store: SpendStore | None = None,
    ) -> None:
        if max_usd <= 0:
            raise ValueError("max_usd must be positive.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        self.max_usd = max_usd
        self.window_seconds = window_seconds
        self.per_user = per_user
        self._store: SpendStore = store or InMemorySpendStore()

    def _key(self, user_id: str | None) -> str:
        return (user_id or "default") if self.per_user else "*"

    def spent(self, user_id: str | None = None) -> float:
        """USD spent inside the current window."""
        return self._store.total(self._key(user_id), self.window_seconds)

    def remaining(self, user_id: str | None = None) -> float:
        """USD left inside the current window (never negative)."""
        return max(self.max_usd - self.spent(user_id), 0.0)

    def check(self, user_id: str | None = None) -> None:
        """Raise :class:`BudgetExceededError` when the budget is used up."""
        spent = self.spent(user_id)
        if spent >= self.max_usd:
            raise BudgetExceededError(self._key(user_id), spent, self.max_usd)

    def record(self, cost_usd: float | None, user_id: str | None = None) -> None:
        """Add one call's cost.  ``None`` (unknown model price) records nothing."""
        if cost_usd:
            self._store.add(self._key(user_id), float(cost_usd), self.window_seconds)


__all__ = ["BudgetExceededError", "InMemorySpendStore", "SpendBudget", "SpendStore"]

"""Spend budgets — stop calling the model once a USD limit is reached.

A :class:`SpendBudget` adds up what each user (or everyone together) spent
over a rolling window and refuses further calls once the limit is hit::

    from ractogateway import GuardedKit, SpendBudget

    budget = SpendBudget(max_usd=5.00, window_seconds=86_400)   # $5 per user per day
    kit = GuardedKit(base_kit, budget=budget)
    kit.chat(config, user_id="alice")     # raises BudgetExceededError past $5

How a call is charged
---------------------
1. **Reserve.**  Before the call :meth:`SpendBudget.reserve` atomically checks
   that ``spent + held + estimate`` fits the limit and *holds* that upper-bound
   estimate (prompt x input price + ``max_tokens`` x output price).  Concurrent
   callers see each other's holds, so a burst cannot all pass a check that only
   one of them fits under.  When a key's calls turn out dearer than estimated,
   its next estimates are raised to match, so the error does not repeat.
2. **Settle against actual usage.**  After the call :meth:`SpendBudget.settle`
   releases the hold and records the cost of the tokens the provider actually
   reported (``response.usage``), priced from the table.  The estimate is only
   charged when the provider reported no usage at all.
3. **Release.**  A call that fails before billing drops its hold
   (:meth:`SpendBudget.release`).

In-flight limits
----------------
Each user may hold at most ``max_in_flight`` reservations at once (default
16 per user; unlimited for a global budget).  A further call raises
:class:`TooManyInFlightError` instead of queueing more unpriced work.  A hold
that is never settled (a crashed worker, an abandoned stream) expires after
``hold_ttl_seconds`` so it cannot lock a user out forever.

Unknown prices
--------------
One :class:`~ractogateway.pricing.UnknownPricePolicy` (``unknown_price=``)
decides what a call to an unpriced model costs, for the estimate, the settled
charge and :meth:`SpendBudget.record` alike.  The default ``"max_known"``
prices the call's real tokens at the highest rates in the table (fail closed);
``"fixed"`` charges ``unknown_cost_usd`` per call; ``"reject"`` refuses the
call with :class:`UnknownModelPriceError`.  The older ``unknown_cost_usd=`` /
``strict_unknown_price=`` arguments map onto this policy.

Multiple workers
----------------
The default store and the in-flight holds are per process.  For several
workers, pass ``store=`` an object with ``add(key, amount, window_seconds)``
and ``total(key, window_seconds)`` (e.g. Redis-backed); holds still protect
each process, and the shared store bounds the fleet to roughly
``max_usd`` plus what the other workers have in flight.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import EllipsisType
from typing import Any, Protocol

from ractogateway._deprecation import warn_deprecated
from ractogateway.exceptions import RactoGatewayError
from ractogateway.pricing import (
    ASSUMED_USAGE,
    ModelPricing,
    UnknownModelPriceError,
    UnknownPriceMode,
    UnknownPricePolicy,
    enforced_cost,
    usage_tokens,
)

logger = logging.getLogger(__name__)

#: Holds below this are treated as zero (float rounding).
_EPSILON_USD = 1e-12
#: Default per-user cap on concurrent reservations.
DEFAULT_MAX_IN_FLIGHT = 16
#: Default lifetime of an unsettled hold, in seconds.
DEFAULT_HOLD_TTL_SECONDS = 900.0

_reservation_ids = itertools.count(1)


class BudgetExceededError(RactoGatewayError):
    """The caller has spent its budget for the current window.

    Attributes
    ----------
    user_id:
        Whose budget ran out (``"*"`` for a global budget).
    spent_usd:
        Spend plus in-flight holds inside the current window.
    limit_usd:
        The configured limit.
    needed_usd:
        What the refused call was expected to cost (``0`` when unknown).
    """

    def __init__(
        self, user_id: str, spent_usd: float, limit_usd: float, needed_usd: float = 0.0
    ) -> None:
        needed = f" and this call may cost ${needed_usd:.4f}" if needed_usd > 0 else ""
        super().__init__(
            f"Budget exceeded for {user_id!r}: spent ${spent_usd:.4f} of ${limit_usd:.4f}{needed}."
        )
        self.needed_usd = needed_usd
        self.user_id = user_id
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd


class TooManyInFlightError(RactoGatewayError):
    """The caller already has ``max_in_flight`` calls holding budget."""

    def __init__(self, user_id: str, in_flight: int, limit: int) -> None:
        super().__init__(
            f"{user_id!r} already has {in_flight} calls in flight (limit {limit}); "
            "wait for one to finish."
        )
        self.user_id = user_id
        self.in_flight = in_flight
        self.limit = limit


@dataclass
class Reservation:
    """An in-flight hold created by :meth:`SpendBudget.reserve`.

    ``amount_usd`` is what is held; ``estimate_usd`` is the caller's own
    estimate, charged only when the call reports no usage at all.
    """

    key: str
    amount_usd: float
    estimate_usd: float = 0.0
    id: int = field(default_factory=lambda: next(_reservation_ids))
    created_at: float = field(default_factory=time.monotonic)
    settled: bool = field(default=False)


@dataclass
class _Drift:
    """How far a key's real costs ran above their estimates."""

    ratio: float
    peak_usd: float
    seen_at: float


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


def _legacy_policy(
    unknown_price: UnknownPricePolicy | UnknownPriceMode | None,
    unknown_cost_usd: float | None,
    strict_unknown_price: bool,
) -> UnknownPricePolicy:
    """Map the pre-0.4.3 arguments onto one :class:`UnknownPricePolicy`."""
    if unknown_cost_usd is not None and unknown_cost_usd < 0:
        raise ValueError("unknown_cost_usd must be >= 0.")
    legacy = strict_unknown_price or unknown_cost_usd is not None
    if unknown_price is not None and legacy:
        raise ValueError(
            "Pass either unknown_price= or the older unknown_cost_usd= / "
            "strict_unknown_price=, not both."
        )
    if strict_unknown_price:
        warn_deprecated(
            "SpendBudget(strict_unknown_price=True)",
            since="0.4.3",
            removed_in="0.6.0",
            alternative='SpendBudget(unknown_price="reject")',
            stacklevel=4,
        )
        return UnknownPricePolicy(mode="reject")
    if unknown_cost_usd is not None:
        warn_deprecated(
            "SpendBudget(unknown_cost_usd=...)",
            since="0.4.3",
            removed_in="0.6.0",
            alternative='SpendBudget(unknown_price=UnknownPricePolicy("fixed", usd))',
            stacklevel=4,
        )
        return UnknownPricePolicy(mode="fixed", fixed_usd=unknown_cost_usd)
    return UnknownPricePolicy.coerce(unknown_price)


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
    unknown_price:
        :class:`~ractogateway.pricing.UnknownPricePolicy` (or its mode string)
        for models with no price.  Default ``"max_known"``.
    max_in_flight:
        Most reservations one key may hold at once.  Default 16 for a
        per-user budget, unlimited (``None``) for a global one; ``0`` or
        ``None`` disables the cap.
    hold_ttl_seconds:
        An unsettled hold expires after this long (default 15 minutes).
    allow_overshoot:
        ``False`` (default) admits a call only when its whole estimate fits.
        ``True`` admits a call while anything is left, so the last call of a
        window may go past the limit by its own cost.
    price_table:
        Extra ``{model: ModelPricing}`` entries used when settling.
    unknown_cost_usd:
        Older spelling of ``unknown_price=UnknownPricePolicy("fixed", x)``.
    strict_unknown_price:
        Older spelling of ``unknown_price="reject"``.
    """

    def __init__(
        self,
        max_usd: float,
        *,
        window_seconds: float = 86_400.0,
        per_user: bool = True,
        store: SpendStore | None = None,
        unknown_price: UnknownPricePolicy | UnknownPriceMode | None = None,
        max_in_flight: int | EllipsisType | None = ...,
        hold_ttl_seconds: float = DEFAULT_HOLD_TTL_SECONDS,
        price_table: Mapping[str, ModelPricing] | None = None,
        unknown_cost_usd: float | None = None,
        strict_unknown_price: bool = False,
        allow_overshoot: bool = False,
    ) -> None:
        if max_usd <= 0:
            raise ValueError("max_usd must be positive.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        if hold_ttl_seconds <= 0:
            raise ValueError("hold_ttl_seconds must be positive.")
        if isinstance(max_in_flight, EllipsisType):
            max_in_flight = DEFAULT_MAX_IN_FLIGHT if per_user else None
        if max_in_flight is not None and max_in_flight < 0:
            raise ValueError("max_in_flight must be a non-negative int or None.")
        self.max_usd = max_usd
        self.window_seconds = window_seconds
        self.per_user = per_user
        self.unknown_price = _legacy_policy(unknown_price, unknown_cost_usd, strict_unknown_price)
        self.max_in_flight: int | None = max_in_flight or None
        self.hold_ttl_seconds = hold_ttl_seconds
        self.allow_overshoot = allow_overshoot
        self.price_table = dict(price_table) if price_table else None
        self._store: SpendStore = store or InMemorySpendStore()
        self._lock = threading.Lock()
        # key -> {reservation id -> Reservation}
        self._holds: dict[str, dict[int, Reservation]] = defaultdict(dict)
        self._drift: dict[str, _Drift] = {}
        self._warned_unknown: set[str] = set()

    # -- compatibility views of the policy -------------------------------

    @property
    def strict_unknown_price(self) -> bool:
        """``True`` when the policy refuses unknown prices."""
        return self.unknown_price.mode == "reject"

    @property
    def unknown_cost_usd(self) -> float | None:
        """The flat unknown-price charge, when the policy is ``"fixed"``."""
        return self.unknown_price.fixed_usd if self.unknown_price.mode == "fixed" else None

    # -- holds -------------------------------------------------------------

    def _key(self, user_id: str | None) -> str:
        return (user_id or "default") if self.per_user else "*"

    def _live_holds(self, key: str, now: float) -> dict[int, Reservation]:
        """Holds for *key* after dropping expired ones (caller holds the lock)."""
        holds = self._holds.get(key)
        if not holds:
            return {}
        cutoff = now - self.hold_ttl_seconds
        expired = [rid for rid, r in holds.items() if r.created_at < cutoff]
        for rid in expired:
            stale = holds.pop(rid)
            stale.settled = True
            logger.warning(
                "SpendBudget: hold of $%.6f for %r expired after %.0fs without being "
                "settled; released.",
                stale.amount_usd,
                key,
                self.hold_ttl_seconds,
            )
        if not holds:
            self._holds.pop(key, None)
            return {}
        return holds

    def _held_locked(self, key: str, now: float) -> float:
        total = sum(r.amount_usd for r in self._live_holds(key, now).values())
        return total if total > _EPSILON_USD else 0.0

    def spent(self, user_id: str | None = None) -> float:
        """USD recorded inside the current window (in-flight holds excluded)."""
        return self._store.total(self._key(user_id), self.window_seconds)

    def held(self, user_id: str | None = None) -> float:
        """USD currently reserved by in-flight calls."""
        with self._lock:
            return self._held_locked(self._key(user_id), time.monotonic())

    def in_flight(self, user_id: str | None = None) -> int:
        """Number of reservations currently held."""
        with self._lock:
            return len(self._live_holds(self._key(user_id), time.monotonic()))

    def remaining(self, user_id: str | None = None) -> float:
        """USD left inside the current window, after in-flight holds (never negative)."""
        return max(self.max_usd - self.spent(user_id) - self.held(user_id), 0.0)

    def check(self, user_id: str | None = None) -> None:
        """Raise :class:`BudgetExceededError` when the budget is used up."""
        key = self._key(user_id)
        with self._lock:
            used = self._store.total(key, self.window_seconds) + self._held_locked(
                key, time.monotonic()
            )
        if used >= self.max_usd:
            raise BudgetExceededError(key, used, self.max_usd)

    def reserve(self, estimate_usd: float, user_id: str | None = None) -> Reservation:
        """Atomically admit a call and hold budget for it while it is in flight.

        A call is admitted while ``spent + held + estimate <= max_usd`` and the
        key holds fewer than ``max_in_flight`` reservations.  With
        ``allow_overshoot=True`` it is enough that anything is left; the call
        then holds ``min(estimate, remaining)``.

        Raises
        ------
        BudgetExceededError
            The call does not fit in what is left of the window.
        TooManyInFlightError
            The key already holds ``max_in_flight`` reservations.
        """
        key = self._key(user_id)
        est = max(float(estimate_usd), 0.0)
        now = time.monotonic()
        with self._lock:
            holds = self._live_holds(key, now)
            if self.max_in_flight is not None and len(holds) >= self.max_in_flight:
                raise TooManyInFlightError(key, len(holds), self.max_in_flight)
            used = self._store.total(key, self.window_seconds) + sum(
                r.amount_usd for r in holds.values()
            )
            expected = self._expected_locked(key, est, now)
            left = self.max_usd - used
            if left <= _EPSILON_USD or (
                not self.allow_overshoot and expected > left + _EPSILON_USD
            ):
                raise BudgetExceededError(key, used, self.max_usd, expected)
            reservation = Reservation(
                key=key, amount_usd=min(expected, left), estimate_usd=est, created_at=now
            )
            self._holds[key][reservation.id] = reservation
        return reservation

    # -- estimate correction -------------------------------------------------

    def _expected_locked(self, key: str, estimate: float, now: float) -> float:
        """*estimate* raised by how much this key's calls exceeded theirs lately.

        Never raised past the dearest call seen, so one odd call cannot lock a
        key out.
        """
        drift = self._drift.get(key)
        if drift is None:
            return estimate
        if now - drift.seen_at > self.window_seconds:
            del self._drift[key]
            return estimate
        return max(estimate, min(estimate * drift.ratio, drift.peak_usd))

    def _learn_locked(self, reservation: Reservation, cost: float, now: float) -> None:
        estimate = reservation.estimate_usd
        if estimate > 0 and cost > estimate:
            old = self._drift.get(reservation.key)
            self._drift[reservation.key] = _Drift(
                ratio=max(cost / estimate, old.ratio if old else 1.0),
                peak_usd=max(cost, old.peak_usd if old else 0.0),
                seen_at=now,
            )

    def _drop_hold(self, reservation: Reservation) -> None:
        holds = self._holds.get(reservation.key)
        if holds is not None:
            holds.pop(reservation.id, None)
            if not holds:
                self._holds.pop(reservation.key, None)

    # -- charging ------------------------------------------------------------

    def _warn_unknown(self, key: str, charge: float) -> None:
        if key in self._warned_unknown:
            return
        self._warned_unknown.add(key)
        logger.warning(
            "SpendBudget: model has no price; the %r unknown-price policy charged $%.6f "
            "for %r. Add the model with price_table= or RACTOGATEWAY_PRICE_TABLE.",
            self.unknown_price.mode,
            charge,
            key,
        )

    def cost_of(
        self,
        actual_usd: float | None,
        *,
        model: str | None = None,
        usage: Mapping[str, Any] | None = None,
        fallback: float = 0.0,
        key: str = "default",
    ) -> float:
        """USD to charge for one call (the single place the policy is applied).

        * ``actual_usd`` known: that value.
        * Otherwise, token ``usage`` known: the table price of those tokens, or
          the unknown-price policy applied to them.
        * Otherwise: ``fixed_usd`` for a ``"fixed"`` policy, else *fallback*
          (the reserved estimate when settling).
        """
        if actual_usd is not None:
            return max(float(actual_usd), 0.0)
        policy = self.unknown_price
        if policy.mode == "reject":
            # The call already happened (it was priced at reserve time or the
            # caller bypassed the check): charge what we can measure.
            policy = UnknownPricePolicy()
        charge = enforced_cost(model, usage, policy, self.price_table)
        if charge is None:
            charge = policy.fixed_usd if policy.mode == "fixed" else fallback
        self._warn_unknown(key, charge)
        return max(charge, 0.0)

    def settle(
        self,
        reservation: Reservation,
        actual_usd: float | None = None,
        *,
        model: str | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> float:
        """Release the hold and record what the call really cost.

        Pass the response's ``cost_usd`` and, so unknown prices can be settled
        from real tokens, its ``model`` and ``usage``.  When the call reported
        no usage at all the estimate is charged (fail closed).

        Returns the USD recorded.
        """
        if reservation.settled:
            return 0.0
        cost = self.cost_of(
            actual_usd,
            model=model,
            usage=usage,
            fallback=reservation.estimate_usd or reservation.amount_usd,
            key=reservation.key,
        )
        with self._lock:
            if reservation.settled:
                return 0.0
            reservation.settled = True
            self._drop_hold(reservation)
            self._learn_locked(reservation, cost, time.monotonic())
            if cost > 0:
                self._store.add(reservation.key, cost, self.window_seconds)
        return cost

    def release(self, reservation: Reservation) -> None:
        """Drop a hold without recording spend (the call failed before billing)."""
        with self._lock:
            if reservation.settled:
                return
            reservation.settled = True
            self._drop_hold(reservation)

    def record(
        self,
        cost_usd: float | None,
        user_id: str | None = None,
        *,
        model: str | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> float:
        """Add one call's cost without a reservation.

        Unknown costs follow the same policy as :meth:`settle`.  With no usage
        to price either, the call is charged as a typical large one
        (:data:`~ractogateway.pricing.ASSUMED_USAGE`), never as free.  Prefer
        :meth:`reserve` / :meth:`settle`.  Returns the USD recorded.
        """
        key = self._key(user_id)
        if cost_usd is None and usage_tokens(usage) is None:
            usage = ASSUMED_USAGE
        cost = self.cost_of(cost_usd, model=model, usage=usage, key=key)
        if cost > 0:
            self._store.add(key, cost, self.window_seconds)
        return cost


__all__ = [
    "DEFAULT_HOLD_TTL_SECONDS",
    "DEFAULT_MAX_IN_FLIGHT",
    "BudgetExceededError",
    "InMemorySpendStore",
    "Reservation",
    "SpendBudget",
    "SpendStore",
    "TooManyInFlightError",
    "UnknownModelPriceError",
    "UnknownPricePolicy",
]
